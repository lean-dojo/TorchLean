#pragma once

// The log of a replay and the state of a region, shared by the replay's sources: `replay.cpp`
// records calls and serves the exports' interface (`replay.h`), `replay_capture.cpp` captures the
// log as CUDA or HIP graphs and clears it, and `replay_launch.cpp` replays regions, launches the
// graphs and holds the Lean controls.
//
// The replay's sources call the GPU runtime (`gpu.h`) for what the graphs need (the lanes' streams,
// stream capture, graphs, the copies into the replay's tensors and the events of a region's end),
// with torch's context of the device current (`OnDevice`). They take from torch what `stable.h`
// gives, and what the Stable ABI cannot express from `unstable.h`: the identity of the tensor
// behind a handle, the allocators' pools for a capture and cuBLAS's (or hipBLAS's) workspaces.
#include "gpu.h"
#include "replay.h"
#include "unstable.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <optional>
#include <utility>

namespace torchlean __attribute__((visibility("hidden"))) {

namespace replay {

// Throws the error of a failed GPU runtime call.
inline void check_driver(gpu::status result) {
  if (result == gpu::ok) return;
  const char* message = gpu::message(result);
  ::torchlean::fail("replay ", gpu::driver, ": ", message ? message : "unknown error");
}

// Reports the error of a failed GPU runtime call of a cleanup, which goes on.
inline void warn_driver(gpu::status result) {
  if (result == gpu::ok) return;
  const char* message = gpu::message(result);
  std::fprintf(stderr, "torchlean replay: %s: %s\n", gpu::driver,
               message ? message : "unknown error");
}

// While it lives, CUDA device `index` is torch's current device and its context this thread's, so
// that torch's work and the driver calls here go to it; then the previous device is current.
class OnDevice {
 public:
  explicit OnDevice(std::int32_t index) : guard_(index) { make_current(index); }

 private:
  cuda_guard guard_;
};

// The tensor and storage behind `t`, and their reference counts.
inline unstable::tensor_identity identity(const Tensor& t) { return unstable::identity(t.get()); }

// One more reference to the tensor of `t`, as a copy of an `at::Tensor` is: a handle of its own,
// which the tensor's reference count shows (`counts`), where a copy of `t` shares `t`'s handle.
// Every tensor of the replay that leaves it in a buffer handle goes out as such a reference.
inline Tensor reference(const Tensor& t) {
  AtenTensorHandle handle = nullptr;
  check(aoti_torch_new_tensor_handle(t.get(), &handle));
  return Tensor(handle);
}

// The bytes of `t`'s elements, and of its storage.
inline size_t bytes(const Tensor& t) {
  return static_cast<size_t>(t.numel()) * t.element_size();
}
inline size_t storage_bytes(const Tensor& t) {
  int64_t size = 0;
  check(aoti_torch_get_storage_size(t.get(), &size));
  return static_cast<size_t>(size);
}

// The top bit of a handle's `replay_value`: the handle is on the copy of outside buffer
// `replay_value & kIndex`.
constexpr uint32_t kSlot = 0x80000000u;
constexpr uint32_t kIndex = 0x7fffffffu;

// A Lean object the replay keeps a reference to.
class Owned {
 public:
  Owned() = default;
  explicit Owned(lean_object* object) : object_(object) {
    if (object_) lean_inc(object_);
  }
  Owned(const Owned& other) : Owned(other.object_) {}
  Owned(Owned&& other) noexcept : object_(std::exchange(other.object_, nullptr)) {}
  Owned& operator=(Owned other) noexcept {
    std::swap(object_, other.object_);
    return *this;
  }
  ~Owned() {
    if (object_) lean_dec(object_);
  }
  lean_object* get() const { return object_; }

 private:
  lean_object* object_ = nullptr;
};

// An object argument of a call, or a part of its result, as the log keeps it.
struct Form {
  enum Kind : uint8_t {
    Value,     // a buffer the region made, `index`
    Slot,      // an outside buffer, or a handle sharing one, `index`
    Argument,  // in a result: object argument `index` itself
    Host,      // the host array that upload `index` copies; `object` is the recorded one
    Object,    // `object`, compared by structure
    Ctor,      // a constructor holding buffers: `tag`, `scalars` and `fields`
    Array,     // an array holding buffers: `fields`
  };
  Kind kind = Object;
  uint32_t index = 0;
  Owned object;
  unsigned tag = 0;
  std::vector<uint8_t> scalars;
  std::vector<Form> fields;

  static Form of(Kind kind, uint32_t index) {
    Form form;
    form.kind = kind;
    form.index = index;
    return form;
  }
  static Form of(lean_object* object) {
    Form form;
    form.object = Owned(object);
    return form;
  }
};

// A buffer the region makes. After capture `tensor` is the graph's.
struct Value {
  std::optional<Tensor> tensor;
  // The call that makes it, and the last one that reads it.
  uint32_t call = 0;
  uint32_t last = 0;
  // Whether a handle on it outlived the recorded region, or an island made it: its memory then
  // stays its own.
  bool escapes = false;
  // Whether its memory goes back to the pool inside the capture, after the call that last needs
  // it; `tensor` is then a view that does not own it.
  bool managed = false;
  int64_t numel = 0;
  ScalarType dtype = kFloat;
  std::int32_t device = -1;
  size_t size = 0;
  size_t width = 1;
  Owned format;
};

// An outside buffer the region reads. The graph reads `tensor`, into which each replay copies
// `bound`, the region's own outside buffer.
struct Slot {
  std::optional<Tensor> tensor;
  int64_t numel = 0;
  ScalarType dtype = kFloat;
  std::int32_t device = -1;
  size_t size = 0;
  size_t width = 1;
  Owned format;
  std::optional<Tensor> bound;
};

// A host array a call uploads: the graph copies `staging`, which each replay fills. The array is a
// `FloatArray`, a Lean `Array` of small naturals or Booleans (index vectors and masks,
// `upload_naturals`) or a Lean `Array` of boxed binary32 values (`upload_binary32`), as `kind`
// says. `staged` is the array whose words `staging` holds, for a staging that copies words
// (`exact_staging`): a replay given that same array again does not fill `staging` again. Lean
// changes an array in place only while it has one reference, and `staged` is one, so the same
// array has the same entries.
struct Upload {
  ScalarType dtype = kFloat;
  size_t count = 0;
  std::optional<Tensor> staging;
  HostKind kind = HostKind::floats;
  Owned staged;
};

struct Call {
  void* function = nullptr;
  bool io = false;
  // An island runs as usual in every region: the calls before it and after it are segments of
  // their own, each captured as a graph. A call that `starts` a segment begins a new graph without
  // an island before it, so that a replay launches the graph before it while the host goes on.
  bool island = false;
  bool starts = false;
  // The device selected for the thread when the call was made, which a replayed call must have
  // selected too, and the device of its buffers, else that one: the call runs there, and its lane
  // captures it.
  std::int32_t selected = -1;
  std::int32_t device = -1;
  std::vector<uint64_t> words;
  std::vector<Form> objects;
  Form result;
  Thunk thunk;
  // The call's uploads in the order it makes them and the values its guards had when it was
  // recorded.
  std::vector<uint32_t> uploads;
  std::vector<bool> guards;
  // The host vectors the call stages for copies of its own, such as index vectors.
  std::vector<uint32_t> constants;
};

enum class Mode : uint8_t { Record, Replay, Eager };

// Regions open on any thread, by epoch, so that a release on another thread than the region's can
// find the region of a handle. The lock guards the map; it is taken when a region opens and closes
// and by such a release, never by the calls of the region's own thread.
extern std::mutex registry;
extern std::unordered_map<uint64_t, Region*> regions;

// A device the graphs run on: the stream a capture on it goes to, which the recording owns (not one
// of ATen's pool streams, which any thread may be given), its guards' flag and the event of a
// region's end on it.
struct Lane {
  std::int32_t device = -1;
  gpu::stream raw = nullptr;
  // Set by a replayed guard of the device whose flag differs from the recorded one.
  std::optional<Tensor> missed;
  // The references the device's allocator holds to the recording's pool, one per graph.
  unsigned holds = 0;
  // Recorded on the device's current stream after the region's last launch.
  gpu::event done = nullptr;

  explicit Lane(std::int32_t d) : device(d) {
    OnDevice guard(d);
    check_driver(gpu::create(&raw));
  }
  Lane(const Lane&) = delete;
  Lane& operator=(const Lane&) = delete;
  ~Lane() {
    if (raw) clear_workspaces();
    try {
      OnDevice guard(device);
      if (raw) warn_driver(gpu::destroy(raw));
      if (done) warn_driver(gpu::destroy(done));
    } catch (const std::exception&) {
    }
  }
  // Frees the cuBLAS workspaces torch keeps for the stream; none once the stream is lost to a
  // capture that did not end, as a null stream names the default stream's.
  void clear_workspaces() const {
    if (!raw) return;
    try {
      OnDevice guard(device);
      unstable::clear_blas_workspaces(raw);
    } catch (const std::exception&) {
    }
  }
};

// What a Lean `Replay` holds: the log of a region, and its graphs once captured.
struct Recording {
  enum class State : uint8_t { Empty, Ready, Off };
  State state = State::Empty;
  std::vector<Call> calls;
  std::vector<Value> values;
  std::vector<Slot> slots;
  std::vector<Upload> uploads;
  // Pinned staging for the host vectors calls stage themselves, filled when captured.
  std::vector<Upload> constants;
  // The graph of each segment and its device, null for a segment without calls, and the managed
  // values whose memory it may reuse.
  struct Segment {
    gpu::graph_exec graph = nullptr;
    std::int32_t device = -1;
  };
  std::vector<Segment> segments;
  std::vector<std::vector<uint32_t>> dying;
  // The device the region selected when it began, which a replayed region must select too, and
  // once a region was captured the lane of each device its log uses. A capture routes each lane's
  // allocations to `pool`; `hostHolds` counts the pinned allocator's references to it, and
  // `capture` is the id of the capture under way.
  std::int32_t home = -1;
  std::map<std::int32_t, Lane> lanes;
  unstable::pool_id pool{0, 0};
  unsigned hostHolds = 0;
  // Shared with the allocators' filters, so that a filter never outlives what it reads.
  std::shared_ptr<std::atomic<uint64_t>> capture = std::make_shared<std::atomic<uint64_t>>(0);
  Settings settings{};
  // What the graphs launch that must stay loaded, such as generated kernels' modules.
  std::vector<std::shared_ptr<void>> kept;
  // Whether any call has a guard.
  bool guarded = false;
  // The reference counts of the replay's tensors when it captured them: equal counts at the next
  // region mean that nothing else holds them, so the graph may overwrite them.
  std::vector<size_t> baseline;
  bool launched = false;
  std::atomic<bool> open{false};
  // Regions in a row that did not end in a capture or a launch; two turn the replay off.
  unsigned strikes = 0;
  uint64_t records = 0, captures = 0, replays = 0, divergences = 0, misses = 0, checked = 0;
  // The device and pinned host memory the captured replay holds, in bytes (`measure`), 0 while it
  // holds no graph.
  size_t deviceBytes = 0, hostBytes = 0;
  // Whether the first replay of the current capture has been checked.
  bool verified = false;
  std::string reason;

  ~Recording();
};

struct Region {
  Recording* recording = nullptr;
  // The Lean replay, held while the region is open, and the settings' changes when it opened.
  Owned owner;
  uint64_t generation = 0;
  Mode mode = Mode::Record;
  uint64_t epoch = 0;
  // Recording: the outside buffers so far by their tensors, held so that their identities stay
  // unique, with their storages, and why the region cannot be replayed, once it cannot.
  std::unordered_map<const void*, uint32_t> externals;
  std::vector<Tensor> held;
  std::unordered_set<const void*> storages;
  std::string refusal;
  // Every export that is not replayable the recording met, for `TORCHLEAN_REPLAY_LOG`.
  std::set<std::string> unknown;
  // The call whose body is running while recording, or which is being captured.
  std::optional<size_t> current;
  bool capturing = false;
  size_t uploaded = 0;
  size_t staged = 0;
  // The guards of the current call so far; whether a recomputation is running, and whether one
  // of its guards differed from the log or the region launched a graph with guards.
  size_t guarded = 0;
  bool recomputing = false;
  bool missed = false;
  bool checking = false;
  // Replaying: the segment under way and its first call, the outside buffers copied in so far,
  // the next call, each call's host arrays by upload, and the storages bound so far.
  size_t segment = 0;
  size_t from = 0;
  std::vector<bool> copied;
  size_t cursor = 0;
  std::vector<std::vector<std::pair<uint32_t, Owned>>> hosts;
  std::unordered_set<const void*> bound;
  bool waited = false;
  // The handles the region gave out that are still alive, guarded by `lock`, which the region's
  // thread takes to give a handle out or to release one, and a release on another thread takes
  // after `registry`. While recording, also the live handles on each value, and the calls logged
  // when its last handle went, which only the region's thread changes.
  std::mutex lock;
  std::unordered_set<torchlean_cuda_buffer*> live;
  std::vector<uint32_t> handles;
  std::vector<uint32_t> released;
  // A launch or recomputation that failed: the replay stopped, the handles were dropped, and the
  // region's end reports this.
  std::string failure;
};

// The log (`replay.cpp`).
void adopt(Region& r, lean_object* object, uint32_t value);
void refuse(Region& r, std::string why);
lean_object* child(lean_object* object, size_t i);
size_t children(lean_object* object);
// The scalar fields of a constructor, padding included (Lean zeroes it).
std::pair<const uint8_t*, size_t> scalar_bytes(lean_object* object);
// Whether two objects that hold no buffers have the same structure; closures compare by code and
// captured values, other objects with identity by identity.
bool same(lean_object* a, lean_object* b);
// Whether the graph can read the outside tensor `t` of a buffer through a copy. If not, `why`
// gives the reason.
bool plain(const std::optional<Tensor>& t, std::string& why);
// Collect into `computed` the tensors of the values that the result `object` holds. With `check`,
// each must have the dtype, size and device that the log records.
void harvest(const Recording& rec, const Form& form, lean_object* object,
             std::vector<std::optional<Tensor>>& computed, bool check);

// An object argument for running a logged call again, with buffers on references to the tensors
// `value` and `slot` give.
template <typename V, typename S, typename H>
lean_object* rebuild(const Recording& rec, const Form& form, const V& value, const S& slot,
                     const H& host) {
  switch (form.kind) {
    case Form::Value: {
      const auto& v = rec.values[form.index];
      return box_as(reference(value(form.index)), v.format.get(), v.width);
    }
    case Form::Slot: {
      const auto& s = rec.slots[form.index];
      return box_as(reference(slot(form.index)), s.format.get(), s.width);
    }
    case Form::Host: {
      auto* object = host(form.index);
      lean_inc(object);
      return object;
    }
    case Form::Ctor: {
      auto* out = lean_alloc_ctor(form.tag, static_cast<unsigned>(form.fields.size()),
                                  static_cast<unsigned>(form.scalars.size()));
      for (size_t i = 0; i < form.fields.size(); ++i)
        lean_ctor_set(out, static_cast<unsigned>(i),
                      rebuild(rec, form.fields[i], value, slot, host));
      if (!form.scalars.empty())
        std::memcpy(lean_ctor_scalar_cptr(out), form.scalars.data(), form.scalars.size());
      return out;
    }
    case Form::Array: {
      auto* out = lean_alloc_array(form.fields.size(), form.fields.size());
      for (size_t i = 0; i < form.fields.size(); ++i)
        lean_array_set_core(out, i, rebuild(rec, form.fields[i], value, slot, host));
      return out;
    }
    case Form::Argument:
    case Form::Object:
      lean_inc(form.object.get());
      return form.object.get();
  }
  return lean_box(0);
}

// Runs a logged call again with arguments from `value`, `slot` and `host`, and reads its values.
template <typename V, typename S, typename H>
void rerun(const Recording& rec, const Call& call, const V& value, const S& slot, const H& host,
           std::vector<std::optional<Tensor>>& computed, bool check) {
  std::vector<lean_object*> objects;
  struct Drop {
    std::vector<lean_object*>& objects;
    ~Drop() {
      for (auto* object : objects) lean_dec(object);
    }
  } drop{objects};
  for (const auto& form : call.objects) objects.push_back(rebuild(rec, form, value, slot, host));
  lean_object* out = call.thunk(objects.data());
  objects.push_back(out);
  TORCHLEAN_CHECK(!(call.io && lean_io_result_is_error(out)), "replay: a logged call failed");
  harvest(rec, call.result, out, computed, check);
}

// Capture (`replay_capture.cpp`).
// The reference counts of the replay's tensors, which `Recording::baseline` keeps at capture.
std::vector<size_t> counts(const Recording& rec);
// Wait for everything queued on the devices the recording uses.
void synchronize(const Recording& rec);
// Empty the log and give back its graphs, kept modules and pool references.
void clear(Recording& rec);
// Run the log under stream capture, one graph per segment; on failure no graph survives.
bool capture(Region& r);

// Replaying (`replay_launch.cpp`).
// The result of the next call of a replayed region, or nothing when the call goes on eagerly.
std::optional<lean_obj_res> replay(Region& r, void* function, bool io, const uint64_t* words,
                                   size_t wordCount, lean_object* const* objects,
                                   size_t objectCount);
// The region stops replaying: it computes its segment's calls so far eagerly and goes on eagerly.
void diverge(Region& r, std::string why);

}  // namespace replay
}  // namespace torchlean
