// Runtime controls: the device selected for the process and for each thread, the device of the
// running operation, the runtime settings and the count of their changes, the device memory
// statistics, and the profiler's device marks, native-call records and counters.
#include "torchlean_libtorch.h"
#include "gpu.h"
#include "replay.h"
#include "unstable.h"

#include <lean/mimalloc.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace torchlean;

std::once_flag initialization;
// Where new buffers are made: on the device selected for the calling thread
// (`torchlean_libtorch_set_thread_device`, negative when the thread selected none), else on the
// process's device. Buffers keep the device they were made on.
std::atomic<int> process_device{0};
thread_local int thread_device = -1;
// The device of the buffers the export running on this thread has read so far, negative before
// its first read (`torchlean::Operation`).
thread_local int operation_device = -1;
// How many exports are running on this thread, one inside another, and the device guard of the
// innermost.
thread_local int operations = 0;
thread_local CUDAGuardHandle operation_guard = nullptr;

int selected_device() {
  const int device = thread_device;
  return device >= 0 ? device : process_device.load();
}

// Matrix products use `rgemm`, whose bits do not depend on the shape of the call.
std::atomic<bool> reproducible_matmul{false};

// Convolutions are products of `rgemm` over their windows, in a fixed order.
std::atomic<bool> reproducible_conv{false};

// Changes to the runtime settings, which a replay region compares at its start and end.
std::atomic<uint64_t> settings_changes{0};

// Held by each setting write across its change and both of its counts, so that writes run one at
// a time and the count is odd exactly while one runs.
std::mutex settings_writer;

// The bridge's own settings, after those of `unstable::setting`.
constexpr uint32_t reproducible_matmul_id = 9, reproducible_conv_id = 10;

bool setting(uint32_t id) {
  if (id == reproducible_matmul_id) return reproducible_matmul.load();
  if (id == reproducible_conv_id) return reproducible_conv.load();
  return unstable::setting(id);
}

// Profiler (`TorchLean.LibTorch.Timing`). A mark is a timed event recorded on torch's current
// stream of a device. Its id is the slot's generation (from 1) in the high 32 bits, the device in
// bits 16 to 31 and the slot in the low 16, so 0 is never an id and a stale id, whose slot has
// since been resolved and handed out again, is rejected. Each device keeps at most `mark_slots`
// events, made when first needed and kept for the life of the process; a resolved mark gives its
// slot back. Marks of a device are timed from an anchor: when a device is marked and no mark of
// it is outstanding, its current stream is synchronized, the host clock read (`host`), a reference
// event recorded and waited for, and the clock read again; the reference ran between the two
// readings, whose distance is the anchor's error. A mark's time is `host` plus the device's elapsed
// time from the reference to the mark, scaled by the rate of the device clock against the host
// clock measured from the anchor to a closing reference taken when the mark is resolved
// (`resolve`), and its error is the larger of the two references' errors plus one unit in the
// last place and the timer's resolution of each elapsed time. A closing reference, read as an
// anchor is, becomes the device's anchor for the marks taken after it while the device has
// marks outstanding, so the elapsed times, and with them the units in the last place, span the
// time from the latest resolution of the device rather than from the first mark; a mark of the
// replaced anchor that the device reached before that reference is timed on the line to it
// (`Anchor::next`), so all marks lie on one line through consecutive references and nested
// intervals timed across a resolution stay nested. A device with
// no mark outstanding is anchored again by its next mark, except a native call's (`begin_call`),
// which is dropped instead, so that only `torchlean_profiler_mark` ever synchronizes a stream.
constexpr uint32_t mark_slots = 1u << 16;
// Native-call records kept until a profiler takes them.
constexpr size_t call_capacity = 1u << 16;

// The clock of Lean's `IO.monoNanosNow`, which reads `std::chrono::steady_clock`.
uint64_t now_ns() {
  return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                   std::chrono::steady_clock::now().time_since_epoch())
                                   .count());
}

// The far end of the line that times the marks of an anchor: a later reference, read as an anchor
// is, with the device's elapsed milliseconds `span` from the anchor to it.
struct End {
  uint64_t host = 0;
  float span = 0.0f;
  uint64_t error = 0;
};

struct Anchor {
  gpu::event reference = nullptr;
  uint64_t host = 0;
  uint64_t error = 0;
  // The closing reference that replaced this anchor as its pool's (`resolve`), set once under the
  // pool's lock: a mark of this anchor that the device reached before it is timed on the line to
  // it, so that every mark is timed on one line through consecutive references, continuous at
  // each, whenever it is resolved.
  std::optional<End> next;
  Anchor() = default;
  Anchor(const Anchor&) = delete;
  Anchor& operator=(const Anchor&) = delete;
  ~Anchor() {
    if (reference) (void)gpu::destroy(reference);
  }
};

struct Slot {
  gpu::event event = nullptr;
  uint32_t generation = 0;
  // Handed out by `take` and not yet claimed by a resolution or a release.
  bool live = false;
  std::shared_ptr<Anchor> anchor;
};

struct Pool {
  std::mutex lock;
  std::vector<Slot> slots;
  std::vector<uint32_t> free;
  // The anchor of the next mark: the latest anchor or closing reference.
  std::shared_ptr<Anchor> anchor;
  // The marks of the pool taken and not yet resolved or released.
  size_t live = 0;
};

// Marks taken and not yet resolved or released, over every device.
std::atomic<uint64_t> live_marks{0};

// The devices the mark pools have room for, as the generated kernels' per-device state
// (`kernels.cpp`). A mark on a device outside them is dropped.
constexpr size_t pool_slots = 256;

// The mark pool of device `device`, or none outside `pool_slots`. The pools are made together by
// the first call and found without a lock after that, so marks on different devices never wait for
// each other. They are never destroyed, since their events would be destroyed after the driver at
// the end of the process.
Pool* pool(int32_t device) {
  static auto* pools = new std::array<Pool, pool_slots>();
  if (device < 0 || static_cast<size_t>(device) >= pool_slots) return nullptr;
  return &(*pools)[static_cast<size_t>(device)];
}

uint64_t dropped() {
  ++profiler::counts.dropped_marks;
  return 0;
}

// A mark on `queue`, the current stream of device `device`, whose context is current: its id, or 0
// when no slot is free, when the device has no mark outstanding and `anchor` is false, or when the
// runtime fails. The caller has checked that `queue` is not capturing.
uint64_t take(int32_t device, gpu::stream queue, bool anchor_now) {
  Pool* const found = ::pool(device);
  if (!found) return dropped();
  Pool& pool = *found;
  const std::lock_guard<std::mutex> guard(pool.lock);
  if (!pool.anchor || pool.live == 0) {
    if (!anchor_now) return dropped();
    pool.anchor.reset();
    auto anchor = std::make_shared<Anchor>();
    if (gpu::stream_synchronize(queue) != gpu::ok ||
        gpu::create_timed(&anchor->reference) != gpu::ok)
      return dropped();
    anchor->host = now_ns();
    if (gpu::record(anchor->reference, queue) != gpu::ok ||
        gpu::event_synchronize(anchor->reference) != gpu::ok)
      return dropped();
    anchor->error = now_ns() - anchor->host;
    pool.anchor = std::move(anchor);
  }
  uint32_t index = 0;
  if (!pool.free.empty()) {
    index = pool.free.back();
    pool.free.pop_back();
  } else if (pool.slots.size() < mark_slots) {
    gpu::event made = nullptr;
    if (gpu::create_timed(&made) != gpu::ok) return dropped();
    index = static_cast<uint32_t>(pool.slots.size());
    pool.slots.emplace_back().event = made;
  } else {
    return dropped();
  }
  Slot& slot = pool.slots[index];
  if (gpu::record(slot.event, queue) != gpu::ok) {
    pool.free.push_back(index);
    return dropped();
  }
  slot.generation = slot.generation == UINT32_MAX ? 1 : slot.generation + 1;
  slot.live = true;
  slot.anchor = pool.anchor;
  ++pool.live;
  live_marks.fetch_add(1, std::memory_order_relaxed);
  return (uint64_t{slot.generation} << 32) | (static_cast<uint64_t>(device) << 16) | index;
}

// What resolving a mark gives: the host clock time the device reached it, within `error`
// nanoseconds, on device `device` (the low 32 bits; bit 32 is set when the drift is not
// corrected); `time` is 0 for an id that is no outstanding mark or whose time the runtime did not
// give.
struct Reading {
  uint64_t time = 0;
  uint64_t error = 0;
  uint64_t device = 0;
};

// A claimed mark: no longer live, its slot not yet free.
struct Claim {
  size_t at;
  int32_t device;
  uint32_t index;
  gpu::event event;
  std::shared_ptr<Anchor> anchor;
};

// Claims the outstanding marks among `ids`, the `at`-th of which is `ids[at]`, so that no other
// resolution or release takes them.
std::vector<Claim> claim(const std::vector<uint64_t>& ids, int count) {
  std::vector<Claim> claims;
  for (size_t at = 0; at < ids.size(); ++at) {
    const uint64_t id = ids[at];
    const auto generation = static_cast<uint32_t>(id >> 32);
    const auto device = static_cast<int32_t>((id >> 16) & 0xffff);
    const auto index = static_cast<uint32_t>(id & 0xffff);
    Pool* const found = generation == 0 || device >= count ? nullptr : ::pool(device);
    if (!found) continue;
    Pool& pool = *found;
    const std::lock_guard<std::mutex> guard(pool.lock);
    if (index >= pool.slots.size()) continue;
    Slot& slot = pool.slots[index];
    if (!slot.live || slot.generation != generation) continue;
    slot.live = false;
    claims.push_back({at, device, index, slot.event, slot.anchor});
  }
  return claims;
}

// Gives the claimed slots back to their pools.
void give_back(std::vector<Claim>& claims) noexcept {
  for (auto& claimed : claims) {
    Pool& pool = *::pool(claimed.device);
    const std::lock_guard<std::mutex> guard(pool.lock);
    pool.slots[claimed.index].anchor.reset();
    pool.free.push_back(claimed.index);
    --pool.live;
    live_marks.fetch_sub(1, std::memory_order_relaxed);
  }
  // An anchor whose last mark this was is destroyed here, outside the pools' locks.
  claims.clear();
}

// A reference event recorded on the current stream of device `device`, whose context is
// current, with that stream synchronized, between two host clock readings: the device's closing
// reference for the marks of a resolution, read as an anchor is; none while the stream captures.
std::shared_ptr<Anchor> closing(int32_t device) {
  auto reference = std::make_shared<Anchor>();
  const auto queue = static_cast<gpu::stream>(current_stream(device));
  gpu::capture_status state = gpu::not_capturing;
  if (gpu::is_capturing(queue, &state) != gpu::ok || state != gpu::not_capturing ||
      gpu::stream_synchronize(queue) != gpu::ok ||
      gpu::create_timed(&reference->reference) != gpu::ok)
    return nullptr;
  reference->host = now_ns();
  if (gpu::record(reference->reference, queue) != gpu::ok ||
      gpu::event_synchronize(reference->reference) != gpu::ok)
    return nullptr;
  reference->error = now_ns() - reference->host;
  return reference;
}

// One unit in the last place of the binary32 milliseconds `ms`, in nanoseconds, rounded up.
uint64_t unit_ns(float ms) {
  return static_cast<uint64_t>(
      std::ceil((static_cast<double>(std::nextafter(ms, INFINITY)) - ms) * 1e6));
}

// The readings of `ids`, in order, each mark's slot given back. Waits for each mark to complete.
// After the marks of a device complete, a closing reference is recorded on its current stream,
// and the device time of each mark is mapped to the host clock by the line through its anchor and
// that closing reference, both read as host clock readings at the start of their windows. When
// the device clock runs at a constant rate against the host clock between the two, the mark ran
// within the larger of their errors, plus one unit in the last place and the timer's resolution
// of each elapsed time, of the time given, however far the two clocks drift apart. Without a
// closing reference a mark is timed from its anchor alone, and bit 32 of its device word says
// that the drift is not corrected. Each closing reference then becomes the anchor of its device
// while the device has marks outstanding (`Pool::anchor`).
std::vector<Reading> resolve(const std::vector<uint64_t>& ids) {
  std::vector<Reading> readings(ids.size());
  const int count = device_count();
  auto claims = claim(ids, count);
  std::vector<bool> done(claims.size(), false);
  int32_t current = -1;
  for (size_t i = 0; i < claims.size(); ++i) {
    try {
      if (claims[i].device != current) {
        make_current(claims[i].device);
        current = claims[i].device;
      }
    } catch (...) {
      continue;
    }
    done[i] = gpu::event_synchronize(claims[i].event) == gpu::ok;
  }
  // The closing reference of each device, made when its first completed mark is timed.
  std::vector<std::shared_ptr<Anchor>> closings(static_cast<size_t>(std::max(count, 0)));
  std::vector<bool> closed(closings.size(), false);
  for (size_t i = 0; i < claims.size(); ++i) {
    if (!done[i]) continue;
    const auto& claimed = claims[i];
    const auto device = static_cast<size_t>(claimed.device);
    Reading& reading = readings[claimed.at];
    reading.device = static_cast<uint64_t>(claimed.device);
    try {
      if (claimed.device != current) {
        make_current(claimed.device);
        current = claimed.device;
      }
      if (!closed[device]) {
        closed[device] = true;
        closings[device] = closing(claimed.device);
      }
    } catch (...) {
      continue;
    }
    const Anchor& anchor = *claimed.anchor;
    float ms = 0.0f;
    if (gpu::elapsed(&ms, anchor.reference, claimed.event) != gpu::ok) continue;
    double ns = std::max(0.0, static_cast<double>(ms) * 1e6);
    // Without a closing reference the drift is not corrected, which the device word says.
    uint64_t error = anchor.error + unit_ns(ms) + gpu::timer_resolution_ns;
    bool corrected = false;
    // The line to the reference that replaced the anchor, if the mark came before it, else to
    // this resolution's closing reference.
    std::optional<End> next;
    {
      Pool& pool = *::pool(claimed.device);
      const std::lock_guard<std::mutex> guard(pool.lock);
      next = anchor.next;
    }
    std::optional<End> own;
    const Anchor* end = closings[device].get();
    float span = 0.0f;
    if (end != nullptr && end->host > anchor.host &&
        gpu::elapsed(&span, anchor.reference, end->reference) == gpu::ok && span > 0.0f)
      own = End{end->host, span, end->error};
    for (const auto& line : {next, own}) {
      if (!line || line->host <= anchor.host || ms > line->span) continue;
      // The host time between the two references over their device time: the device clock's
      // rate against the host clock, which corrects the drift between them.
      ns *= static_cast<double>(line->host - anchor.host) /
            (static_cast<double>(line->span) * 1e6);
      error = std::max(anchor.error, line->error) + unit_ns(ms) + unit_ns(line->span) +
              2 * gpu::timer_resolution_ns;
      corrected = true;
      break;
    }
    reading.time = anchor.host + static_cast<uint64_t>(std::llround(ns));
    reading.error = error;
    if (!corrected) reading.device |= uint64_t{1} << 32;
  }
  give_back(claims);
  for (size_t device = 0; device < closings.size(); ++device) {
    if (!closings[device]) continue;
    std::shared_ptr<Anchor> replaced;
    try {
      make_current(static_cast<int32_t>(device));
      Pool& pool = *::pool(static_cast<int32_t>(device));
      const std::lock_guard<std::mutex> guard(pool.lock);
      float span = 0.0f;
      const auto& c = closings[device];
      if (pool.live > 0 && pool.anchor && pool.anchor->host < c->host &&
          gpu::elapsed(&span, pool.anchor->reference, c->reference) == gpu::ok && span > 0.0f) {
        pool.anchor->next = End{c->host, span, c->error};
        replaced = std::exchange(pool.anchor, c);
      }
    } catch (...) {
    }
    // An anchor replaced here is destroyed outside the pool's lock, once its marks are resolved.
  }
  return readings;
}

// Gives the slots of the outstanding marks among `ids` back without waiting for them; an event
// still pending is recorded again by its next mark, which the runtime allows.
void release(const std::vector<uint64_t>& ids) noexcept {
  try {
    auto claims = claim(ids, device_count());
    give_back(claims);
  } catch (...) {
  }
}

// One export's native call while a profiler scope was set on its thread: its scope, the marks at
// its first buffer read and at its end, and the clock reading when it ended.
struct Call {
  uint64_t scope;
  uint64_t start;
  uint64_t stop;
  uint64_t ended;
};

// The calls one thread has recorded and no profiler has taken yet, in the order they ended. The
// thread adds to them and `torchlean_profiler_calls` takes from them, each under the records' own
// lock, which no other thread takes.
struct Records {
  std::mutex lock;
  std::deque<Call> calls;
};

// The records of every thread that has recorded a call. Their lock is taken when a thread records
// its first call and when a profiler takes calls, which also drops the records of ended threads
// that hold none.
std::mutex records_lock;
auto* records = new std::vector<std::shared_ptr<Records>>();
thread_local std::shared_ptr<Records> thread_records;

// The calls recorded over every thread and not yet taken, at most `call_capacity`.
std::atomic<size_t> waiting_calls{0};

// The profiler scope set on this thread (`torchlean_profiler_scope`), 0 for none, and the scope
// and start mark of the outermost export running on it.
thread_local uint64_t scope_id = 0;
thread_local uint64_t call_scope = 0;
thread_local int32_t call_device = -1;
thread_local uint64_t call_start = 0;

// A mark on the current stream of device `device`, or 0 while that stream captures; with `anchor`
// false, also 0 (dropped) when the device would have to be anchored.
uint64_t mark_on(int32_t device, bool anchor) {
  make_current(device);
  const auto queue = static_cast<gpu::stream>(current_stream(device));
  gpu::capture_status state = gpu::not_capturing;
  if (gpu::is_capturing(queue, &state) != gpu::ok) return dropped();
  if (state != gpu::not_capturing) return 0;
  return take(device, queue, anchor);
}

// The outermost export on this thread, in a profiler scope and outside a replay region, has read
// its first buffer, on device `device`. Its marks never anchor the device: a call on a device
// with no mark outstanding is dropped.
void begin_call(int32_t device) noexcept {
  try {
    if (const uint64_t start = mark_on(device, false)) {
      call_scope = scope_id;
      call_device = device;
      call_start = start;
    }
  } catch (...) {
    dropped();
  }
}

// The export of `begin_call` ends: its call is recorded with a mark at its end.
void end_call() noexcept {
  const uint64_t start = std::exchange(call_start, 0);
  try {
    if (const uint64_t stop = mark_on(call_device, false)) {
      if (waiting_calls.fetch_add(1, std::memory_order_relaxed) < call_capacity) {
        try {
          if (!thread_records) {
            auto made = std::make_shared<Records>();
            const std::lock_guard<std::mutex> guard(records_lock);
            records->push_back(made);
            thread_records = std::move(made);
          }
          const std::lock_guard<std::mutex> guard(thread_records->lock);
          thread_records->calls.push_back({call_scope, start, stop, now_ns()});
          return;
        } catch (...) {
        }
      }
      waiting_calls.fetch_sub(1, std::memory_order_relaxed);
      release({start, stop});
      dropped();
      return;
    }
  } catch (...) {
    dropped();
  }
  release({start});
}

// Initial policy from TORCHLEAN_CUDA_DETERMINISTIC_REDUCTIONS: unset, empty, or "0" means off.
bool deterministic_reductions_requested() {
  const char* value = std::getenv("TORCHLEAN_CUDA_DETERMINISTIC_REDUCTIONS");
  return value != nullptr && *value != '\0' && std::strcmp(value, "0") != 0;
}

}  // namespace

namespace torchlean {

namespace profiler {
constinit thread_local Counts counts{};
}  // namespace profiler

void initialize() {
  std::call_once(initialization, [] {
    unstable::initialize(deterministic_reductions_requested());
    // An empty tensor on the device initializes torch's CUDA state, as
    // `at::globalContext().lazyInitDevice(kCUDA)` does.
    aten<"empty.memory_format">({0}, tensor_options{}.dtype(kByte).device(device()));
  });
}

std::int32_t device_index() {
  return operation_device >= 0 ? operation_device : selected_device();
}

WithDevice::WithDevice(std::int32_t index) : previous_(thread_device) { thread_device = index; }

WithDevice::~WithDevice() { thread_device = previous_; }

Operation::Operation() : outer_device_(operation_device), outer_guard_(operation_guard) {
  check(aoti_torch_create_cuda_guard(selected_device(), &guard_));
  operation_device = -1;
  operation_guard = guard_;
  if (operations == 0) ++profiler::counts.calls;
  ++operations;
}

Operation::~Operation() {
  if (operations == 1 && call_start != 0) end_call();
  --operations;
  operation_guard = outer_guard_;
  operation_device = outer_device_;
  aoti_torch_delete_cuda_guard(guard_);
}

void on(std::int32_t index) {
  // Outside an export there is no operation whose device to keep.
  if (operations == 0) return;
  if (operation_device < 0) {
    check(aoti_torch_cuda_guard_set_index(operation_guard, index));
    operation_device = index;
    // The outermost export's device is fixed: with a profiler scope set, its call is timed from
    // here, unless a replay region would see the mark.
    if (scope_id != 0 && operations == 1 && call_start == 0 && !replay::region) begin_call(index);
  } else {
    TORCHLEAN_CHECK(operation_device == index, "LibTorch: one operation was given buffers on CUDA "
                    "devices ", operation_device, " and ", index,
                    "; copy one to the other's device first (Buffer.toDevice)");
  }
}

tensor_options options() { return tensor_options{}.dtype(kFloat).device(device()); }

uint64_t settings_generation() { return settings_changes.load(); }

// Every setting, then whether torch requires deterministic algorithms, which the ordered sums
// read and which a request that only warns sets without setting 2.
Settings settings() {
  Settings result{};
  for (uint32_t id = 0; id + 1 < result.size(); ++id) result[id] = setting(id) ? 1 : 0;
  result.back() = unstable::deterministic() ? 1 : 0;
  return result;
}

}  // namespace torchlean

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_runtime_status() {
  return lean_io_result_mk_ok(lean_box_uint32(device_count() > 0 ? 1u : 2u));
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_allocator_device_free_bytes() {
  TORCHLEAN_REPLAY_NEUTRAL;
  return io([] { return lean_box_uint64(memory_info(false)); });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_allocator_device_total_bytes() {
  TORCHLEAN_REPLAY_NEUTRAL;
  return io([] { return lean_box_uint64(memory_info(true)); });
}

#define TORCHLEAN_ALLOCATOR_STAT(NAME, FIELD)                                         \
  extern "C" LEAN_EXPORT lean_obj_res torchlean_libtorch_##NAME() {                 \
    TORCHLEAN_REPLAY_NEUTRAL;                                                       \
    return io([] {                                                                  \
      return lean_box_uint64(unstable::allocator_stats(torchlean::device_index()).FIELD); \
    });                                                                             \
  }
TORCHLEAN_ALLOCATOR_STAT(allocated_bytes, allocated)
TORCHLEAN_ALLOCATOR_STAT(reserved_bytes, reserved)
TORCHLEAN_ALLOCATOR_STAT(peak_allocated_bytes, peak_allocated)
TORCHLEAN_ALLOCATOR_STAT(peak_reserved_bytes, peak_reserved)
#undef TORCHLEAN_ALLOCATOR_STAT

extern "C" LEAN_EXPORT lean_obj_res torchlean_runtime_collect_allocator() {
  mi_collect(false);
  return lean_io_result_mk_ok(lean_box(0));
}

// The release of the loaded torch runtime, which may be later than the release the bridge is
// built against.
extern "C" LEAN_EXPORT lean_obj_res torchlean_libtorch_version() {
  const uint64_t version = aoti_torch_abi_version();
  const std::string release = std::to_string(version >> 56) + "." +
                              std::to_string((version >> 48) & 0xff) + "." +
                              std::to_string((version >> 40) & 0xff);
  return lean_io_result_mk_ok(lean_mk_string(release.c_str()));
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_libtorch_device_count() {
  return lean_io_result_mk_ok(lean_box_uint32(static_cast<uint32_t>(device_count())));
}

// The compute capability of CUDA device `device`, `10 * major + minor` (80 on an A100), or 0
// when CUDA is unavailable or there is no such device. A failed property read also gives 0.
extern "C" LEAN_EXPORT lean_obj_res torchlean_libtorch_compute_capability(uint32_t device) {
  uint32_t capability = 0;
  try {
    if (device < static_cast<uint32_t>(device_count())) {
      capability = compute_capability(static_cast<int32_t>(device));
    }
  } catch (...) {
    capability = 0;
  }
  return lean_io_result_mk_ok(lean_box_uint32(capability));
}

// The device the calling thread makes new buffers on.
extern "C" LEAN_EXPORT lean_obj_res torchlean_libtorch_get_device() {
  return lean_io_result_mk_ok(lean_box_uint32(static_cast<uint32_t>(selected_device())));
}

// Select the process's device. Buffers keep their device, so buffers may be alive. A replay region
// notes with each call the device selected when it is made, so a selection is neutral to it.
extern "C" LEAN_EXPORT lean_obj_res torchlean_libtorch_set_device(uint32_t index) {
  TORCHLEAN_REPLAY_NEUTRAL;
  return io([&] {
    TORCHLEAN_CHECK(index < static_cast<uint32_t>(device_count()),
                    "LibTorch: selected CUDA device does not exist");
    process_device.store(static_cast<int>(index));
    return lean_box(0);
  });
}

// Select `index` for the calling thread, or with `index + 1 == 0` withdraw the thread's selection,
// and return the selection it replaces in the same encoding (the device plus one, zero for none);
// neutral to a replay region, as `torchlean_libtorch_set_device` is.
// The thread's selection, which only the bridge's own state holds (`torchlean::state_io`).
extern "C" LEAN_EXPORT lean_obj_res torchlean_libtorch_set_thread_device(uint32_t selection) {
  const int next = static_cast<int>(selection) - 1;
  TORCHLEAN_REPLAY_NEUTRAL;
  return state_io([&] {
    initialize();
    TORCHLEAN_CHECK(next < device_count(), "LibTorch: selected CUDA device does not exist");
    const uint32_t previous = static_cast<uint32_t>(thread_device + 1);
    thread_device = next;
    return lean_box_uint32(previous);
  });
}

// A setting's reading, which runs no torch operation (`torchlean::state_io`).
extern "C" LEAN_EXPORT lean_obj_res torchlean_libtorch_get_setting(uint32_t id) {
  TORCHLEAN_REPLAY_NEUTRAL;
  return state_io([&] {
    initialize();
    return lean_box_uint32(setting(id) ? 1 : 0);
  });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_libtorch_set_setting(
    uint32_t id, uint32_t enabled) {
  return io([&] {
    TORCHLEAN_CHECK(enabled <= 1, "LibTorch: runtime boolean must be zero or one");
    const bool value = enabled != 0;
    // Counted before and after the change, so that the count is odd while it runs and a
    // replay region open across it sees a different count at its end. The lock, released after
    // the second count, keeps another write from entering between them: two writes at once would
    // leave the count even while both run, and the second could read a setting the first changes.
    const std::lock_guard<std::mutex> writer(settings_writer);
    settings_changes.fetch_add(1);
    struct Count {
      ~Count() { settings_changes.fetch_add(1); }
    } count;
    if (id == reproducible_matmul_id) reproducible_matmul.store(value);
    else if (id == reproducible_conv_id) reproducible_conv.store(value);
    else unstable::set_setting(id, value);
    return lean_box(0);
  });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_libtorch_get_memory_fraction() {
  TORCHLEAN_REPLAY_NEUTRAL;
  return io([] {
    return lean_box_float(unstable::memory_fraction(torchlean::device_index()));
  });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_libtorch_set_memory_fraction(double fraction) {
  return io([&] {
    TORCHLEAN_CHECK(std::isfinite(fraction) && fraction > 0.0 && fraction <= 1.0,
                    "LibTorch: memory fraction must be finite and in (0, 1]");
    unstable::set_memory_fraction(fraction, torchlean::device_index());
    return lean_box(0);
  });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_libtorch_synchronize() {
  TORCHLEAN_REPLAY_NEUTRAL;
  return io([] {
    synchronize();
    return lean_box(0);
  });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_libtorch_empty_cache() {
  TORCHLEAN_REPLAY_NEUTRAL;
  return io([] {
    unstable::empty_cache();
    return lean_box(0);
  });
}

// Restart the peak counters of the CUDA allocator on every device from what is allocated and
// reserved there now.
extern "C" LEAN_EXPORT lean_obj_res torchlean_libtorch_reset_peak_memory() {
  TORCHLEAN_REPLAY_NEUTRAL;
  return io([] {
    const int count = device_count();
    for (int index = 0; index < count; ++index) unstable::reset_peak_stats(index);
    return lean_box(0);
  });
}

// The profiler's exports (`TorchLean.LibTorch.Timing`). They run no torch operation and construct
// no `Operation`, so they are not counted as calls, and they work inside a replay region, where a
// mark is not taken: the region's capture would record it into a graph.
namespace {

// An `IO` result of `body`, or the IO error of the exception it throws.
template <typename F>
lean_obj_res timing(F&& body) {
  try {
    return lean_io_result_mk_ok(std::forward<F>(body)());
  } catch (const std::exception& error) {
    return lean_io_result_mk_error(lean_mk_io_error_other_error(0, lean_mk_string(error.what())));
  }
}

// The little-endian words of a byte array.
std::vector<uint64_t> words_of(b_lean_obj_arg bytes) {
  const size_t count = lean_sarray_size(bytes) / 8;
  std::vector<uint64_t> words(count);
  if (count) std::memcpy(words.data(), lean_sarray_cptr(bytes), count * 8);
  return words;
}

lean_obj_res bytes_of(const std::vector<uint64_t>& words) {
  const size_t total = words.size() * 8;
  lean_object* out = lean_alloc_sarray(1, total, total);
  if (total) std::memcpy(lean_sarray_cptr(out), words.data(), total);
  return out;
}

void push_reading(std::vector<uint64_t>& out, const Reading& reading) {
  out.push_back(reading.time);
  out.push_back(reading.error);
  out.push_back(reading.device);
}

}  // namespace

// A mark on the current stream of device `selection - 1`, or of the device selected for the
// calling thread with `selection` 0: its id, or 0 inside a replay region, while the stream
// captures, without a device, and when no mark can be taken (counted as dropped).
extern "C" LEAN_EXPORT lean_obj_res torchlean_profiler_mark(uint32_t selection) {
  if (replay::region) return lean_io_result_mk_ok(lean_box_uint64(0));
  TORCHLEAN_REPLAY_NEUTRAL;
  return timing([&] {
    const int count = device_count();
    const int device = selection == 0 ? selected_device() : static_cast<int>(selection) - 1;
    TORCHLEAN_CHECK(selection <= static_cast<uint32_t>(count), "profiler: CUDA device ",
                    selection - 1, " does not exist");
    if (count == 0) return lean_box_uint64(0);
    initialize();
    return lean_box_uint64(mark_on(device, true));
  });
}

// The readings of the marks whose ids `marks` holds as little-endian words, three words each:
// the host clock time, the error, and the device. Each outstanding mark is waited for and its slot
// given back; any other id reads time 0.
extern "C" LEAN_EXPORT lean_obj_res torchlean_profiler_resolve(b_lean_obj_arg marks) {
  TORCHLEAN_REPLAY_NEUTRAL;
  return timing([&] {
    const auto readings = resolve(words_of(marks));
    std::vector<uint64_t> out;
    out.reserve(readings.size() * 3);
    for (const auto& reading : readings) push_reading(out, reading);
    return bytes_of(out);
  });
}

// The native calls recorded under the scopes whose high 32 bits are `owner`, in the order they
// ended, each taken from the records: seven words each, the scope and the readings of its start
// and end marks (`torchlean_profiler_resolve`).
extern "C" LEAN_EXPORT lean_obj_res torchlean_profiler_calls(uint32_t owner) {
  TORCHLEAN_REPLAY_NEUTRAL;
  return timing([&] {
    std::vector<std::shared_ptr<Records>> all;
    {
      const std::lock_guard<std::mutex> guard(records_lock);
      std::erase_if(*records, [](const std::shared_ptr<Records>& held) {
        if (held.use_count() != 1) return false;
        const std::lock_guard<std::mutex> inner(held->lock);
        return held->calls.empty();
      });
      all = *records;
    }
    std::vector<Call> taken;
    for (const auto& held : all) {
      const std::lock_guard<std::mutex> guard(held->lock);
      std::deque<Call> kept;
      for (const auto& call : held->calls) {
        if (static_cast<uint32_t>(call.scope >> 32) == owner) taken.push_back(call);
        else kept.push_back(call);
      }
      held->calls.swap(kept);
    }
    waiting_calls.fetch_sub(taken.size(), std::memory_order_relaxed);
    // Each thread's calls are in the order they ended; the clock orders those of different threads.
    std::stable_sort(taken.begin(), taken.end(),
                     [](const Call& a, const Call& b) { return a.ended < b.ended; });
    std::vector<uint64_t> ids;
    ids.reserve(taken.size() * 2);
    for (const auto& call : taken) {
      ids.push_back(call.start);
      ids.push_back(call.stop);
    }
    const auto readings = resolve(ids);
    std::vector<uint64_t> out;
    out.reserve(taken.size() * 7);
    for (size_t i = 0; i < taken.size(); ++i) {
      out.push_back(taken[i].scope);
      push_reading(out, readings[2 * i]);
      push_reading(out, readings[2 * i + 1]);
    }
    return bytes_of(out);
  });
}

// Set the calling thread's profiler scope to `id`, 0 for none, and return the one it replaces.
// While it is set, the outermost export the thread runs outside a replay region is recorded as a
// native call with marks at its first buffer read and at its end. An export that reads no buffer,
// such as an upload, has no device fixed at its start and is not recorded.
extern "C" LEAN_EXPORT lean_obj_res torchlean_profiler_scope(uint64_t id) {
  return lean_io_result_mk_ok(lean_box_uint64(std::exchange(scope_id, id)));
}

// Counter `which` of `TorchLean.LibTorch.NativeCounter`: the calling thread's counts
// (`torchlean::profiler::Counts`) in their order, the marks outstanding over the process in place
// 8, the thread's host reads after them, and the scalar operands it made (`detail::kept_operand`).
extern "C" LEAN_EXPORT lean_obj_res torchlean_profiler_counter(uint32_t which) {
  const auto& counts = torchlean::profiler::counts;
  uint64_t value = 0;
  switch (which) {
    case 0: value = counts.compiles; break;
    case 1: value = counts.compile_ns; break;
    case 2: value = counts.cache_hits; break;
    case 3: value = counts.launches; break;
    case 4: value = counts.calls; break;
    case 5: value = counts.upload_bytes; break;
    case 6: value = counts.download_bytes; break;
    case 7: value = counts.dropped_marks; break;
    case 8: value = live_marks.load(std::memory_order_relaxed); break;
    case 9: value = counts.host_reads; break;
    case 10: value = torchlean::detail::operands_made; break;
    default: break;
  }
  return lean_io_result_mk_ok(lean_box_uint64(value));
}
