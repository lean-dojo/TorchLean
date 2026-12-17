// Replays (replay.h): the capture of a region's log as CUDA or HIP graphs, one per segment, the
// lifetimes of its values' memory inside the capture, and clearing a log.
#include "replay_log.h"

namespace torchlean::replay {

namespace {

// One lock per device, taken by a capture and by the synchronizations of cleanup, so that no
// recording synchronizes a device while another one captures on it.
std::mutex& device_lock(std::int32_t device) {
  // Never destroyed: a recording may be cleared while the process exits.
  static auto* locks = new std::array<std::mutex, 256>();
  return locks->at(static_cast<size_t>(device));
}

thread_local bool device_locked = false;

// The devices a recording's log uses, in increasing order: those of its calls, values and outside
// buffers.
std::set<std::int32_t> used(const Recording& rec) {
  std::set<std::int32_t> out;
  const auto add = [&](std::int32_t device) {
    if (device >= 0) out.insert(device);
  };
  for (const auto& call : rec.calls) add(call.device);
  for (const auto& value : rec.values) add(value.device);
  for (const auto& slot : rec.slots) add(slot.device);
  return out;
}

// Those and the devices of its lanes, where its graphs may still run.
std::set<std::int32_t> devices(const Recording& rec) {
  auto out = used(rec);
  for (const auto& [device, lane] : rec.lanes) out.insert(device);
  return out;
}

// The locks of a recording's devices, taken in increasing order, unless this thread holds locks
// already.
class DeviceLock {
 public:
  explicit DeviceLock(const Recording& rec) {
    if (device_locked) return;
    for (const auto device : devices(rec)) held_.emplace_back(device_lock(device));
    device_locked = !held_.empty();
  }
  DeviceLock(const DeviceLock&) = delete;
  DeviceLock& operator=(const DeviceLock&) = delete;
  ~DeviceLock() {
    if (!held_.empty()) device_locked = false;
  }

 private:
  std::vector<std::unique_lock<std::mutex>> held_;
};

}  // namespace

std::vector<size_t> counts(const Recording& rec) {
  std::vector<size_t> out;
  out.reserve(2 * (rec.values.size() + rec.slots.size()));
  const auto count = [&](const std::optional<Tensor>& tensor) {
    const auto id = tensor ? identity(*tensor) : unstable::tensor_identity{};
    out.push_back(id.tensor_uses);
    out.push_back(id.storage_uses);
  };
  for (const auto& value : rec.values) count(value.tensor);
  for (const auto& slot : rec.slots) count(slot.tensor);
  return out;
}

// Wait for everything queued on the devices the recording uses.
void synchronize(const Recording& rec) {
  DeviceLock lock(rec);
  for (const auto d : devices(rec)) {
    OnDevice device(d);
    warn_driver(gpu::synchronize());
  }
}

void clear(Recording& rec) {
  // Work queued for the replay's tensors, launches, island copies and recomputations alike,
  // finishes before they go; what follows (graphs, kept modules, pool references) goes under the
  // device lock too.
  DeviceLock lock(rec);
  if (!rec.calls.empty() || !rec.segments.empty()) synchronize(rec);
  rec.launched = false;
  rec.calls.clear();
  rec.values.clear();
  rec.slots.clear();
  rec.uploads.clear();
  rec.constants.clear();
  rec.baseline.clear();
  rec.deviceBytes = rec.hostBytes = 0;
  for (const auto& segment : rec.segments) {
    if (!segment.graph) continue;
    try {
      OnDevice device(segment.device);
      warn_driver(gpu::destroy(segment.graph));
    } catch (const std::exception& error) {
      std::fprintf(stderr, "torchlean replay: %s\n", error.what());
    }
  }
  rec.segments.clear();
  rec.dying.clear();
  rec.kept.clear();
  rec.guarded = false;
  // The graphs' memory goes back once nothing references it: one release for each reference a
  // capture took, on each device and on the pinned allocator.
  for (auto& [device, lane] : rec.lanes) {
    lane.missed.reset();
    // The workspaces of the graphs' matrix products for the lane's stream go with them; a capture
    // makes them again.
    lane.clear_workspaces();
    for (; lane.holds > 0; --lane.holds) {
      try {
        unstable::release_device_pool(device, rec.pool);
      } catch (const std::exception&) {
      }
    }
  }
  for (; rec.hostHolds > 0; --rec.hostHolds) {
    try {
      unstable::release_host_pool(rec.pool);
    } catch (const std::exception&) {
    }
  }
}

namespace {

std::string driver_message(gpu::status error) {
  const char* message = gpu::message(error);
  return message ? message : "unknown error";
}

// A new tensor of `count` entries of `dtype` on CUDA device `device`.
Tensor device_tensor(int64_t count, ScalarType dtype, std::int32_t device) {
  return aten<"empty.memory_format">({count},
                                     tensor_options{}.dtype(dtype).device(Device(kCUDA, device)));
}

// `at::empty({count}, at::TensorOptions().dtype(dtype).pinned_memory(true))`: a host vector in
// page-locked memory, which a copy to the device reads without blocking.
Tensor pinned_tensor(size_t count, ScalarType dtype) {
  const int64_t size = static_cast<int64_t>(count), stride = 1;
  AtenTensorHandle result = nullptr;
  check(aoti_torch_empty_strided_pinned(1, &size, &stride, code(dtype),
                                        aoti_torch_device_type_cpu(), 0, &result));
  return Tensor(result);
}

// A tensor on the memory of `t` that does not own it, as `at::from_blob` with a deleter that
// does nothing.
Tensor unowned(const Tensor& t) {
  AtenTensorHandle result = nullptr;
  check(aoti_torch_create_tensor_from_blob(t.data_ptr(), t.dim(), t.sizes().data(),
                                           t.strides().data(), 0, code(t.scalar_type()),
                                           aoti_torch_device_type_cuda(), t.get_device_index(),
                                           &result));
  return Tensor(result);
}

// The id of the capture `stream` is part of, if it is capturing, as
// `c10::cuda::captureIdMayInitCtx`. A thread without the stream's context gets none.
std::optional<uint64_t> capture_id(gpu::stream stream) {
  gpu::capture_status status = gpu::not_capturing;
  uint64_t id = 0;
  if (gpu::capture_info(stream, &status, &id) != gpu::ok) return std::nullopt;
  return status == gpu::capturing ? std::make_optional<uint64_t>(id) : std::nullopt;
}

// Tensors of the replay for the buffers an island makes, which later segments read.
void allocate(const Recording& rec, const Form& form,
              std::vector<std::optional<Tensor>>& computed) {
  if (form.kind == Form::Value) {
    const auto& value = rec.values[form.index];
    computed[form.index] = device_tensor(value.numel, value.dtype, value.device);
  }
  for (const auto& field : form.fields) allocate(rec, field, computed);
}

// The memory the captured replay holds. On its devices: the segments of its pool and those of each
// lane's stream that hold its islands' results or its matrix products' workspaces, as the
// allocator reports them (not those of an earlier pool of the lane whose values are still held),
// or where it cannot, the storages of the values the graphs keep and of its islands' results,
// which those segments can exceed; and its copies of the outside buffers and its guards' flags. On
// the host: the pinned staging of its uploads and of its calls' host vectors.
void measure(Recording& rec) {
  std::unordered_set<const void*> seen;
  size_t outside = 0, kept = 0;
  const auto add = [&](const Tensor& t, size_t& total) {
    if (seen.insert(identity(t).storage).second) total += storage_bytes(t);
  };
  for (const auto& slot : rec.slots)
    if (slot.tensor) add(*slot.tensor, outside);
  // An island's results are not managed.
  std::map<std::int32_t, std::vector<const void*>> blocks;
  for (const auto& value : rec.values)
    if (value.tensor && !value.managed) {
      add(*value.tensor, kept);
      if (const void* data = value.tensor->data_ptr()) blocks[value.device].push_back(data);
    }
  std::optional<size_t> segments = 0;
  for (const auto& [device, lane] : rec.lanes) {
    if (lane.missed) add(*lane.missed, outside);
    std::optional<size_t> held;
    try {
      held = unstable::held_bytes(device, rec.pool, lane.raw, blocks[device]);
    } catch (const std::exception&) {
    }
    if (segments && held) *segments += *held;
    else segments.reset();
  }
  rec.deviceBytes = outside + segments.value_or(kept);
  rec.hostBytes = 0;
  for (const auto& upload : rec.uploads)
    if (upload.staging) rec.hostBytes += storage_bytes(*upload.staging);
  for (const auto& constant : rec.constants)
    if (constant.staging) rec.hostBytes += storage_bytes(*constant.staging);
}

// A lane for each device the log uses; the lane of an earlier log on the same device is kept, and
// one on a device the log does not use goes.
void choose_lanes(Recording& rec) {
  const auto wanted = used(rec);
  for (auto it = rec.lanes.begin(); it != rec.lanes.end();)
    it = wanted.count(it->first) ? std::next(it) : rec.lanes.erase(it);
  for (const auto device : wanted) rec.lanes.try_emplace(device, device);
}

// While it lives, each lane's stream is torch's current stream of the lane's device
// (`cuda_stream_guard`), and then the earlier ones again, restored in the reverse order.
class OnLanes {
 public:
  explicit OnLanes(Recording& rec) {
    try {
      for (auto& [device, lane] : rec.lanes)
        guards_.push_back(std::make_unique<cuda_stream_guard>(lane.raw, device));
    } catch (...) {
      restore();
      throw;
    }
  }
  OnLanes(const OnLanes&) = delete;
  OnLanes& operator=(const OnLanes&) = delete;
  ~OnLanes() { restore(); }

 private:
  void restore() {
    while (!guards_.empty()) guards_.pop_back();
  }
  std::vector<std::unique_ptr<cuda_stream_guard>> guards_;
};

// Why the graphs cannot run here, if they cannot.
std::optional<std::string> unsupported() {
  if (const char* why = unstable::graphs_unsupported()) return why;
  return std::nullopt;
}

// The capture of one segment's graph on a lane, as `at::cuda::CUDAGraph` captures it: the lane's
// allocations go to the recording's pool from before the capture begins (the routing takes a
// reference, which `clear` gives back) until after it ends, and the lane is marked as capturing
// while its stream captures, for the allocator and for the kernel cache (`note_capture`), whose
// modules evicted meanwhile on this thread or of this device stay loaded. The destructor undoes
// whatever a capture that does not end began.
class Take {
 public:
  Take(Recording& rec, Lane& lane) : rec_(rec), lane_(lane) {}
  Take(const Take&) = delete;
  Take& operator=(const Take&) = delete;
  ~Take() {
    if (open_) unwind();
  }

  void begin() {
    open_ = true;
    auto& rec = rec_;
    auto& lane = lane_;
    const auto capture = rec.capture;
    OnDevice device(lane.device);
    // An allocation goes to the pool when its stream is part of this capture.
    const unstable::stream_filter ours = [capture](void* stream) {
      const auto id = capture_id(static_cast<gpu::stream>(stream));
      return id.has_value() && *id == capture->load();
    };
    try {
      unstable::begin_device_pool(lane.device, rec.pool, ours);
    } catch (...) {
      // The allocator takes its reference before it can fail to route.
      try {
        if (static_cast<unsigned>(unstable::device_pool_uses(lane.device, rec.pool)) > lane.holds)
          ++lane.holds;
      } catch (const std::exception&) {
      }
      throw;
    }
    ++lane.holds;
    routed_ = true;
    unstable::begin_host_pool(rec.pool, ours);
    ++rec.hostHolds;
    host_ = true;
    note_capture(lane.device, true);
    noted_ = true;
    check_driver(gpu::begin_capture(lane.raw));
    capturing_ = true;
    unstable::mark_capture(lane.device, true);
    marked_ = true;
    const auto id = capture_id(lane.raw);
    TORCHLEAN_CHECK(id.has_value(), "replay: a capture that did not begin");
    *rec.capture = *id;
  }

  // The segment's graph, null when it has no nodes.
  gpu::graph_exec end() {
    auto& lane = lane_;
    OnDevice device(lane.device);
    gpu::graph graph = nullptr;
    const gpu::status ended = gpu::end_capture(lane.raw, &graph);
    capturing_ = false;
    struct Destroy {
      gpu::graph graph;
      ~Destroy() {
        if (graph) warn_driver(gpu::destroy(graph));
      }
    } destroy{graph};
    unmark(true);
    open_ = false;
    check_driver(ended);
    TORCHLEAN_CHECK(graph != nullptr, "replay: a capture without a graph");
    size_t nodes = 0;
    check_driver(gpu::nodes(graph, &nodes));
    if (nodes == 0) return nullptr;
    gpu::graph_exec exec = nullptr;
    check_driver(gpu::instantiate(&exec, graph));
    return exec;
  }

 private:
  // The lane stops counting as capturing and stops routing to the pool, as far as `begin` got.
  void unmark(bool checked) {
    const auto quietly = [&](auto&& body) {
      if (checked) return body();
      try {
        body();
      } catch (const std::exception&) {
      }
    };
    if (marked_) {
      quietly([&] { unstable::mark_capture(lane_.device, false); });
      marked_ = false;
    }
    if (noted_) {
      // The modules the cache kept back unload now, unless another capture under way on this
      // thread or on their device still holds them back.
      quietly([&] { note_capture(lane_.device, false); });
      noted_ = false;
    }
    if (routed_) {
      quietly([&] { unstable::end_device_pool(lane_.device, rec_.pool); });
      routed_ = false;
    }
    if (host_) {
      quietly([&] { unstable::end_host_pool(rec_.pool); });
      host_ = false;
    }
    *rec_.capture = 0;
  }

  void unwind() noexcept {
    try {
      if (capturing_) {
        gpu::graph graph = nullptr;
        OnDevice device(lane_.device);
        (void)gpu::end_capture(lane_.raw, &graph);
        if (graph) (void)gpu::destroy(graph);
        capturing_ = false;
      }
    } catch (const std::exception&) {
    }
    unmark(false);
    open_ = false;
  }

  Recording& rec_;
  Lane& lane_;
  bool routed_ = false, marked_ = false, noted_ = false, host_ = false, capturing_ = false,
       open_ = false;
};

// The memory of the region's values inside a capture. Values on one storage are a group (a copy
// of a whole buffer is the buffer itself); a group
// dies after the last call that reads any of its values or holds a handle on one when the region
// recorded. Once it dies and nothing outside the log may still read it (no handle outlived the
// recorded region, no island made it, it is not an outside buffer's copy), the capture lets its
// memory go back to the pool, which the following calls' allocations may reuse within the same
// stream order, and keeps a view of it that does not own it. A replay later checks, before
// launching a segment that may reuse such memory, that no handle on those values is alive.
class Lifetimes {
 public:
  Lifetimes(Region& r, const std::vector<Slot>& slots)
      : r_(r), rec_(*r.recording), bucket_(rec_.calls.size()) {
    for (size_t i = 0; i < rec_.calls.size(); ++i)
      if (!rec_.calls[i].island) last_captured_ = i;
    for (const auto& slot : slots)
      if (slot.tensor) outside_.insert(identity(*slot.tensor).storage);
    for (uint32_t v = 0; v < rec_.values.size(); ++v) {
      auto& value = rec_.values[v];
      value.managed = false;
      if (v < r.handles.size() && r.handles[v] > 0) value.escapes = true;
    }
  }

  // Call `i` made its values: each joins the group of its storage.
  void made(size_t i, const std::vector<std::optional<Tensor>>& computed) {
    for (; next_ < rec_.values.size() && rec_.values[next_].call <= i; ++next_) {
      const auto v = static_cast<uint32_t>(next_);
      if (!computed[v]) continue;
      const auto& t = *computed[v];
      const auto* storage = identity(t).storage;
      auto [it, fresh] = of_.try_emplace(storage, static_cast<uint32_t>(groups_.size()));
      if (fresh) {
        Group g;
        g.bytes = storage_bytes(t);
        g.escapes = outside_.count(storage) > 0;
        groups_.push_back(std::move(g));
      }
      auto& g = groups_[it->second];
      g.members.push_back(v);
      g.storage = storage;
      const auto& value = rec_.values[v];
      g.escapes = g.escapes || value.escapes;
      uint32_t death = value.last;
      if (v < r_.released.size() && r_.released[v] > 0) death = std::max(death, r_.released[v] - 1);
      g.death = std::max(g.death, death);
      if (g.death < bucket_.size()) bucket_[g.death].push_back(it->second);
    }
  }

  // After call `i`: the groups that die there give their memory back. After the last captured
  // call nothing could reuse it, and nothing would check the handles on it.
  void release(size_t i, std::vector<std::optional<Tensor>>& computed) {
    if (i >= last_captured_) return;
    for (const auto k : bucket_[i]) {
      auto& g = groups_[k];
      if (g.done || g.death != i) continue;
      g.done = true;
      of_.erase(g.storage);
      if (g.escapes || g.bytes < kManaged) continue;
      for (const auto v : g.members) {
        computed[v] = unowned(*computed[v]);
        rec_.values[v].managed = true;
      }
      released_.emplace_back(i, k);
    }
  }

  // Each managed group's values are the dying values of the first segment after its death.
  void assign(const std::vector<size_t>& segment_of) {
    rec_.dying.assign(rec_.segments.size(), {});
    for (const auto& [i, k] : released_) {
      size_t j = i + 1;
      while (j < rec_.calls.size() && rec_.calls[j].island) ++j;
      if (j >= rec_.calls.size()) continue;
      const auto s = segment_of[j];
      if (s >= rec_.dying.size()) continue;
      for (const auto v : groups_[k].members) rec_.dying[s].push_back(v);
    }
  }

 private:
  // Below this a storage keeps its memory: the bookkeeping would cost more than it saves.
  static constexpr size_t kManaged = 64 * 1024;
  struct Group {
    std::vector<uint32_t> members;
    const void* storage = nullptr;
    size_t bytes = 0;
    uint32_t death = 0;
    bool escapes = false;
    bool done = false;
  };
  Region& r_;
  Recording& rec_;
  std::vector<Group> groups_;
  std::unordered_map<const void*, uint32_t> of_;
  std::unordered_set<const void*> outside_;
  std::vector<std::vector<uint32_t>> bucket_;
  std::vector<std::pair<size_t, uint32_t>> released_;
  size_t next_ = 0;
  size_t last_captured_ = 0;
};

}  // namespace

// Run the log under stream capture, one graph per segment, reading outside buffers from slots and
// host arrays from staging; the run computes nothing. On failure no graph survives.
bool capture(Region& r) {
  auto& rec = *r.recording;
  DeviceLock lock(rec);
  if (const auto why = unsupported()) {
    rec.reason = "graphs cannot run here: " + *why;
    rec.state = Recording::State::Off;
    return false;
  }
  OnDevice device(rec.home);
  choose_lanes(rec);
  std::vector<std::optional<Tensor>> computed(rec.values.size());
  rec.pool = unstable::new_graph_pool();
  std::optional<Take> take;
  try {
    for (auto& slot : rec.slots) slot.tensor = device_tensor(slot.numel, slot.dtype, slot.device);
    for (auto& upload : rec.uploads) {
      upload.staging = pinned_tensor(upload.count, upload.dtype);
      upload.staged = Owned();
    }
    for (auto& constant : rec.constants)
      constant.staging = pinned_tensor(constant.count, constant.dtype);
    if (rec.guarded)
      for (auto& [d, lane] : rec.lanes)
        lane.missed = aten<"zeros">(ints{}, tensor_options{}.dtype(kBool).device(Device(kCUDA, d)));
    // Each device's work goes to its lane's stream.
    OnLanes on_lanes(rec);
    // Matrix products find their workspaces for each lane's stream made, outside the graphs.
    for (const auto& [d, lane] : rec.lanes) {
      OnDevice guard(d);
      void* blas = nullptr;
      check(torch_get_current_cuda_blas_handle(&blas));
      unstable::prepare_blas_lt();
    }
    const no_grad grad_mode;
    Depth inside;
    r.capturing = true;
    // Ends the segment under way, on the device of its calls; a segment without calls has no
    // graph.
    const auto shut = [&](bool any, std::int32_t on) {
      if (any) {
        rec.segments.push_back({take->end(), on});
        take.reset();
      } else {
        rec.segments.push_back({nullptr, on});
      }
    };
    bool any = false;
    // About sixteen graphs a region: each launches as soon as its calls are replayed, so the device
    // runs one while the host replays the next.
    const size_t chunk = std::max<size_t>(64, (rec.calls.size() + 15) / 16);
    // A segment ends at a chunk or an island, so there are at most as many as calls, plus one.
    rec.segments.reserve(rec.calls.size() + 1);
    size_t start = 0;
    for (auto& call : rec.calls) call.starts = false;
    Lifetimes lifetimes(r, rec.slots);
    // The segment each call's graph is part of; an island's is the next one.
    std::vector<size_t> segment_of(rec.calls.size(), 0);
    // The device of the segment under way.
    std::int32_t on = rec.home;
    for (size_t i = 0; i < rec.calls.size(); ++i) {
      if (any && !rec.calls[i].island &&
          (i - start >= chunk || rec.calls[i].device != on)) {
        shut(true, on);
        any = false;
        rec.calls[i].starts = true;
      }
      const auto& call = rec.calls[i];
      if (call.island) {
        shut(any, on);
        any = false;
        // The island runs in each region; the next segments read copies of its buffers.
        allocate(rec, call.result, computed);
        segment_of[i] = rec.segments.size();
        lifetimes.made(i, computed);
        lifetimes.release(i, computed);
        continue;
      }
      if (!any) {
        on = call.device;
        auto lane = rec.lanes.find(on);
        TORCHLEAN_CHECK(lane != rec.lanes.end(), "replay: a call on a device without a lane");
        take.emplace(rec, lane->second);
        take->begin();
        any = true;
        start = i;
      }
      r.current = i;
      r.uploaded = 0;
      r.staged = 0;
      r.guarded = 0;
      WithDevice selected(call.selected);
      rerun(rec, call,
            [&](uint32_t v) -> const Tensor& {
              TORCHLEAN_CHECK(computed[v].has_value(), "replay: a value read before it is made");
              return *computed[v];
            },
            [&](uint32_t k) -> const Tensor& { return *rec.slots[k].tensor; },
            [&](uint32_t u) -> lean_object* {
              for (const auto& form : call.objects)
                if (form.kind == Form::Host && form.index == u) return form.object.get();
              ::torchlean::fail("replay: an upload without its host array");
            },
            computed, true);
      TORCHLEAN_CHECK(r.uploaded == call.uploads.size(), "replay: a call made fewer uploads");
      TORCHLEAN_CHECK(r.staged == call.constants.size(), "replay: a call staged fewer vectors");
      TORCHLEAN_CHECK(r.guarded == call.guards.size(), "replay: a call read fewer guards");
      segment_of[i] = rec.segments.size();
      lifetimes.made(i, computed);
      lifetimes.release(i, computed);
    }
    r.current.reset();
    shut(any, on);
    r.capturing = false;
    lifetimes.assign(segment_of);
  } catch (const std::exception& error) {
    r.current.reset();
    r.capturing = false;
    // A capture under way, or one an operation invalidated, ends; allocations stop going to the
    // pool. The references the captures took go back with the graphs, in `clear`.
    take.reset();
    // An operation that fails during capture leaves its error to the next check.
    const auto last = gpu::take_runtime_error();
    computed.clear();
    for (auto& slot : rec.slots) slot.tensor.reset();
    for (auto& upload : rec.uploads) {
      upload.staging.reset();
      upload.staged = Owned();
    }
    for (auto& constant : rec.constants) constant.staging.reset();
    // Any other error, or a fault of a device, fails the region rather than the capture.
    gpu::status health = gpu::ok;
    // A stream that the failure left capturing cannot serve again: the replay stops, and the
    // stream is given up rather than destroyed.
    bool stuck = false;
    for (auto& [d, lane] : rec.lanes) {
      OnDevice guard(d);
      const gpu::status synchronized = gpu::synchronize();
      if (health == gpu::ok) health = synchronized;
      gpu::capture_status status = gpu::not_capturing;
      if (gpu::is_capturing(lane.raw, &status) != gpu::ok || status != gpu::not_capturing) {
        lane.raw = nullptr;
        stuck = true;
      }
    }
    (void)gpu::take_runtime_error();
    if (last != gpu::ok && !gpu::capture_error(last))
      throw std::runtime_error("replay: " + driver_message(last));
    if (health != gpu::ok)
      throw std::runtime_error("replay: " + driver_message(health));
    rec.reason = std::string("capture failed: ") + error.what();
    if (stuck) {
      rec.reason += " (a stream stayed capturing)";
      rec.state = Recording::State::Off;
    }
    return false;
  }
  for (size_t v = 0; v < computed.size(); ++v) {
    if (!computed[v]) {
      rec.reason = "capture made no tensor for a value";
      clear(rec);
      return false;
    }
    rec.values[v].tensor = std::move(computed[v]);
  }
  rec.baseline = counts(rec);
  measure(rec);
  for (auto& [d, lane] : rec.lanes)
    if (!lane.done) {
      OnDevice guard(d);
      check_driver(gpu::create(&lane.done));
    }
  rec.launched = false;
  return true;
}

Recording::~Recording() {
  try {
    clear(*this);
    lanes.clear();
  } catch (const std::exception&) {
  }
}

}  // namespace torchlean::replay
