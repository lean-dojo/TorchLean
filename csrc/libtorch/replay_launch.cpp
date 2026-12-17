// Replays (replay.h): a region replaying its log, which launches the graphs segment by segment,
// checks the first replay of a capture, and goes on eagerly when a call disagrees; and the Lean
// controls of a replay.
#include "replay_log.h"

namespace torchlean::replay {

namespace {

std::atomic<uint64_t> epochs{0};
// Graph launches in this process, and replayed regions whose guards missed.
std::atomic<uint64_t> launches{0};
std::atomic<uint64_t> missedRegions{0};
// Whether regions record and replay at all: with TORCHLEAN_REPLAY=0 no region opens, so every
// region's calls run one by one.
const bool replaying = [] {
  const char* value = std::getenv("TORCHLEAN_REPLAY");
  return value == nullptr || std::strcmp(value, "0") != 0;
}();
// Whether the first replay of each capture is checked against the calls run one by one.
std::atomic<bool> checking{[] {
  const char* value = std::getenv("TORCHLEAN_REPLAY_CHECK");
  return value != nullptr && std::strcmp(value, "1") == 0;
}()};

// The bookkeeping of a log's calls run again one by one (`recompute`, `verify`): a value made by a
// call from `from` on is kept until the last call that reads it has run (`Value::last`) and is then
// dropped, unless a live handle of the region names it or a handle on it outlived the recorded
// region (`Value::escapes`), which keeps it to the end, where those handles may receive it. So the
// computation holds the values the calls still need, as the capture does (`Lifetimes::release`),
// not every value of the log.
struct Lifetimes {
  std::vector<bool> kept;
  // The values made by each call, and the values whose last reader each call is.
  std::vector<std::vector<uint32_t>> made, dying;
  Lifetimes(Region& r, size_t from, size_t to) : made(to), dying(to) {
    const auto& rec = *r.recording;
    kept.assign(rec.values.size(), false);
    {
      std::lock_guard<std::mutex> lock(r.lock);
      for (const auto* buffer : r.live) {
        const uint32_t tag = buffer->replay_value;
        if (!(tag & kSlot) && tag < kept.size()) kept[tag] = true;
      }
    }
    for (uint32_t v = 0; v < rec.values.size(); ++v) {
      const auto& value = rec.values[v];
      if (value.escapes) kept[v] = true;
      if (value.call < from || value.call >= to) continue;
      made[value.call].push_back(v);
      const size_t death = std::max(value.call, value.last);
      if (death < to) dying[death].push_back(v);
      else kept[v] = true;
    }
  }
  // After call `i`: the values that no later call reads and no handle needs are dropped.
  void release(size_t i, std::vector<std::optional<Tensor>>& computed) const {
    for (const auto v : dying[i])
      if (!kept[v]) computed[v].reset();
  }
};

// Compute the calls of the segment under way that the region replayed so far eagerly, with this
// region's inputs, and put their results into the handles the region gave out. The segments
// before it have been launched, so their values are computed.
void recompute(Region& r) {
  auto& rec = *r.recording;
  Depth inside;
  std::vector<std::optional<Tensor>> computed(rec.values.size());
  r.recomputing = true;
  struct Done {
    Region& r;
    ~Done() {
      r.recomputing = false;
      r.current.reset();
    }
  } done{r};
  // A managed value the graphs computed is a view that does not own its memory, which the pool may
  // give to the next graphs or free: what the calls make from it, or the handles on it, get a copy
  // of their own, one for each value, so that aliases of it stay aliases.
  std::unordered_map<uint32_t, Tensor> owned;
  const auto graph_value = [&](uint32_t v) -> Tensor {
    const auto& value = rec.values[v];
    TORCHLEAN_CHECK(value.tensor.has_value(), "replay: a value the graphs do not have");
    if (!value.managed) return *value.tensor;
    auto it = owned.find(v);
    if (it == owned.end()) it = owned.emplace(v, aten<"clone">(*value.tensor)).first;
    return it->second;
  };
  const Lifetimes lifetimes(r, r.from, r.cursor);
  for (size_t i = r.from; i < r.cursor; ++i) {
    const auto& hosts = r.hosts[i];
    r.current = i;
    r.guarded = 0;
    WithDevice selected(rec.calls[i].selected);
    rerun(rec, rec.calls[i],
          [&](uint32_t v) -> Tensor {
            if (rec.values[v].call < r.from) return graph_value(v);
            TORCHLEAN_CHECK(computed[v].has_value(), "replay: a value read before it is made");
            return *computed[v];
          },
          [&](uint32_t k) -> const Tensor& {
            TORCHLEAN_CHECK(rec.slots[k].bound.has_value(), "replay: an outside buffer not given");
            return *rec.slots[k].bound;
          },
          [&](uint32_t u) -> lean_object* {
            for (const auto& [index, object] : hosts)
              if (index == u) return object.get();
            ::torchlean::fail("replay: an upload without its host array");
          },
          computed, false);
    lifetimes.release(i, computed);
  }
  // A value made before the segment is the graphs'; any other is what the calls just computed, or
  // the outside buffer itself, which the segment's copies have yet to bring in.
  // A handle on such a value keeps the reference to it that it has.
  const auto patched = [&](uint32_t u, bool& kept) -> std::optional<Tensor> {
    kept = false;
    if (u & kSlot) return rec.slots[u & kIndex].bound;
    if (rec.values[u].call < r.from) {
      if (rec.values[u].managed) return graph_value(u);
      kept = true;
      return std::nullopt;
    }
    return computed[u];
  };
  std::lock_guard<std::mutex> lock(r.lock);
  for (auto* buffer : r.live) {
    bool kept = false;
    auto tensor = patched(buffer->replay_value, kept);
    if (kept) continue;
    TORCHLEAN_CHECK(tensor.has_value(), "replay: a handle without its value");
    buffer->tensor = reference(*tensor);
  }
}

void abandon(Region& r);

// A launch or a recomputation failed: the handles the region gave out are dropped, so that
// reading one fails rather than reading what may not have been computed, the replay stops, and
// the region goes on as usual; its end reports `why`.
void fail(Region& r, std::string why) {
  std::fprintf(stderr, "torchlean replay: %s; the region's handles are dropped\n", why.c_str());
  r.failure = std::move(why);
  r.mode = Mode::Eager;
  abandon(r);
}

}  // namespace

void diverge(Region& r, std::string why) {
  r.recording->reason = std::move(why);
  r.mode = Mode::Eager;
  try {
    recompute(r);
  } catch (const std::exception& error) {
    fail(r, std::string("replay: recomputing the region failed: ") + error.what());
  }
}

namespace {

void strike(Recording& rec) {
  clear(rec);
  rec.state = ++rec.strikes >= 2 ? Recording::State::Off : Recording::State::Empty;
}

// Torch's current stream of `device`.
gpu::stream current(std::int32_t device) {
  return static_cast<gpu::stream>(current_stream(device));
}

gpu::address address(const Tensor& t) { return reinterpret_cast<gpu::address>(t.data_ptr()); }

void note(const Recording& rec, const char* outcome);

// Whether a handle is alive on a value whose memory the segment under way may reuse: the region
// then goes on eagerly before it launches.
bool outlives(Region& r) {
  const auto& rec = *r.recording;
  if (r.segment >= rec.dying.size() || rec.dying[r.segment].empty()) return false;
  std::unordered_set<uint32_t> alive;
  {
    std::lock_guard<std::mutex> lock(r.lock);
    for (const auto* buffer : r.live)
      if (!(buffer->replay_value & kSlot)) alive.insert(buffer->replay_value);
  }
  for (const auto v : rec.dying[r.segment])
    if (alive.count(v)) return true;
  return false;
}

// Copy in the outside buffers given since the last launch and launch the graph of the segment
// under way, each on the current stream of its device, so the graph runs after the copies and
// after the work queued before it there; the last segment also records the region's end on each
// lane's device and lets the outside buffers go.
void launch(Region& r, bool last, bool keep = false) {
  auto& rec = *r.recording;
  r.copied.resize(rec.slots.size(), false);
  // The checks of this region's guards start clear.
  if (rec.guarded && !r.checking) {
    for (const auto& [d, lane] : rec.lanes) {
      OnDevice device(d);
      const auto& missed = *lane.missed;
      check_driver(gpu::fill(address(missed), 0, bytes(missed), current(d)));
    }
    r.checking = true;
  }
  for (size_t k = 0; k < rec.slots.size(); ++k) {
    auto& slot = rec.slots[k];
    if (r.copied[k] || !slot.bound) continue;
    OnDevice device(slot.device);
    check_driver(gpu::copy(address(*slot.tensor), address(*slot.bound),
                                   bytes(*slot.tensor), current(slot.device)));
    r.copied[k] = true;
  }
  TORCHLEAN_CHECK(r.segment < rec.segments.size(), "replay: more segments than captured");
  const auto& segment = rec.segments[r.segment];
  if (segment.graph) {
    OnDevice device(segment.device);
    check_driver(gpu::launch(segment.graph, current(segment.device)));
    rec.launched = true;
    launches.fetch_add(1, std::memory_order_relaxed);
  }
  if (!last) return;
  for (size_t k = 0; k < rec.slots.size(); ++k)
    TORCHLEAN_CHECK(r.copied[k], "replay: an outside buffer was not given");
  for (const auto& [d, lane] : rec.lanes) {
    OnDevice device(d);
    check_driver(gpu::record(lane.done, current(d)));
  }
  if (!keep)
    for (auto& slot : rec.slots) slot.bound.reset();
}

// Wait for the end of the last region the replay launched, on each of its devices.
void wait_done(const Recording& rec) {
  for (const auto& [d, lane] : rec.lanes) {
    if (!lane.done) continue;
    OnDevice device(d);
    check_driver(gpu::event_synchronize(lane.done));
  }
}

// The first replay of a capture, checked: once its graphs have run, the log's calls run again one
// by one on this region's inputs, and every value the graphs computed and kept must have their
// bytes (values whose memory the graphs reuse are not compared). Each value is compared on the
// device when its call has run, and dropped after its last reader (`Lifetimes`), so the check holds
// what the calls still need rather than every value of the log; the verdicts are combined on the
// device and read once. Native buffers are never written after they are made, so comparing a
// value when it is made is comparing it at the end. On a mismatch the region's handles get the
// values just computed and the replay stops. A check that cannot run (memory, say) fails the
// region: its handles are dropped and its end throws, so a run that asked for checks never takes
// unchecked results.
bool verify(Region& r) {
  auto& rec = *r.recording;
  struct Unbind {
    Recording& rec;
    ~Unbind() {
      for (auto& slot : rec.slots) slot.bound.reset();
    }
  } unbind{rec};
  std::vector<std::optional<Tensor>> computed(rec.values.size());
  try {
    wait_done(rec);
    Depth inside;
    const no_grad grad_mode;
    r.recomputing = true;
    struct Done {
      Region& r;
      ~Done() {
        r.recomputing = false;
        r.current.reset();
      }
    } done{r};
    const Lifetimes lifetimes(r, 0, rec.calls.size());
    // The compared values in order, each one's verdict a Boolean on its device, and their
    // conjunction per device.
    std::vector<std::pair<uint32_t, Tensor>> verdicts;
    std::vector<std::pair<std::int32_t, Tensor>> agree;
    std::optional<uint32_t> differs;
    const auto compare = [&](uint32_t v) {
      const auto& value = rec.values[v];
      if (value.managed || !computed[v] || !value.tensor) return;
      // `at::equal` of the two values' bytes.
      const auto graph = aten<"view.dtype">(aten<"contiguous">(*value.tensor), kByte);
      const auto eager = aten<"view.dtype">(aten<"contiguous">(*computed[v]), kByte);
      if (graph.numel() != eager.numel()) {
        if (!differs) differs = v;
        return;
      }
      auto verdict = aten<"all">(aten<"eq.Tensor">(graph, eager));
      const std::int32_t device = verdict.get_device_index();
      auto it = std::find_if(agree.begin(), agree.end(),
                             [&](const auto& entry) { return entry.first == device; });
      if (it == agree.end()) agree.emplace_back(device, verdict);
      else it->second = aten<"logical_and">(it->second, verdict);
      verdicts.emplace_back(v, std::move(verdict));
    };
    for (size_t i = 0; i < rec.calls.size(); ++i) {
      const auto& hosts = r.hosts[i];
      r.current = i;
      r.guarded = 0;
      WithDevice selected(rec.calls[i].selected);
      rerun(rec, rec.calls[i],
            [&](uint32_t v) -> const Tensor& {
              TORCHLEAN_CHECK(computed[v].has_value(), "replay: a value read before it is made");
              return *computed[v];
            },
            [&](uint32_t k) -> const Tensor& {
              TORCHLEAN_CHECK(rec.slots[k].bound.has_value(),
                              "replay: an outside buffer not given");
              return *rec.slots[k].bound;
            },
            [&](uint32_t u) -> lean_object* {
              for (const auto& [index, object] : hosts)
                if (index == u) return object.get();
              ::torchlean::fail("replay: an upload without its host array");
            },
            computed, false);
      for (const auto v : lifetimes.made[i]) compare(v);
      lifetimes.release(i, computed);
    }
    // One read per device of the conjunction, and only on a mismatch a read per verdict, to name
    // the first value that differs.
    bool equal = !differs;
    for (const auto& [device, all] : agree)
      if (equal && !item<bool>(all)) equal = false;
    if (!equal && !differs)
      for (const auto& [v, verdict] : verdicts)
        if (!item<bool>(verdict)) {
          differs = v;
          break;
        }
    if (differs) {
      const uint32_t v = *differs;
      const auto& value = rec.values[v];
      rec.reason = "first-replay check: value " + std::to_string(v) + " of call " +
                   std::to_string(value.call) + " differs from the calls run one by one";
      {
        std::lock_guard<std::mutex> lock(r.lock);
        for (auto* buffer : r.live) {
          const uint32_t tag = buffer->replay_value;
          const auto& tensor = tag & kSlot ? rec.slots[tag & kIndex].bound : computed[tag];
          if (tensor) buffer->tensor = reference(*tensor);
          else buffer->tensor.reset();
        }
      }
      note(rec, "failed its check");
      clear(rec);
      rec.state = Recording::State::Off;
      return false;
    }
  } catch (const std::exception& error) {
    rec.reason = error.what();
    note(rec, "could not be checked");
    // The handles are dropped and the replay stops (`abandon`), and the region's end throws.
    fail(r, std::string("replay: the first-replay check could not run: ") + error.what());
    throw std::runtime_error(r.failure);
  }
  rec.verified = true;
  ++rec.checked;
  return true;
}

// Copy an island's buffers into the replay's tensors for them, which later segments read, and
// give the handles out as those values.
void receive(Region& r, const Form& form, lean_object* object) {
  auto& rec = *r.recording;
  if (form.kind == Form::Value) {
    TORCHLEAN_CHECK(!lean_is_scalar(object) && is_buffer(object),
                    "replay: an island changed shape");
    const auto* buffer = torchlean_cuda_buffer_unbox(object);
    auto& value = rec.values[form.index];
    TORCHLEAN_CHECK(buffer->tensor && value.tensor && buffer->tensor->numel() == value.numel &&
                        buffer->tensor->scalar_type() == value.dtype &&
                        buffer->tensor->is_contiguous() && buffer->tensor->is_cuda() &&
                        buffer->tensor->get_device_index() == value.tensor->get_device_index(),
                    "replay: an island's buffer changed dtype, size or device");
    OnDevice device(value.device);
    check_driver(gpu::copy(address(*value.tensor), address(*buffer->tensor),
                                   bytes(*value.tensor), current(value.device)));
    adopt(r, object, form.index);
    return;
  }
  if (form.kind != Form::Ctor && form.kind != Form::Array) return;
  TORCHLEAN_CHECK(!lean_is_scalar(object) && children(object) == form.fields.size(),
                  "replay: an island changed shape");
  for (size_t i = 0; i < form.fields.size(); ++i)
    receive(r, form.fields[i], child(object, i));
}

// After a failed launch: the handles the region gave out are released, so that reading one fails
// rather than reading what the graph may not have computed, and the replay stops.
void abandon(Region& r) {
  auto& rec = *r.recording;
  {
    std::lock_guard<std::mutex> lock(r.lock);
    for (auto* buffer : r.live) poison(buffer);
  }
  synchronize(rec);
  rec.launched = false;
  clear(rec);
  rec.state = Recording::State::Off;
}

// Whether the outside tensor `t` can be slot `k` this time: the same metadata and device as when
// recorded, the tensor the slot is already bound to if it is, and otherwise a storage no other
// slot of the region is bound to. A new binding is noted in `binds`.
bool bind_slot(Region& r, uint32_t k, const std::optional<Tensor>& buffer, size_t size,
               size_t width, lean_object* format,
               std::vector<std::pair<uint32_t, Tensor>>& binds) {
  const auto& slot = r.recording->slots[k];
  std::string why;
  if (!plain(buffer, why)) return false;
  const auto& t = *buffer;
  if (t.numel() != slot.numel || t.scalar_type() != slot.dtype ||
      t.get_device_index() != slot.device || size != slot.size || width != slot.width ||
      !same_format(format, slot.format.get()))
    return false;
  const auto id = identity(t);
  if (slot.bound) return identity(*slot.bound).tensor == id.tensor;
  for (const auto& [j, other] : binds) {
    const auto bound = identity(other);
    if (j == k) return bound.tensor == id.tensor;
    else if (bound.storage == id.storage) return false;
  }
  if (r.bound.count(id.storage)) return false;
  binds.emplace_back(k, t);
  return true;
}

// Whether staging a host array of `kind` into `dtype` copies its words without floating-point
// arithmetic (`stage`: binary32 boxes into binary32, a `FloatArray` into binary64, naturals into
// 64-bit integers), so that the staged words do not depend on the host's floating-point controls.
bool exact_staging(HostKind kind, ScalarType dtype) {
  return (kind == HostKind::binary32 && dtype == kFloat) ||
         (kind == HostKind::floats && dtype == kDouble) ||
         (kind == HostKind::naturals && dtype == kLong);
}

// Whether `object` agrees with the recorded `form`; outside buffers it binds are noted in `binds`
// and host arrays in `hosts`, so that a disagreement leaves the region as it was.
bool match(Region& r, const Form& form, lean_object* object,
           std::vector<std::pair<uint32_t, Owned>>& hosts,
           std::vector<std::pair<uint32_t, Tensor>>& binds) {
  auto& rec = *r.recording;
  switch (form.kind) {
    case Form::Value: {
      if (lean_is_scalar(object) || !is_buffer(object)) return false;
      const auto* buffer = torchlean_cuda_buffer_unbox(object);
      return buffer->replay_epoch == r.epoch && buffer->replay_value == form.index;
    }
    case Form::Slot: {
      if (lean_is_scalar(object) || !is_buffer(object)) return false;
      const auto* buffer = torchlean_cuda_buffer_unbox(object);
      if (buffer->replay_epoch == r.epoch) return buffer->replay_value == (kSlot | form.index);
      return bind_slot(r, form.index, buffer->tensor, buffer->size, buffer->width,
                       buffer->format, binds);
    }
    case Form::Host: {
      const auto& upload = rec.uploads[form.index];
      if (lean_is_scalar(object)) return false;
      if (upload.kind == HostKind::floats
              ? !lean_is_sarray(object) || lean_sarray_elem_size(object) != 8 ||
                    lean_sarray_size(object) != upload.count
              : !lean_is_array(object) || lean_array_size(object) != upload.count)
        return false;
      hosts.emplace_back(form.index, Owned(object));
      return true;
    }
    case Form::Object:
      return same(form.object.get(), object);
    case Form::Ctor:
    case Form::Array: {
      if (lean_is_scalar(object) || lean_ptr_tag(object) != form.tag ||
          children(object) != form.fields.size())
        return false;
      if (form.kind == Form::Ctor) {
        const auto [bytes, n] = scalar_bytes(object);
        if (n != form.scalars.size() || std::memcmp(bytes, form.scalars.data(), n) != 0)
          return false;
      }
      for (size_t i = 0; i < form.fields.size(); ++i)
        if (!match(r, form.fields[i], child(object, i), hosts, binds)) return false;
      return true;
    }
    case Form::Argument:
      return false;
  }
  return false;
}

// A new handle on a reference to `tensor`, given out by the region as value `value`.
lean_obj_res placeholder(Region& r, const std::optional<Tensor>& tensor, lean_object* format,
                         size_t width, uint32_t value) {
  TORCHLEAN_CHECK(tensor.has_value(), "replay: a value the graphs do not have");
  auto out = box_as(reference(*tensor), format, width);
  adopt(r, out, value);
  return out;
}

lean_obj_res build(Region& r, const Form& form, lean_object* const* objects) {
  auto& rec = *r.recording;
  switch (form.kind) {
    case Form::Argument:
      lean_inc(objects[form.index]);
      return objects[form.index];
    case Form::Value: {
      const auto& value = rec.values[form.index];
      return placeholder(r, value.tensor, value.format.get(), value.width, form.index);
    }
    case Form::Slot: {
      const auto& slot = rec.slots[form.index];
      return placeholder(r, slot.tensor, slot.format.get(), slot.width, kSlot | form.index);
    }
    case Form::Ctor: {
      auto* out = lean_alloc_ctor(form.tag, static_cast<unsigned>(form.fields.size()),
                                  static_cast<unsigned>(form.scalars.size()));
      for (size_t i = 0; i < form.fields.size(); ++i)
        lean_ctor_set(out, static_cast<unsigned>(i), build(r, form.fields[i], objects));
      if (!form.scalars.empty())
        std::memcpy(lean_ctor_scalar_cptr(out), form.scalars.data(), form.scalars.size());
      return out;
    }
    case Form::Array: {
      auto* out = lean_alloc_array(form.fields.size(), form.fields.size());
      for (size_t i = 0; i < form.fields.size(); ++i)
        lean_array_set_core(out, i, build(r, form.fields[i], objects));
      return out;
    }
    case Form::Host:
    case Form::Object:
      lean_inc(form.object.get());
      return form.object.get();
  }
  return lean_box(0);
}

}  // namespace

std::optional<lean_obj_res> replay(Region& r, void* function, bool io, const uint64_t* words,
                                   size_t wordCount, lean_object* const* objects,
                                   size_t objectCount) {
  auto& rec = *r.recording;
  if (r.cursor >= rec.calls.size()) {
    diverge(r, "more calls than recorded");
    return std::nullopt;
  }
  const auto& call = rec.calls[r.cursor];
  if (call.function != function || call.io != io || call.words.size() != wordCount ||
      !std::equal(call.words.begin(), call.words.end(), words) ||
      call.objects.size() != objectCount) {
    diverge(r, "a different call");
    return std::nullopt;
  }
  // Every call needs the device selection it was recorded with. A call that reads no buffer makes
  // its buffers on the selected device, while one on buffers keeps theirs, so this check is
  // stricter than it needs to be.
  if (call.selected != torchlean::device_index()) {
    diverge(r, "a call with another device selected");
    return std::nullopt;
  }
  std::vector<std::pair<uint32_t, Owned>> hosts;
  std::vector<std::pair<uint32_t, Tensor>> binds;
  for (size_t k = 0; k < objectCount; ++k)
    if (!match(r, call.objects[k], objects[k], hosts, binds)) {
      diverge(r, "a call with other arguments");
      return std::nullopt;
    }
  for (auto& [k, tensor] : binds) {
    r.bound.insert(identity(tensor).storage);
    rec.slots[k].bound = std::move(tensor);
  }
  // Staging tensors are filled in place as uploads fill theirs, without a graph of gradients.
  const no_grad grad_mode;
  // Staging rounds as an export's host arithmetic does, whatever the caller's environment.
  const HostFloatMode environment;
  for (const auto& [u, object] : hosts) {
    if (rec.launched && !r.waited) {
      wait_done(rec);
      r.waited = true;
    }
    auto& upload = rec.uploads[u];
    TORCHLEAN_CHECK(upload.staging.has_value(), "replay: an upload without its staging");
    // The array whose values the staging holds already (`Upload::staged`): nothing to fill. Only
    // a staging that copies words is kept so, since a conversion's words could depend on the host's
    // floating-point controls, which may change between replays.
    const bool exact = exact_staging(upload.kind, upload.dtype);
    if (exact && upload.staged.get() == object.get()) continue;
    upload.staged = Owned();
    stage(object.get(), upload.dtype, *upload.staging, upload.kind);
    if (!exact) continue;
    // A replay shared between threads, or persistent, keeps only objects marked for sharing, as
    // its log does.
    if (!lean_is_st(r.owner.get())) lean_mark_mt(object.get());
    upload.staged = object;
  }
  if (call.island) {
    // A setting changed since the region began would make the segment's graph run other kernels
    // than its calls, before the island shows its results.
    if (torchlean::settings_generation() != r.generation) {
      diverge(r, "a setting changed during the region");
      return std::nullopt;
    }
    // The segment before the island runs, then the island itself, on what that computed; the
    // next segment starts after it.
    if (outlives(r)) {
      diverge(r, "a handle lives past the release the recording saw");
      return std::nullopt;
    }
    try {
      launch(r, false);
    } catch (const std::exception& error) {
      fail(r, std::string("replay: a launch failed: ") + error.what());
      return std::nullopt;
    }
    lean_obj_res out;
    {
      Depth inside;
      out = call.thunk(objects);
    }
    r.hosts[r.cursor] = std::move(hosts);
    ++r.cursor;
    if (call.io && lean_io_result_is_error(out)) {
      // The step fails as it would have; everything before the island has been computed, and the
      // region goes on eagerly with handles that own their memory.
      r.from = r.cursor;
      diverge(r, "an island failed");
      return out;
    }
    receive(r, call.result, out);
    r.from = r.cursor;
    ++r.segment;
    return out;
  }
  lean_obj_res out = build(r, call.result, objects);
  r.hosts[r.cursor] = std::move(hosts);
  ++r.cursor;
  // The segment's calls are all replayed: its graph runs while the host replays the next.
  if (r.cursor < rec.calls.size() && rec.calls[r.cursor].starts) {
    if (torchlean::settings_generation() != r.generation) {
      diverge(r, "a setting changed during the region");
    } else if (outlives(r)) {
      diverge(r, "a handle lives past the release the recording saw");
    } else {
      try {
        launch(r, false);
        r.from = r.cursor;
        ++r.segment;
      } catch (const std::exception& error) {
        fail(r, std::string("replay: a launch failed: ") + error.what());
      }
    }
  }
  return out;
}

namespace {

void close(Region& r) {
  std::lock_guard<std::mutex> lock(registry);
  std::lock_guard<std::mutex> inner(r.lock);
  for (auto* buffer : r.live) buffer->replay_epoch = 0;
  r.live.clear();
  regions.erase(r.epoch);
}

void finalize_recording(void* pointer) { delete static_cast<Recording*>(pointer); }

void visit_form(const Form& form, b_lean_obj_arg visitor);

void visit(lean_object* object, b_lean_obj_arg visitor) {
  if (!object || lean_is_scalar(object)) return;
  lean_inc(visitor);
  lean_inc(object);
  lean_dec(lean_apply_1(visitor, object));
}

void visit_form(const Form& form, b_lean_obj_arg visitor) {
  visit(form.object.get(), visitor);
  for (const auto& field : form.fields) visit_form(field, visitor);
}

// The Lean objects the log keeps, for Lean's traversals of the replay.
void foreach_recording(void* pointer, b_lean_obj_arg visitor) {
  const auto& rec = *static_cast<const Recording*>(pointer);
  for (const auto& call : rec.calls) {
    for (const auto& form : call.objects) visit_form(form, visitor);
    visit_form(call.result, visitor);
  }
  for (const auto& value : rec.values) visit(value.format.get(), visitor);
  for (const auto& slot : rec.slots) visit(slot.format.get(), visitor);
  for (const auto& upload : rec.uploads) visit(upload.staged.get(), visitor);
}

lean_external_class* recording_class() {
  static lean_external_class* result =
      lean_register_external_class(finalize_recording, foreach_recording);
  return result;
}

Recording& recording(b_lean_obj_arg object) {
  TORCHLEAN_CHECK(lean_is_external(object) &&
                      lean_get_external_class(object) == recording_class(),
                  "replay: expected a replay");
  return *static_cast<Recording*>(lean_get_external_data(object));
}

// The region's own controls, outside `invoke`: an exception becomes an `IO` error.
template <typename F>
lean_obj_res control(F&& body) {
  try {
    torchlean::initialize();
    const no_grad grad_mode;
    return lean_io_result_mk_ok(std::forward<F>(body)());
  } catch (const std::exception& error) {
    return lean_io_result_mk_error(lean_mk_io_user_error(lean_mk_string(error.what())));
  }
}

// With `TORCHLEAN_REPLAY_LOG` set, each region's outcome on standard error.
void note(const Recording& rec, const char* outcome) {
  static const bool enabled = std::getenv("TORCHLEAN_REPLAY_LOG") != nullptr;
  if (!enabled) return;
  std::fprintf(stderr, "replay %p: %s (%zu calls, %zu values, %zu outside, %zu uploads)%s%s\n",
               static_cast<const void*>(&rec), outcome, rec.calls.size(), rec.values.size(),
               rec.slots.size(), rec.uploads.size(), rec.reason.empty() ? "" : ": ",
               rec.reason.c_str());
}

// Whether the region's guards came out as recorded: the replayed checks, read once, and those of
// a recomputation. A miss means the Lean code went a way the calls would not have, so the caller
// runs the region again as usual.
bool held(Region& r) {
  auto& rec = *r.recording;
  bool missed = r.missed;
  if (r.checking)
    for (const auto& [d, lane] : rec.lanes)
      if (!missed && lane.missed) missed = item<bool>(*lane.missed);
  if (missed) {
    ++rec.misses;
    torchlean::replay::missedRegions.fetch_add(1, std::memory_order_relaxed);
    rec.reason = "a guard came out otherwise than recorded";
    note(rec, "missed");
  }
  return !missed;
}

// Ends the region open on this thread, whichever way the control returns.
struct Closing {
  Recording& rec;
  ~Closing() {
    Region* r = region;
    close(*r);
    region = nullptr;
    rec.open = false;
    // Last: the region may hold the only reference to the replay.
    delete r;
  }
};

}  // namespace

}  // namespace torchlean::replay

using torchlean::replay::Recording;

extern "C" LEAN_EXPORT lean_obj_res torchlean_replay_new() {
  using namespace torchlean::replay;
  return lean_io_result_mk_ok(lean_alloc_external(recording_class(), new Recording()));
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_replay_begin(b_lean_obj_arg object) {
  using namespace torchlean::replay;
  return control([&]() -> lean_obj_res {
    auto& rec = recording(object);
    TORCHLEAN_CHECK(!region, "replay: a region is already open on this thread");
    bool idle = false;
    TORCHLEAN_CHECK(rec.open.compare_exchange_strong(idle, true), "replay: the replay is in use");
    // The replay is free again unless a region opens, whichever way this returns.
    struct Claim {
      std::atomic<bool>& open;
      bool kept = false;
      ~Claim() {
        if (!kept) open = false;
      }
    } claim{rec.open};
    const auto eager = [&](const char* why) {
      if (why) note(rec, why);
      return lean_box(0);
    };
    if (!replaying || rec.state == Recording::State::Off) return eager(nullptr);
    // The count first, odd while a setter runs: any change after it shows at the end.
    const auto generation = torchlean::settings_generation();
    if (generation % 2) return eager("a setting is changing");
    const auto device = torchlean::device_index();
    const auto now = torchlean::settings();
    Mode mode = Mode::Record;
    if (rec.state == Recording::State::Ready) {
      // Another device or setting, or a tensor of the replay still held from an earlier step:
      // this step runs eagerly and the replay stays.
      if (device != rec.home) return eager("another device");
      if (now != rec.settings) return eager("another setting");
      if (counts(rec) != rec.baseline) return eager("a tensor of the last replay is still held");
      mode = Mode::Replay;
    } else {
      // A recording starts from an empty log.
      clear(rec);
      rec.home = device;
      rec.settings = now;
      ++rec.records;
    }
    auto r = std::make_unique<Region>();
    r->recording = &rec;
    r->owner = Owned(object);
    r->generation = generation;
    r->mode = mode;
    r->epoch = ++epochs;
    if (mode == Mode::Replay) r->hosts.resize(rec.calls.size());
    {
      std::lock_guard<std::mutex> lock(registry);
      regions.emplace(r->epoch, r.get());
    }
    region = r.release();
    claim.kept = true;
    return lean_box(0);
  });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_replay_finish(b_lean_obj_arg object) {
  using namespace torchlean::replay;
  return control([&]() -> lean_obj_res {
    auto& rec = recording(object);
    if (!rec.open || !region || region->recording != &rec) return lean_box(true);
    Closing closing{rec};
    Region& r = *region;
    switch (r.mode) {
      case Mode::Record: {
        if (torchlean::settings_generation() != r.generation)
          refuse(r, "a setting changed during the region");
        bool captured = false;
        try {
          captured = r.refusal.empty() && !rec.calls.empty() && capture(r);
        } catch (const std::exception&) {
          // The device failed: nothing of the log survives, and the replay stops.
          clear(rec);
          rec.state = Recording::State::Off;
          throw;
        }
        // A setting that changed while capturing would make the graph run other kernels.
        if (captured && torchlean::settings_generation() != r.generation) {
          rec.reason = "a setting changed during the capture";
          clear(rec);
          captured = false;
        }
        if (captured) {
          rec.state = Recording::State::Ready;
          rec.verified = false;
          ++rec.captures;
          rec.strikes = 0;
          rec.reason.clear();
          note(rec, "captured");
        } else {
          if (!r.refusal.empty()) rec.reason = r.refusal;
          else if (rec.calls.empty()) rec.reason = "a region without calls";
          if (r.unknown.size() > 1) {
            std::string all;
            for (const auto& name : r.unknown) all += (all.empty() ? "" : ", ") + name;
            rec.reason += " (all: " + all + ")";
          }
          note(rec, "not captured");
          if (rec.state == Recording::State::Off) clear(rec);
          else strike(rec);
        }
        break;
      }
      case Mode::Replay:
        if (r.cursor != rec.calls.size()) diverge(r, "fewer calls than recorded");
        else if (torchlean::settings_generation() != r.generation)
          diverge(r, "a setting changed during the region");
        else if (outlives(r))
          diverge(r, "a handle lives past the release the recording saw");
        if (r.mode == Mode::Replay) {
          const bool check = checking.load() && !rec.verified;
          try {
            launch(r, true, check);
          } catch (const std::exception&) {
            abandon(r);
            throw;
          }
          // The bindings the check needs go however the region ends.
          struct Unbind {
            Recording& rec;
            bool on;
            ~Unbind() {
              if (on)
                for (auto& slot : rec.slots) slot.bound.reset();
            }
          } unbind{rec, check};
          ++rec.replays;
          rec.strikes = 0;
          if (!held(r)) return lean_box(false);
          if (check && !verify(r)) return lean_box(false);
          note(rec, "launched");
          break;
        }
        [[fallthrough]];
      case Mode::Eager: {
        if (!r.failure.empty()) throw std::runtime_error(r.failure);
        const bool kept = held(r);
        ++rec.divergences;
        note(rec, "went on eagerly");
        strike(rec);
        if (!kept) return lean_box(false);
        break;
      }
    }
    return lean_box(true);
  });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_replay_cancel(b_lean_obj_arg object) {
  using namespace torchlean::replay;
  return control([&]() -> lean_obj_res {
    auto& rec = recording(object);
    if (!rec.open || !region || region->recording != &rec) return lean_box(true);
    Closing closing{rec};
    if (region->mode == Mode::Replay) diverge(*region, "the step failed");
    if (!region->failure.empty()) throw std::runtime_error(region->failure);
    // A failure on a path a guard chose otherwise than the calls would have does not stand.
    const bool kept = region->mode == Mode::Record || held(*region);
    clear(rec);
    if (rec.state != Recording::State::Off) rec.state = Recording::State::Empty;
    return lean_box(kept);
  });
}

// The graph launches of every replay in the process so far.
extern "C" LEAN_EXPORT lean_obj_res torchlean_replay_launches() {
  return lean_io_result_mk_ok(
      lean_box_uint64(torchlean::replay::launches.load(std::memory_order_relaxed)));
}

// Check the first replay of every capture from now on, or stop checking.
extern "C" LEAN_EXPORT lean_obj_res torchlean_replay_set_check(uint8_t on) {
  torchlean::replay::checking.store(on != 0);
  return lean_io_result_mk_ok(lean_box(0));
}

// The replayed regions of every replay in the process so far whose guards missed.
extern "C" LEAN_EXPORT lean_obj_res torchlean_replay_misses() {
  return lean_io_result_mk_ok(
      lean_box_uint64(torchlean::replay::missedRegions.load(std::memory_order_relaxed)));
}

// The replay's counts, `#[state, records, captures, replays, divergences, calls, values, slots,
// uploads, misses, checked, deviceBytes, hostBytes]` with state 0 empty, 1 ready and 2 off, and
// why it last did not replay.
extern "C" LEAN_EXPORT lean_obj_res torchlean_replay_stats(b_lean_obj_arg object) {
  using namespace torchlean::replay;
  return control([&]() -> lean_obj_res {
    auto& rec = recording(object);
    bool idle = false;
    TORCHLEAN_CHECK(rec.open.compare_exchange_strong(idle, true),
                    "replay: a region of the replay is open");
    struct Release {
      std::atomic<bool>& open;
      ~Release() { open = false; }
    } release{rec.open};
    const uint64_t counts[] = {static_cast<uint64_t>(rec.state), rec.records, rec.captures,
                               rec.replays, rec.divergences, rec.calls.size(), rec.values.size(),
                               rec.slots.size(), rec.uploads.size(), rec.misses, rec.checked,
                               rec.deviceBytes, rec.hostBytes};
    lean_object* array = lean_alloc_array(0, std::size(counts));
    for (const auto n : counts) array = lean_array_push(array, lean_uint64_to_nat(n));
    return torchlean::cons(array, lean_mk_string(rec.reason.c_str()));
  });
}
