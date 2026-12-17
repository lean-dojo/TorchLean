// CUDA graph replay (replay.h): recording a region's log, and the interface that the exports
// call. Capture is in `replay_capture.cpp` and replay in `replay_launch.cpp`.
#include "replay_log.h"

namespace torchlean::replay {

constinit thread_local Region* region = nullptr;
constinit thread_local int depth = 0;

std::mutex registry;
std::unordered_map<uint64_t, Region*> regions;

bool throwing() { return region && (region->capturing || region->recomputing); }

namespace {

// While recording, adjust by `delta` the number of live handles on the value tagged `tag`. When
// the last handle goes, note the length of the log at that point. Called on the region's thread
// with the region's lock held.
void count(Region& r, uint32_t tag, int delta) {
  if (r.mode != Mode::Record || (tag & kSlot)) return;
  const uint32_t v = tag;
  if (v >= r.handles.size()) {
    r.handles.resize(v + 1, 0);
    r.released.resize(v + 1, 0);
  }
  if (delta > 0) {
    ++r.handles[v];
  } else if (r.handles[v] > 0 && --r.handles[v] == 0) {
    r.released[v] = static_cast<uint32_t>(r.recording->calls.size());
  }
}

}  // namespace

void adopt(Region& r, lean_object* object, uint32_t value) {
  auto* buffer = torchlean_cuda_buffer_unbox(object);
  std::lock_guard<std::mutex> lock(r.lock);
  buffer->replay_epoch = r.epoch;
  buffer->replay_value = value;
  r.live.insert(buffer);
  count(r, value, 1);
}

void refuse(Region& r, std::string why) {
  if (r.refusal.empty()) r.refusal = std::move(why);
}

lean_object* child(lean_object* object, size_t i) {
  return lean_ptr_tag(object) == LeanArray ? lean_array_get_core(object, i)
                                           : lean_ctor_get(object, static_cast<unsigned>(i));
}

size_t children(lean_object* object) {
  return lean_ptr_tag(object) == LeanArray ? lean_array_size(object) : lean_ctor_num_objs(object);
}

// The scalar fields of a constructor, padding included (Lean zeroes it).
std::pair<const uint8_t*, size_t> scalar_bytes(lean_object* object) {
  const size_t offset = sizeof(lean_ctor_object) + sizeof(void*) * lean_ctor_num_objs(object);
  return {reinterpret_cast<const uint8_t*>(object) + offset,
          lean_object_byte_size(object) - offset};
}

namespace {

bool holds_buffer(lean_object* object) {
  if (lean_is_scalar(object)) return false;
  const unsigned tag = lean_ptr_tag(object);
  if (tag == LeanExternal) return is_buffer(object);
  if (tag <= LeanMaxCtorTag || tag == LeanArray) {
    for (size_t i = 0; i < children(object); ++i)
      if (holds_buffer(child(object, i))) return true;
    return false;
  }
  if (tag == LeanClosure) {
    for (unsigned i = 0; i < lean_closure_num_fixed(object); ++i)
      if (holds_buffer(lean_closure_arg_cptr(object)[i])) return true;
  }
  return false;
}

}  // namespace

// Whether two objects that hold no buffers have the same structure; closures compare by code and
// captured values, other objects with identity by identity.
bool same(lean_object* a, lean_object* b) {
  if (a == b) return true;
  if (lean_is_scalar(a) || lean_is_scalar(b)) return false;
  const unsigned tag = lean_ptr_tag(a);
  if (tag != lean_ptr_tag(b)) return false;
  if (tag <= LeanMaxCtorTag) {
    if (lean_ctor_num_objs(a) != lean_ctor_num_objs(b) ||
        lean_object_byte_size(a) != lean_object_byte_size(b))
      return false;
    for (unsigned i = 0; i < lean_ctor_num_objs(a); ++i)
      if (!same(lean_ctor_get(a, i), lean_ctor_get(b, i))) return false;
    const auto [x, n] = scalar_bytes(a);
    return std::memcmp(x, scalar_bytes(b).first, n) == 0;
  }
  switch (tag) {
    case LeanArray:
      if (lean_array_size(a) != lean_array_size(b)) return false;
      for (size_t i = 0; i < lean_array_size(a); ++i)
        if (!same(lean_array_get_core(a, i), lean_array_get_core(b, i))) return false;
      return true;
    case LeanScalarArray:
      return lean_sarray_elem_size(a) == lean_sarray_elem_size(b) &&
             lean_sarray_size(a) == lean_sarray_size(b) &&
             std::memcmp(lean_sarray_cptr(a), lean_sarray_cptr(b),
                         lean_sarray_elem_size(a) * lean_sarray_size(a)) == 0;
    case LeanString:
      return lean_string_size(a) == lean_string_size(b) &&
             std::memcmp(lean_string_cstr(a), lean_string_cstr(b), lean_string_size(a)) == 0;
    case LeanMPZ:
      return lean_nat_big_eq(a, b);
    case LeanClosure:
      if (lean_closure_fun(a) != lean_closure_fun(b) ||
          lean_closure_arity(a) != lean_closure_arity(b) ||
          lean_closure_num_fixed(a) != lean_closure_num_fixed(b))
        return false;
      for (unsigned i = 0; i < lean_closure_num_fixed(a); ++i)
        if (!same(lean_closure_arg_cptr(a)[i], lean_closure_arg_cptr(b)[i])) return false;
      return true;
    default:
      return false;
  }
}

// Whether the graph can read the outside tensor `t` of a buffer through a copy. If not, `why`
// gives the reason.
bool plain(const std::optional<Tensor>& t, std::string& why) {
  if (!t) {
    why = "a released buffer";
    return false;
  }
  if (!t->is_cuda()) {
    why = "a buffer that is not on a CUDA device";
    return false;
  }
  if (t->dim() != 1 || !t->is_contiguous() || t->storage_offset() != 0 ||
      bytes(*t) != storage_bytes(*t) || identity(*t).lazy) {
    why = "an outside buffer that is not a whole storage";
    return false;
  }
  return true;
}

namespace {

// The form of a handle the region gave out.
Form tagged(uint32_t value) {
  return value & kSlot ? Form::of(Form::Slot, value & kIndex) : Form::of(Form::Value, value);
}

// The slot of the outside buffer `buffer` of `size` elements, created on first use. The region
// becomes unreplayable if the buffer is not plain or shares a storage with another outside buffer.
Form slot_of(Region& r, const std::optional<Tensor>& buffer, size_t size, size_t width,
             lean_object* format) {
  auto& rec = *r.recording;
  std::string why;
  if (!plain(buffer, why)) {
    refuse(r, why);
    return {};
  }
  const auto& t = *buffer;
  const auto id = identity(t);
  if (auto it = r.externals.find(id.tensor); it != r.externals.end())
    return Form::of(Form::Slot, it->second);
  if (r.storages.count(id.storage)) {
    refuse(r, "two outside buffers that share a storage");
    return {};
  }
  Slot slot;
  slot.numel = t.numel();
  slot.dtype = t.scalar_type();
  slot.device = t.get_device_index();
  slot.size = size;
  slot.width = width;
  slot.format = Owned(format);
  const auto k = static_cast<uint32_t>(rec.slots.size());
  rec.slots.push_back(std::move(slot));
  r.externals.emplace(id.tensor, k);
  r.held.push_back(t);
  r.storages.insert(id.storage);
  return Form::of(Form::Slot, k);
}

Form buffer_argument(Region& r, lean_object* object) {
  auto* buffer = torchlean_cuda_buffer_unbox(object);
  if (buffer->replay_epoch == r.epoch) return tagged(buffer->replay_value);
  return slot_of(r, buffer->tensor, buffer->size, buffer->width, buffer->format);
}

Form argument(Region& r, lean_object* object) {
  if (!lean_is_scalar(object)) {
    const unsigned tag = lean_ptr_tag(object);
    if (tag == LeanExternal && is_buffer(object)) return buffer_argument(r, object);
    if ((tag <= LeanMaxCtorTag || tag == LeanArray) && holds_buffer(object)) {
      Form form;
      form.kind = tag == LeanArray ? Form::Array : Form::Ctor;
      form.tag = tag;
      for (size_t i = 0; i < children(object); ++i)
        form.fields.push_back(argument(r, child(object, i)));
      if (tag != LeanArray) {
        const auto [bytes, n] = scalar_bytes(object);
        form.scalars.assign(bytes, bytes + n);
      }
      return form;
    }
    if (holds_buffer(object)) refuse(r, "a closure that holds a buffer");
  }
  return Form::of(object);
}

Form result(Region& r, lean_object* object, lean_object* const* objects, size_t count) {
  auto& rec = *r.recording;
  if (lean_is_scalar(object)) return Form::of(object);
  for (size_t k = 0; k < count; ++k)
    if (objects[k] == object) return Form::of(Form::Argument, static_cast<uint32_t>(k));
  const unsigned tag = lean_ptr_tag(object);
  if (tag == LeanExternal && is_buffer(object)) {
    auto* buffer = torchlean_cuda_buffer_unbox(object);
    if (buffer->replay_epoch == r.epoch) {
      refuse(r, "a result that is a handle of the region");
      return {};
    }
    if (!buffer->tensor) {
      refuse(r, "a released result");
      return {};
    }
    if (auto it = r.externals.find(identity(*buffer->tensor).tensor); it != r.externals.end()) {
      adopt(r, object, kSlot | it->second);
      return Form::of(Form::Slot, it->second);
    }
    if (!buffer->tensor->is_cuda()) {
      refuse(r, "a result that is not on a CUDA device");
      return {};
    }
    Value value;
    value.numel = buffer->tensor->numel();
    value.dtype = buffer->tensor->scalar_type();
    value.device = buffer->tensor->get_device_index();
    value.size = buffer->size;
    value.width = buffer->width;
    value.format = Owned(buffer->format);
    const auto v = static_cast<uint32_t>(rec.values.size());
    rec.values.push_back(std::move(value));
    adopt(r, object, v);
    return Form::of(Form::Value, v);
  }
  if ((tag <= LeanMaxCtorTag || tag == LeanArray) && holds_buffer(object)) {
    Form form;
    form.kind = tag == LeanArray ? Form::Array : Form::Ctor;
    form.tag = tag;
    for (size_t i = 0; i < children(object); ++i)
      form.fields.push_back(result(r, child(object, i), objects, count));
    if (tag != LeanArray) {
      const auto [bytes, n] = scalar_bytes(object);
      form.scalars.assign(bytes, bytes + n);
    }
    return form;
  }
  if (holds_buffer(object)) refuse(r, "a closure that holds a buffer");
  return Form::of(object);
}

// The tensor a buffer holds now, null for a released one.
const void* holding(const torchlean_cuda_buffer& buffer) {
  return buffer.tensor ? identity(*buffer.tensor).tensor : nullptr;
}

// The buffers an object holds, with the tensor each holds now.
using Holdings = std::vector<std::pair<torchlean_cuda_buffer*, const void*>>;

void buffers(lean_object* object, Holdings& out) {
  if (lean_is_scalar(object)) return;
  const unsigned tag = lean_ptr_tag(object);
  if (tag == LeanExternal && is_buffer(object)) {
    auto* buffer = torchlean_cuda_buffer_unbox(object);
    out.emplace_back(buffer, holding(*buffer));
  } else if (tag <= LeanMaxCtorTag || tag == LeanArray) {
    for (size_t i = 0; i < children(object); ++i) buffers(child(object, i), out);
  }
}

void share_form(const Form& form) {
  if (auto* object = form.object.get(); object && !lean_is_scalar(object)) lean_mark_mt(object);
  for (const auto& field : form.fields) share_form(field);
}

// Mark the objects a new call added to the log for sharing between threads.
void share(const Call& call, const Recording& rec) {
  for (const auto& form : call.objects) share_form(form);
  share_form(call.result);
  for (const auto& value : rec.values)
    if (auto* format = value.format.get()) lean_mark_mt(format);
  for (const auto& slot : rec.slots)
    if (auto* format = slot.format.get()) lean_mark_mt(format);
}

// Whether a result's buffers are all new values.
bool fresh(const Form& form) {
  if (form.kind == Form::Argument || form.kind == Form::Slot) return false;
  for (const auto& field : form.fields)
    if (!fresh(field)) return false;
  return true;
}

// Mark the values of `form` as escaping, so that they keep memory of their own.
void escape(Recording& rec, const Form& form) {
  const auto mark = [&](uint32_t v) {
    if (v < rec.values.size()) rec.values[v].escapes = true;
  };
  if (form.kind == Form::Value) mark(form.index);
  for (const auto& field : form.fields) escape(rec, field);
}

// Merge the device of the buffers of `form` into `device`, which is negative until a buffer has
// been seen. Returns false if the buffers are on two devices.
bool place(const Recording& rec, const Form& form, std::int32_t& device) {
  std::int32_t d = -1;
  if (form.kind == Form::Value && form.index < rec.values.size()) d = rec.values[form.index].device;
  if (form.kind == Form::Slot && form.index < rec.slots.size()) d = rec.slots[form.index].device;
  if (d >= 0) {
    if (device >= 0 && device != d) return false;
    device = d;
  }
  for (const auto& field : form.fields)
    if (!place(rec, field, device)) return false;
  return true;
}

// Record that call `index` reads the values of `form`.
void reads(Recording& rec, const Form& form, size_t index) {
  const auto read = [&](uint32_t v) {
    if (v < rec.values.size())
      rec.values[v].last = std::max(rec.values[v].last, static_cast<uint32_t>(index));
  };
  if (form.kind == Form::Value) read(form.index);
  for (const auto& field : form.fields) reads(rec, field, index);
}

// Append a call to the log and run its body. The body must run exactly once: after a failure
// before the body runs, this returns nothing so that the export runs the body itself, and a failure
// after it only stops the recording.
std::optional<lean_obj_res> record(Region& r, void* function, bool io, bool island,
                                   const uint64_t* words, size_t wordCount,
                                   lean_object* const* objects, size_t objectCount,
                                   const Maker& maker) {
  // Once the region cannot be replayed, a replayable call's body runs directly, without logging.
  const auto known = [&] {
    Depth inside;
    return maker.make(maker.function, maker.arguments)(objects);
  };
  if (!r.refusal.empty()) return known();
  auto& rec = *r.recording;
  std::vector<Holdings> before(objectCount);
  size_t index = 0;
  try {
    Call call;
    call.function = function;
    call.io = io;
    call.island = island;
    call.selected = call.device = torchlean::device_index();
    call.words.assign(words, words + wordCount);
    for (size_t k = 0; k < objectCount; ++k) call.objects.push_back(argument(r, objects[k]));
    if (!r.refusal.empty()) return known();
    for (size_t k = 0; k < objectCount; ++k) buffers(objects[k], before[k]);
    call.thunk = maker.make(maker.function, maker.arguments);
    index = rec.calls.size();
    rec.calls.push_back(std::move(call));
    for (const auto& form : rec.calls[index].objects) reads(rec, form, index);
  } catch (const std::exception& error) {
    refuse(r, error.what());
    return std::nullopt;
  }
  r.current = index;
  r.guarded = 0;
  lean_obj_res out;
  {
    Depth inside;
    out = rec.calls[index].thunk(objects);
  }
  r.current.reset();
  if (!rec.calls[index].guards.empty()) rec.guarded = true;
  if (!r.refusal.empty()) return out;
  try {
    auto& made = rec.calls[index];
    if (io && lean_io_result_is_error(out)) {
      refuse(r, "a call that failed");
      return out;
    }
    // A replayable export must not change the tensor held by any handle it is given.
    for (size_t k = 0; k < objectCount; ++k)
      for (const auto& [buffer, held] : before[k]) {
        const auto now = holding(*buffer);
        if (now && now == held) continue;
        refuse(r, "a call that changes a handle it is given");
        return out;
      }
    const size_t known = rec.values.size();
    made.result = result(r, out, objects, objectCount);
    for (size_t v = known; v < rec.values.size(); ++v) {
      rec.values[v].call = index;
      rec.values[v].last = index;
      rec.values[v].escapes = island;
    }
    // The call ran on the device of its buffers, if it has any. Only an island, which runs
    // eagerly in every replayed region, may read or produce buffers on two devices, as a copy
    // between devices does.
    std::int32_t device = -1;
    bool one = place(rec, made.result, device);
    for (const auto& form : made.objects) one = one && place(rec, form, device);
    if (!one && !island) refuse(r, "a call with buffers on two devices");
    if (one && device >= 0) made.device = device;
    // The buffers an island reads on the host also keep memory of their own, so that the
    // first-replay check compares the values the host saw.
    if (island)
      for (const auto& form : made.objects) escape(rec, form);
    // An island's results must be new buffers, because the next segment reads copies of them.
    if (island && !fresh(made.result)) refuse(r, "an island whose result holds an older buffer");
    // If the replay is already shared between threads, or persistent (a value of an
    // `initialize`, which any thread may use), the objects the log now keeps are marked for
    // sharing too.
    if (!lean_is_st(r.owner.get())) share(made, rec);
  } catch (const std::exception& error) {
    refuse(r, error.what());
  }
  return out;
}

}  // namespace

// Collect into `computed` the tensors of the values that the result `object` holds. With `check`,
// each must have the dtype, size and device that the log records.
void harvest(const Recording& rec, const Form& form, lean_object* object,
             std::vector<std::optional<Tensor>>& computed, bool check) {
  switch (form.kind) {
    case Form::Value: {
      TORCHLEAN_CHECK(!lean_is_scalar(object) && is_buffer(object),
                      "replay: a result changed shape");
      const auto* buffer = torchlean_cuda_buffer_unbox(object);
      TORCHLEAN_CHECK(buffer->tensor.has_value(), "replay: a result changed shape");
      if (computed[form.index]) return;
      const auto& value = rec.values[form.index];
      if (check)
        TORCHLEAN_CHECK(buffer->tensor->numel() == value.numel &&
                            buffer->tensor->scalar_type() == value.dtype &&
                            buffer->tensor->get_device_index() == value.device &&
                            buffer->size == value.size && buffer->width == value.width,
                        "replay: a result changed dtype, size or device");
      // Take a reference of the value's own, since the handle is freed with the call's result.
      computed[form.index] = reference(*buffer->tensor);
      return;
    }
    case Form::Ctor:
    case Form::Array:
      TORCHLEAN_CHECK(!lean_is_scalar(object) && children(object) == form.fields.size(),
                      "replay: a result changed shape");
      for (size_t i = 0; i < form.fields.size(); ++i)
        harvest(rec, form.fields[i], child(object, i), computed, check);
      return;
    default:
      return;
  }
}

std::optional<lean_obj_res> call(void* function, bool io, bool island, const uint64_t* words,
                                 size_t wordCount, lean_object* const* objects,
                                 size_t objectCount, const Maker& maker) {
  Region& r = *region;
  switch (r.mode) {
    case Mode::Record:
      return record(r, function, io, island, words, wordCount, objects, objectCount, maker);
    case Mode::Replay:
      try {
        return replay(r, function, io, words, wordCount, objects, objectCount);
      } catch (const std::exception& error) {
        // A replayed call that fails before it returns: the export's body runs instead.
        if (r.mode == Mode::Replay) diverge(r, error.what());
        return std::nullopt;
      }
    case Mode::Eager:
      return std::nullopt;
  }
  return std::nullopt;
}

void unreplayable(const char* where) {
  Region& r = *region;
  if (r.mode == Mode::Record) {
    refuse(r, std::string("an export that is not replayable: ") + where);
    r.unknown.insert(where);
  } else if (r.mode == Mode::Replay) {
    diverge(r, std::string("an export that is not replayable: ") + where);
  }
}

Tensor* pinned(ScalarType dtype, size_t count) {
  Region* r = region;
  if (!r || !r->current) return nullptr;
  auto& rec = *r->recording;
  auto& call = rec.calls[*r->current];
  if (r->capturing) {
    TORCHLEAN_CHECK(r->staged < call.constants.size(),
                    "replay: a staged vector the log does not have");
    auto& constant = rec.constants[call.constants[r->staged++]];
    TORCHLEAN_CHECK(constant.dtype == dtype && constant.count == count && constant.staging,
                    "replay: a staged vector changed size");
    return &*constant.staging;
  }
  if (r->mode == Mode::Record && r->refusal.empty() && !r->recomputing) {
    call.constants.push_back(static_cast<uint32_t>(rec.constants.size()));
    rec.constants.push_back({dtype, count, {}});
  }
  return nullptr;
}

Tensor* staging(b_lean_obj_arg object, ScalarType dtype, size_t count, HostKind kind) {
  Region* r = region;
  if (!r || !r->current) return nullptr;
  auto& rec = *r->recording;
  auto& call = rec.calls[*r->current];
  if (r->capturing) {
    TORCHLEAN_CHECK(r->uploaded < call.uploads.size(), "replay: an upload the log does not have");
    auto& upload = rec.uploads[call.uploads[r->uploaded++]];
    TORCHLEAN_CHECK(upload.dtype == dtype && upload.count == count && upload.staging,
                    "replay: an upload changed size");
    return &*upload.staging;
  }
  if (r->mode != Mode::Record || !r->refusal.empty()) return nullptr;
  for (auto& form : call.objects)
    if (form.kind == Form::Object && form.object.get() == object) {
      form.kind = Form::Host;
      form.index = static_cast<uint32_t>(rec.uploads.size());
      rec.uploads.push_back({dtype, count, {}, kind, {}});
      call.uploads.push_back(form.index);
      return nullptr;
    }
  refuse(*r, "an upload of a host array that is not an argument");
  return nullptr;
}

void retain(std::shared_ptr<void> resource) {
  if (region && region->capturing) region->recording->kept.push_back(std::move(resource));
}

bool guard(const Tensor& flag) {
  Region* r = region;
  if (!r || !r->current) {
    ++profiler::counts.host_reads;
    return item<bool>(flag);
  }
  auto& rec = *r->recording;
  auto& call = rec.calls[*r->current];
  const size_t g = r->guarded++;
  if (r->capturing) {
    const auto lane = rec.lanes.find(call.device);
    TORCHLEAN_CHECK(g < call.guards.size() && lane != rec.lanes.end() && lane->second.missed,
                    "replay: a guard the log does not have");
    const bool value = call.guards[g];
    // On the device, `missed |= (flag != value)`: the graph accumulates this guard's check into
    // the flag of its device's lane.
    const auto& missed = *lane->second.missed;
    const auto differs =
        aten<"ne.Tensor">(flag, scalar_for(flag, static_cast<std::int64_t>(value)));
    aten<"copy_">(missed, aten<"logical_or">(missed, differs));
    return value;
  }
  ++profiler::counts.host_reads;
  const bool value = item<bool>(flag);
  if (r->recomputing) {
    if (g >= call.guards.size() || call.guards[g] != value) r->missed = true;
  } else if (r->mode == Mode::Record) {
    call.guards.push_back(value);
  }
  return value;
}

void forget(torchlean_cuda_buffer* buffer) {
  // A handle of the region open on this thread: the region cannot close meanwhile, so its own lock
  // is enough.
  if (region && region->epoch == buffer->replay_epoch.load()) {
    std::lock_guard<std::mutex> lock(region->lock);
    region->live.erase(buffer);
    count(*region, buffer->replay_value, -1);
    buffer->replay_epoch = 0;
    return;
  }
  std::lock_guard<std::mutex> lock(registry);
  if (auto it = regions.find(buffer->replay_epoch); it != regions.end()) {
    // A release on another thread leaves the count unchanged, so the values keep their memory.
    std::lock_guard<std::mutex> inner(it->second->lock);
    it->second->live.erase(buffer);
  }
  buffer->replay_epoch = 0;
}

}  // namespace torchlean::replay
