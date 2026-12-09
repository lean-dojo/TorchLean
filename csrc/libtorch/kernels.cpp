// Generated kernels and the GPU runtime (`gpu.h`). The runtime compiler (`compiler.h`: NVRTC for
// CUDA, hipRTC for ROCm) compiles a kernel's source for the device's own architecture, and the
// runtime loads it in the device's primary context, torch's context, and launches it on torch's
// current stream, through the one launcher every generated kernel goes through, for buffers
// (`run_kernel`) and for rows (`launch_rows`, `enqueue_rows`). The device count, compute
// capability, memory and synchronization the bridge reports come from the runtime too. No other
// file of the bridge calls the compiler, and the only other callers of the runtime are the replay
// files, for streams, graphs and events (`replay_log.h`).
#include "torchlean_libtorch.h"
#include "compiler.h"
#include "gpu.h"
#include "replay.h"
#include "unstable.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace torchlean {
namespace {

void check_driver(gpu::status result) {
  if (result == gpu::ok) return;
  const char* message = gpu::message(result);
  fail("kernel ", gpu::driver, ": ", message ? message : "unknown error");
}

// Makes the primary context of device `index`, the context of torch's work on it, current on this
// thread and returns it. Each primary context is retained once and never released, so it lives as
// long as the process.
gpu::context primary_context(int32_t index) {
  static std::mutex lock;
  static std::vector<gpu::context> contexts;
  static std::vector<bool> retained;
  gpu::context context{};
  {
    std::lock_guard<std::mutex> guard(lock);
    if (static_cast<size_t>(index) >= contexts.size()) {
      contexts.resize(index + 1, gpu::context{});
      retained.resize(index + 1, false);
    }
    if (!retained[index]) {
      check_driver(gpu::retain(&contexts[index], index));
      retained[index] = true;
    }
    context = contexts[index];
  }
  check_driver(gpu::set_current(context));
  return context;
}

// The kernel sources compiled go to the directory `TORCHLEAN_KERNEL_SOURCES` names, if it is set,
// each as `<FNV-1a hash>.cu`, for compiling them elsewhere, such as for another architecture.
void keep_source(const std::string& source) {
  static const char* directory = std::getenv("TORCHLEAN_KERNEL_SOURCES");
  if (!directory || !*directory) return;
  uint64_t hash = 14695981039346656037ULL;
  for (const unsigned char c : source) hash = (hash ^ c) * 1099511628211ULL;
  char name[32];
  std::snprintf(name, sizeof name, "/%016llx.cu", static_cast<unsigned long long>(hash));
  const std::string path = directory + std::string(name);
  if (FILE* file = std::fopen(path.c_str(), "wb")) {
    std::fwrite(source.data(), 1, source.size(), file);
    std::fclose(file);
  }
}

// The stream captures under way (`note_capture`) and the modules whose unloading waits for them.
// Unloading a module fails a capture under way on the calling thread, whatever the module's
// device, and the wait for the module's context before it fails one on the module's device,
// whatever its thread. So a module evicted while a capture is under way on the evicting thread or
// on the module's device stays loaded, and the end of a capture unloads the modules kept for
// which neither the ending thread nor their device has one under way. The lock is held while a
// module unloads, so no capture begins on its device meanwhile.
struct Retired {
  int32_t device;
  gpu::context context;
  gpu::module module;
};
std::mutex retiring;
std::vector<size_t> device_captures;
std::vector<Retired> retired;
thread_local size_t thread_captures = 0;

// Whether a module of `device` cannot unload now; the caller holds `retiring`.
bool held_back(int32_t device) {
  const auto slot = static_cast<size_t>(device);
  return thread_captures > 0 || (slot < device_captures.size() && device_captures[slot] > 0);
}

struct CompiledKernel {
  int32_t device = 0;
  gpu::context context{};
  gpu::module module = nullptr;
  gpu::function function = nullptr;
  size_t image = 0;  // the bytes of its machine code

  ~CompiledKernel() {
    // Eviction can occur on a different host thread or after its device guard has changed. A
    // launch that did not wait (`run_kernel` with `checked` false, `enqueue_rows`) may still be
    // running, so the unload waits first, once no capture forbids it.
    if (!module) return;
    std::lock_guard<std::mutex> guard(retiring);
    if (held_back(device)) retired.push_back({device, context, module});
    else gpu::unload(context, module);
  }
};

// The source `text` of a kernel, of hash `hash` (`kernel_text`), in the shared string `*shared`
// if `shared` is not null, which the module cache then keeps rather than a copy.
struct Source {
  std::string_view text;
  size_t hash;
  const std::shared_ptr<const std::string>* shared;
};

Source source_of(const std::string& text) {
  return {text, std::hash<std::string_view>()(text), nullptr};
}

std::shared_ptr<CompiledKernel> compile_kernel(const Source& kernel) {
  const auto [source, hash, shared] = kernel;
  TORCHLEAN_CHECK(source.size() <= 16 * 1024 * 1024, "kernel: generated source exceeds 16 MiB");
  const int32_t index = device_index();
  const gpu::context context = primary_context(index);
  // Loaded modules, most recently used first, found by context and source. Kernels with literal
  // shapes, such as the reproducible product's, give one source per call shape, so the cache holds
  // many and finds them by hash. Machine code is kept per architecture and source: while it stays
  // cached, a source compiled for an architecture loads on every device of it without compiling
  // again. Each of the two keeps at most its count of entries and `bytes` of their sources and
  // machine code, or its newest entry alone, and evicts the least recently used first. A source is
  // held once in each, by its entry, which the table finds through a view of it and its hash. A
  // source in the string the entry holds is the entry's without comparing their characters, and a
  // shared string found equal to it takes its place, so the next lookups in it compare none.
  struct Key {
    gpu::context context;
    std::string_view source;
    size_t hash;
  };
  struct KeyHash {
    size_t operator()(const Key& key) const {
      return key.hash ^ (std::hash<gpu::context>()(key.context) << 1);
    }
  };
  struct KeyEqual {
    bool operator()(const Key& a, const Key& b) const {
      return a.context == b.context && a.hash == b.hash && a.source.size() == b.source.size() &&
             (a.source.data() == b.source.data() || a.source == b.source);
    }
  };
  struct Entry {
    std::shared_ptr<const std::string> source;
    size_t hash;
    std::shared_ptr<CompiledKernel> kernel;
  };
  using Program = std::pair<std::string, std::string>;
  constexpr size_t modules = 1024, programs = 256, bytes = size_t{256} << 20;
  static std::mutex lock;
  static std::list<Entry> cache;
  static std::unordered_map<Key, std::list<Entry>::iterator, KeyHash, KeyEqual> loaded;
  static std::list<Program> compiled;
  static std::unordered_map<std::string_view, std::list<Program>::iterator> cubin_of;
  static size_t cache_bytes = 0, compiled_bytes = 0;
  std::lock_guard<std::mutex> guard(lock);
  if (auto found = loaded.find(Key{context, source, hash}); found != loaded.end()) {
    const auto entry = found->second;
    cache.splice(cache.begin(), cache, entry);
    if (shared && entry->source != *shared) {
      loaded.erase(found);
      entry->source = *shared;
      loaded[Key{context, *entry->source, hash}] = entry;
    }
    ++profiler::counts.cache_hits;
    return entry->kernel;
  }

  const auto text = shared ? *shared : std::make_shared<const std::string>(source);
  // The compiler compiles for the device's own architecture.
  std::string architecture;
  check_driver(gpu::architecture(&architecture, index));
  std::string program_key = architecture + "\n" + *text;
  std::string cubin;
  if (auto found = cubin_of.find(program_key); found != cubin_of.end()) {
    compiled.splice(compiled.begin(), compiled, found->second);
    cubin = found->second->second;
    ++profiler::counts.cache_hits;
  } else {
    keep_source(*text);
    const auto start = std::chrono::steady_clock::now();
    cubin = compiler::compile(*text, architecture);
    ++profiler::counts.compiles;
    profiler::counts.compile_ns += static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() -
                                                             start)
            .count());
    compiled_bytes += program_key.size() + cubin.size();
    compiled.push_front({std::move(program_key), cubin});
    cubin_of[compiled.front().first] = compiled.begin();
    while (compiled.size() > programs || (compiled_bytes > bytes && compiled.size() > 1)) {
      compiled_bytes -= compiled.back().first.size() + compiled.back().second.size();
      cubin_of.erase(compiled.back().first);
      compiled.pop_back();
    }
  }
  auto result = std::make_shared<CompiledKernel>();
  result->device = index;
  result->context = context;
  result->image = cubin.size();
  check_driver(gpu::load(&result->module, cubin.data()));
  check_driver(gpu::find(&result->function, result->module, "torchlean_kernel"));
  cache_bytes += text->size() + result->image;
  cache.push_front({text, hash, result});
  loaded[Key{context, *text, hash}] = cache.begin();
  // Shared ownership retains evicted modules until any launch using them has finished.
  while (cache.size() > modules || (cache_bytes > bytes && cache.size() > 1)) {
    const auto& [kept, kept_hash, kernel] = cache.back();
    cache_bytes -= kept->size() + kernel->image;
    loaded.erase(Key{kernel->context, *kept, kept_hash});
    cache.pop_back();
  }
  return result;
}

// A zeroed error record on CUDA device `index` for launches that do not read theirs back. It is
// never freed.
Tensor unread_record(int32_t index) {
  static std::mutex lock;
  static std::vector<Tensor*> records;
  std::lock_guard<std::mutex> guard(lock);
  const auto slot = static_cast<size_t>(index);
  if (records.size() <= slot) records.resize(slot + 1, nullptr);
  if (!records[slot])
    records[slot] = new Tensor(
        aten<"zeros">({4}, tensor_options{}.dtype(kLong).device(Device(kCUDA, index))));
  return *records[slot];
}

// The one launcher of generated kernels: the launches of `kernel` in order on `stream`, a stream
// of device `index`, in blocks of `lanes × 1 × 1` threads, skipping launches without threads. A
// block kernel's guard returns unless `blockDim.x` is its program's lanes, which its source carries
// (`TorchLean.Kernel.CUDA.Source.lanes`); thread and row kernels run under any width. It returns
// once they are queued; the caller waits for them or keeps their inputs for the stream.
void enqueue(const CompiledKernel& kernel, std::vector<launch>& launches, gpu::stream stream,
             int32_t index, uint64_t lanes) {
  int limit = 0;
  check_driver(gpu::block_limit(&limit, kernel.function));
  TORCHLEAN_CHECK(lanes > 0 && lanes <= static_cast<uint64_t>(limit), "kernel: a block of ", lanes,
                  " threads is outside 1 to ", limit);
  uint64_t grid = 0;
  check_driver(gpu::grid_extent(&grid, lanes, index));
  std::vector<void*> pointers;
  for (auto& entry : launches) {
    if (entry.count == 0) continue;
    const uint64_t blocks = (entry.count + lanes - 1) / lanes;
    TORCHLEAN_CHECK(blocks <= grid, "kernel: the launch exceeds the ", gpu::platform,
                    " grid extent");
    pointers.clear();
    for (auto& argument : entry.arguments) pointers.push_back(&argument);
    check_driver(gpu::launch(kernel.function, static_cast<unsigned int>(blocks),
                             static_cast<unsigned int>(lanes), stream, pointers.data()));
    ++profiler::counts.launches;
  }
}

}  // namespace

int device_count() {
  int count = 0;
  if (gpu::count(&count) != gpu::ok) return 0;
  return count;
}

uint32_t compute_capability(int32_t index) {
  int major = 0, minor = 0;
  check_driver(gpu::capability(&major, &minor, index));
  return static_cast<uint32_t>(major * 10 + minor);
}

void make_current(std::int32_t index) { primary_context(index); }

void note_capture(std::int32_t index, bool begun) {
  std::lock_guard<std::mutex> guard(retiring);
  const auto slot = static_cast<size_t>(index);
  if (device_captures.size() <= slot) device_captures.resize(slot + 1, 0);
  if (begun) {
    ++device_captures[slot];
    ++thread_captures;
    return;
  }
  if (device_captures[slot] > 0) --device_captures[slot];
  if (thread_captures > 0) --thread_captures;
  // The modules no capture holds back any more unload, in the order they were evicted.
  size_t kept = 0;
  for (const auto& entry : retired) {
    if (held_back(entry.device)) retired[kept++] = entry;
    else gpu::unload(entry.context, entry.module);
  }
  retired.resize(kept);
}

uint64_t memory_info(bool total) {
  size_t free_bytes = 0, total_bytes = 0;
  primary_context(device_index());
  check_driver(gpu::memory(&free_bytes, &total_bytes));
  return total ? total_bytes : free_bytes;
}

void synchronize() {
  primary_context(device_index());
  check_driver(gpu::synchronize());
}

namespace {

// `run_kernel` of the source `source`. A caller whose kernel reads directly, as the reproducible
// product's does (`TorchLean.Kernel.Matmul.fits`, `TorchLean.Kernel.Matmul.Tiled.fits`,
// `TorchLean.Kernel.Matmul.Staged.fits`: its reads stay inside inputs of the extents its guard
// checks, and the caller checks them first, since a guard that fails stores nothing in the
// uninitialized output), passes `checked` false: the launch skips the error-record readback
// (retiring an evicted module still waits for its context), and the kernel's record is a shared
// zeroed one that it never writes. The kernel's `count` argument is its thread count.
Tensor run_source(const Source& source, const std::vector<Tensor>& inputs, ScalarType scalar,
                  uint64_t count, uint64_t stride, bool checked,
                  std::optional<uint64_t> workers, uint64_t lanes) {
  TORCHLEAN_CHECK(stride > 0 && stride <= INT64_MAX && count <= INT64_MAX / stride,
                  "kernel: invalid scalar width or output extent");
  TORCHLEAN_CHECK(count * stride <= SIZE_MAX / element_size(scalar),
                  "kernel: output byte size overflow");
  // The device of the inputs read from buffers, or the selected one for inputs uploaded here.
  const int32_t index = device_index();
  const auto kernel = compile_kernel(source);
  // A captured launch keeps its module loaded for as long as the replay's graph does.
  replay::retain(kernel);
  const auto output = aten<"empty.memory_format">({static_cast<int64_t>(count * stride)},
                                                  options().dtype(scalar));
  const uint64_t launched = workers.value_or(count);
  // The inputs' contract holds whether or not there is an output to compute.
  for (const auto& input : inputs) {
    TORCHLEAN_CHECK(input.device() == output.device() && input.scalar_type() == scalar &&
                    input.is_contiguous(), "kernel: input device, dtype or layout mismatch");
    TORCHLEAN_CHECK(input.numel() % stride == 0, "kernel: truncated input scalar encoding");
  }
  if (count == 0) return output;
  // A generated kernel has no more threads than output scalars: one per scalar, one per tile of
  // scalars, or a block's lanes per tile, which Lean generates only for a product with at least as
  // many scalars as threads.
  TORCHLEAN_CHECK(launched > 0 && launched <= count, "kernel: thread count outside 1 to ", count);
  const auto error = checked ? aten<"zeros">({4}, options().dtype(kLong)) : unread_record(index);
  // The kernel's arguments, each a 64-bit word: every input's address and number of scalars, then
  // the output's and the error record's addresses and the thread count.
  std::vector<launch> launches{{launched, {}}};
  auto& arguments = launches.front().arguments;
  arguments.reserve(inputs.size() * 2 + 3);
  for (const auto& input : inputs) {
    arguments.push_back(reinterpret_cast<uint64_t>(input.const_data_ptr()));
    arguments.push_back(static_cast<uint64_t>(input.numel()) / stride);
  }
  arguments.push_back(reinterpret_cast<uint64_t>(output.mutable_data_ptr()));
  arguments.push_back(reinterpret_cast<uint64_t>(error.mutable_data_ptr()));
  arguments.push_back(launched);
  const auto stream = static_cast<gpu::stream>(current_stream(index));
  enqueue(*kernel, launches, stream, index, lanes);
  // Without the wait, the allocator must keep the inputs' memory until the kernel is done on this
  // stream, whichever stream allocated them; the module waits for its context before unloading.
  if (!checked) {
    for (const auto& input : inputs) unstable::record_stream(input.get(), stream);
    return output;
  }
  // Keep inputs and the module alive until execution and error reporting have completed.
  // The blocking copy also sequences ATen's error initialization on the same stream.
  const auto host_error = host_copy(error);
  const auto* record = host_error.const_data_ptr<int64_t>();
  TORCHLEAN_CHECK(record[0] == 0, "kernel: input ", static_cast<uint64_t>(record[1]),
                  " index ", static_cast<uint64_t>(record[2]), " is outside size ",
                  static_cast<uint64_t>(record[3]));
  return output;
}

}  // namespace

KernelText kernel_text(std::string text) {
  const size_t hash = std::hash<std::string_view>()(text);
  return {std::make_shared<const std::string>(std::move(text)), hash};
}

Tensor run_kernel(const std::string& source, const std::vector<Tensor>& inputs, ScalarType scalar,
                  uint64_t count, uint64_t stride, bool checked,
                  std::optional<uint64_t> workers, uint64_t lanes) {
  return run_source(source_of(source), inputs, scalar, count, stride, checked, workers, lanes);
}

Tensor run_kernel(const KernelText& source, const std::vector<Tensor>& inputs, ScalarType scalar,
                  uint64_t count, uint64_t stride, bool checked,
                  std::optional<uint64_t> workers, uint64_t lanes) {
  TORCHLEAN_CHECK(source.text, "kernel: no source");
  return run_source({*source.text, source.hash, &source.text}, inputs, scalar, count, stride,
                    checked, workers, lanes);
}

rows_kernel compile_rows(const std::string& source) {
  return compile_kernel(source_of(source));
}

void launch_rows(const rows_kernel& handle, std::vector<launch>& launches) {
  const int32_t index = device_index();
  const auto stream = static_cast<gpu::stream>(current_stream(index));
  enqueue(*static_cast<const CompiledKernel*>(handle.get()), launches, stream, index,
          thread_lanes);
  // The caller holds the module until the launches have finished.
  check_driver(gpu::stream_synchronize(stream));
}

void launch_rows(const std::string& source, std::vector<launch>& launches) {
  launch_rows(compile_rows(source), launches);
}

void enqueue_rows(const std::string& source, std::vector<launch>& launches,
                  const std::vector<Tensor>& tensors) {
  const int32_t index = device_index();
  const auto kernel = compile_kernel(source_of(source));
  replay::retain(kernel);
  const auto stream = static_cast<gpu::stream>(current_stream(index));
  enqueue(*kernel, launches, stream, index, thread_lanes);
  for (const auto& value : tensors) unstable::record_stream(value.get(), stream);
}

void copy_from_host(const Tensor& destination, const void* source) {
  TORCHLEAN_CHECK(destination.is_cuda() && destination.is_contiguous(),
                  "LibTorch: a host copy needs a contiguous device tensor");
  const int32_t index = destination.get_device_index();
  primary_context(index);
  const size_t bytes = static_cast<size_t>(destination.numel()) * destination.element_size();
  if (bytes == 0) return;
  profiler::counts.upload_bytes += bytes;
  check_driver(gpu::copy_from_host(reinterpret_cast<gpu::address>(destination.mutable_data_ptr()),
                                   source, bytes, static_cast<gpu::stream>(current_stream(index))));
}

}  // namespace torchlean

using namespace torchlean;

// The GPU runtime the bridge is built against and its release, such as `CUDA 13.0`.
extern "C" LEAN_EXPORT lean_obj_res torchlean_libtorch_platform() {
  const std::string platform = std::string(gpu::platform) + " " +
                               std::to_string(gpu::release_major) + "." +
                               std::to_string(gpu::release_minor);
  return lean_io_result_mk_ok(lean_mk_string(platform.c_str()));
}

// The source's scalar layout and stride are generated together by Lean. Byte tensors
// preserve wide words, signed zeros and NaN payloads without numerical conversion.
extern "C" LEAN_EXPORT lean_obj_res torchlean_kernel_run_bytes(
    b_lean_obj_arg source, uint32_t format, uint64_t width,
    b_lean_obj_arg arrays, uint64_t count) {
  return io([&] {
    TORCHLEAN_CHECK(format <= 2 && width > 0, "kernel: invalid encoded scalar layout");
    const auto scalar = format == 0 ? kFloat : format == 1 ? kDouble : kByte;
    TORCHLEAN_CHECK(format == 2 || width == element_size(scalar),
                    "kernel: native scalar width mismatch");
    std::vector<Tensor> inputs;
    inputs.reserve(lean_array_size(arrays));
    for (size_t i = 0; i < lean_array_size(arrays); ++i) {
      const auto object = lean_array_uget(arrays, i);
      TORCHLEAN_CHECK(lean_sarray_size(object) % width == 0, "kernel: invalid input byte extent");
      inputs.push_back(device_copy(host_words(object, scalar, "kernel: invalid input byte extent"),
                                   scalar));
    }
    const auto result =
        run_kernel(string_of(source), inputs, scalar, count, format == 2 ? width : 1);
    return word_bytes(result);
  });
}

// A resident launch reads its inputs' own storage: native buffers of the dtype of `format`
// (`encoding` none), or encoded buffers of the configured format `encoding`, of `width` bytes per
// word. The output is a new buffer of the same kind. A `pointwise` kernel is one that Lean proves
// reads each input only at the output index, so inputs of `count` scalars keep its reads inside
// them: the launch checks those sizes, skips the error-record readback and is replayable, as the
// reproducible product's is.
extern "C" LEAN_EXPORT lean_obj_res torchlean_kernel_run_resident(
    b_lean_obj_arg source, uint32_t format, b_lean_obj_arg encoding, uint64_t width,
    b_lean_obj_arg objects, uint64_t count, uint8_t pointwise) {
  if (pointwise)
    TORCHLEAN_REPLAYABLE(torchlean_kernel_run_resident, source, format, encoding, width, objects,
                         count, pointwise);
  return torchlean::attempt([&] {
    const auto descriptor = lean_is_scalar(encoding) ? nullptr : lean_ctor_get(encoding, 0);
    TORCHLEAN_CHECK(format <= 2 && (format == 2) == (descriptor != nullptr) && width > 0,
                    "kernel: invalid encoded scalar layout");
    const auto scalar = format == 0 ? kFloat : format == 1 ? kDouble : kByte;
    TORCHLEAN_CHECK(descriptor || width == element_size(scalar),
                    "kernel: native scalar width mismatch");
    std::vector<Tensor> inputs;
    inputs.reserve(lean_array_size(objects));
    for (size_t i = 0; i < lean_array_size(objects); ++i) {
      const auto object = lean_array_uget(objects, i);
      const auto* buffer = torchlean_cuda_buffer_unbox(object);
      // Equal widths do not make equal formats: 0x3c00 is 1 in binary16 and 2^-7 in bfloat16.
      TORCHLEAN_CHECK(torchlean::same_format(buffer->format, descriptor) &&
                          (!descriptor || buffer->width == width) && buffer->tensor,
                      "kernel: an input's format, width or storage is not the launch's");
      TORCHLEAN_CHECK(!pointwise || buffer->size == count,
                      "kernel: a pointwise input's size is not the output's");
      if (!descriptor) {
        // Its dtype is checked against the launch's with the layout, by `run_kernel`.
        inputs.push_back(torchlean::tensor(object));
        continue;
      }
      torchlean::on(*buffer->tensor);
      inputs.push_back(*buffer->tensor);
    }
    auto output = run_kernel(string_of(source), inputs, scalar, count,
                             descriptor ? width : 1, !pointwise);
    return descriptor ? torchlean::encoded(std::move(output), descriptor, width)
                      : torchlean::box(std::move(output));
  });
}
