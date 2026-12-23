// Generated kernels and the GPU runtime (`gpu.h`). The runtime compiler (`compiler.h`: NVRTC for
// CUDA, hipRTC for ROCm) compiles a kernel's source for the device's own architecture, and the
// runtime loads it in the device's primary context, torch's context, and launches it on torch's
// current stream, through the one launcher every generated kernel goes through, for buffers
// (`run_kernel`) and for rows (`launch_rows`, `enqueue_rows`). The device count, identity, compute
// capability, memory and synchronization the bridge reports come from the runtime too, and so do
// the copies between devices (`copy_between_devices`). No other file of the bridge calls the
// compiler, and the only other callers of the runtime are the replay files, for streams, graphs
// and events (`replay_log.h`).
#include "torchlean_libtorch.h"
#include "compiler.h"
#include "gpu.h"
#include "replay.h"
#include "unstable.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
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

// The devices the per-device state of this file has room for, as the replay's device locks
// (`replay_capture.cpp`). A device index outside them fails the call.
constexpr size_t device_slots = 256;

size_t slot_of(int32_t index) {
  TORCHLEAN_CHECK(index >= 0 && static_cast<size_t>(index) < device_slots, "kernel: device ", index,
                  " is outside 0 to ", device_slots - 1);
  return static_cast<size_t>(index);
}

// Makes the primary context of device `index`, the context of torch's work on it, current on this
// thread and returns it. Each primary context is retained once, by the first call for its device,
// and never released, so it lives as long as the process. Later calls take no lock: a call for
// another device, on another thread, never waits for this one.
gpu::context primary_context(int32_t index) {
  struct Contexts {
    std::array<std::once_flag, device_slots> retained;
    std::array<gpu::context, device_slots> context{};
  };
  static auto* table = new Contexts();  // never destroyed: modules outlive static destruction
  const size_t slot = slot_of(index);
  std::call_once(table->retained[slot],
                 [&] { check_driver(gpu::retain(&table->context[slot], index)); });
  const gpu::context context = table->context[slot];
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
  int block_limit = 0;  // the most threads a block of `function` may have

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

Source source_of(std::string_view text) {
  return {text, std::hash<std::string_view>()(text), nullptr};
}

Source source_of(const KernelText& text) {
  TORCHLEAN_CHECK(text.text, "kernel: no source");
  return {*text.text, text.hash, &text.text};
}

// The Lean strings of kernel sources this thread has launched, by the string's address. An entry
// holds a reference to its string, so that no other string takes the address while the entry
// lives, and Lean changes no string that has more than one reference in place, so the address names
// the text. It holds the text's hash from the string's first launch, and from its second a copy of
// the text, which the module cache then keeps (`text`), so that its later launches read no
// character of it. A string launched once, such as a source built again for every launch, is never
// copied, and the strings launched once are kept for at most `once_bytes` of their text, so that
// strings built for one launch each are not held long after it. It holds at most `entries` strings
// and `bytes` of copies: a new string that would pass `entries` or `once_bytes` drops the strings
// launched once, and all strings if half of `entries` or more are left; a copy that would pass
// `bytes` drops all. A string longer than `once_bytes` is not held: each of its launches hashes it
// again. The references are released by this thread, when entries are dropped or when the thread
// ends.
struct LeanTexts {
  static constexpr size_t entries = 256, bytes = size_t{64} << 20, once_bytes = size_t{512} << 10;
  struct Entry {
    size_t hash;
    KernelText text;  // empty until the string's second launch
  };
  std::unordered_map<const lean_object*, Entry> texts;
  size_t held = 0;  // the bytes of the copies
  size_t once = 0;  // the bytes of the strings launched once
  void clear() {
    for (const auto& [string, entry] : texts) lean_dec(const_cast<lean_object*>(string));
    texts.clear();
    held = once = 0;
  }
  // Room for one more string launched once, of `size` bytes.
  void make_room(size_t size) {
    if (texts.size() < entries && once + size <= once_bytes) return;
    for (auto it = texts.begin(); it != texts.end();) {
      if (it->second.text.text) {
        ++it;
        continue;
      }
      lean_dec(const_cast<lean_object*>(it->first));
      it = texts.erase(it);
    }
    once = 0;
    if (texts.size() >= entries / 2) clear();
  }
  ~LeanTexts() { clear(); }
};
thread_local LeanTexts lean_texts;

// The source of a launch of the Lean string `string`, a kernel source Lean generated, as every
// export that launches one receives it, found in this thread's `lean_texts`; `kept` receives the
// copy of the text, if the string has one, which the source then names and the caller keeps for
// the launch.
Source lean_source(b_lean_obj_arg string, KernelText& kept) {
  const std::string_view text = view_of(string);
  auto found = lean_texts.texts.find(string);
  if (found == lean_texts.texts.end()) {
    if (text.size() > LeanTexts::once_bytes) return source_of(text);
    lean_texts.make_room(text.size());
    const size_t hash = std::hash<std::string_view>()(text);
    lean_inc(const_cast<lean_object*>(string));
    lean_texts.texts.emplace(string, LeanTexts::Entry{hash, {}});
    lean_texts.once += text.size();
    return {text, hash, nullptr};
  }
  if (!found->second.text.text) {
    if (lean_texts.held + text.size() > LeanTexts::bytes) {
      const size_t hash = found->second.hash;
      lean_texts.clear();
      lean_inc(const_cast<lean_object*>(string));
      found = lean_texts.texts.emplace(string, LeanTexts::Entry{hash, {}}).first;
    } else {
      lean_texts.once -= text.size();
    }
    found->second.text = {std::make_shared<const std::string>(text), found->second.hash};
    lean_texts.held += text.size();
  }
  kept = found->second.text;
  return source_of(kept);
}

// A loaded module's key: its context and its source, by a view of the text and its hash.
struct ModuleKey {
  gpu::context context;
  std::string_view source;
  size_t hash;
};
struct ModuleKeyHash {
  size_t operator()(const ModuleKey& key) const {
    return key.hash ^ (std::hash<gpu::context>()(key.context) << 1);
  }
};
struct ModuleKeyEqual {
  bool operator()(const ModuleKey& a, const ModuleKey& b) const {
    return a.context == b.context && a.hash == b.hash && a.source.size() == b.source.size() &&
           (a.source.data() == b.source.data() || a.source == b.source);
  }
};

// A loaded kernel and the shared string of its source, which its key views.
struct Loaded {
  std::shared_ptr<const std::string> source;
  size_t hash;
  std::shared_ptr<CompiledKernel> kernel;
};

// The kernels this thread has found, by key: the front of the shared cache of `compile_kernel`,
// which the thread reads and writes without a lock. It holds at most `front_size` of them, and a
// kernel new to it found while it holds that many replaces them all; a kernel it holds already
// replaces only its own entry. A kernel it holds stays loaded while it holds it, also after the
// shared cache has evicted it, as a `rows_kernel` keeps one.
constexpr size_t front_size = 256;
thread_local std::unordered_map<ModuleKey, Loaded, ModuleKeyHash, ModuleKeyEqual> front;

// `kernel`'s entry of this thread's front, the shared string `*shared` taking the place of the
// entry's own when the two are equal, so that the next lookups by it compare no character.
void remember(Loaded found, const ModuleKey& key, const std::shared_ptr<const std::string>* shared) {
  if (shared && found.source != *shared) found.source = *shared;
  front.erase(key);
  if (front.size() >= front_size) front.clear();
  const ModuleKey own{key.context, *found.source, found.hash};
  front.emplace(own, std::move(found));
}

// The kernel of `kernel` on the current device's primary context: from this thread's front, else
// from the module cache shared by every thread, else loaded from machine code compiled for the
// device's architecture, compiling it first if no thread has. The shared cache's lock is held only
// to look entries up and to insert them, never while a compiler runs or a module loads, so a thread
// that finds its kernel in its front, or compiles one, makes no other thread wait. Two threads that
// need the same machine code compile it once: the second waits for the first's result.
std::shared_ptr<CompiledKernel> compile_kernel(const Source& kernel) {
  const std::string_view source = kernel.text;
  const size_t hash = kernel.hash;
  const std::shared_ptr<const std::string>* const shared = kernel.shared;
  TORCHLEAN_CHECK(source.size() <= 16 * 1024 * 1024, "kernel: generated source exceeds 16 MiB");
  const int32_t index = device_index();
  const gpu::context context = primary_context(index);
  const ModuleKey key{context, source, hash};
  if (auto found = front.find(key); found != front.end()) {
    ++profiler::counts.cache_hits;
    auto result = found->second.kernel;
    if (shared && found->second.source != *shared) remember(found->second, key, shared);
    return result;
  }
  // Loaded modules, most recently used first, found by context and source. Kernels with literal
  // shapes, such as the reproducible product's, give one source per call shape, so the cache holds
  // many and finds them by hash. Machine code is kept per architecture and source: while it stays
  // cached, a source compiled for an architecture loads on every device of it without compiling
  // again. Each of the two keeps at most its count of entries and `bytes` of their sources and
  // machine code, or its newest entry alone, and evicts the least recently used first. A source is
  // held once in each, by its entry, which the table finds through a view of it and its hash. A
  // source in the string the entry holds is the entry's without comparing their characters, and a
  // shared string found equal to it takes its place, so the next lookups in it compare none.
  using Program = std::pair<std::string, std::string>;
  using Compiled = std::shared_future<std::shared_ptr<const std::string>>;
  constexpr size_t modules = 1024, programs = 256, bytes = size_t{256} << 20;
  static std::mutex lock;
  static std::list<Loaded> cache;
  static std::unordered_map<ModuleKey, std::list<Loaded>::iterator, ModuleKeyHash, ModuleKeyEqual>
      loaded;
  static std::list<Program> compiled;
  static std::unordered_map<std::string_view, std::list<Program>::iterator> cubin_of;
  // Machine code a thread is compiling now, by program key, for the threads that need it too.
  static std::unordered_map<std::string, Compiled> compiling;
  static size_t cache_bytes = 0, compiled_bytes = 0;
  // The cache's entry of `key`, brought to the front, or none; the caller holds `lock`.
  const auto lookup = [&](const ModuleKey& k) -> std::optional<Loaded> {
    const auto found = loaded.find(k);
    if (found == loaded.end()) return std::nullopt;
    const auto entry = found->second;
    cache.splice(cache.begin(), cache, entry);
    if (shared && entry->source != *shared) {
      loaded.erase(found);
      entry->source = *shared;
      loaded[ModuleKey{context, *entry->source, hash}] = entry;
    }
    return *entry;
  };
  std::string architecture;
  std::string program_key;
  std::shared_ptr<const std::string> cubin;
  std::optional<std::promise<std::shared_ptr<const std::string>>> producing;
  std::optional<Compiled> awaited;
  std::shared_ptr<const std::string> text;
  {
    std::lock_guard<std::mutex> guard(lock);
    if (auto found = lookup(key)) {
      ++profiler::counts.cache_hits;
      remember(*found, key, shared);
      return found->kernel;
    }
    text = shared ? *shared : std::make_shared<const std::string>(source);
    // The compiler compiles for the device's own architecture.
    check_driver(gpu::architecture(&architecture, index));
    program_key = architecture + "\n" + *text;
    if (auto found = cubin_of.find(program_key); found != cubin_of.end()) {
      compiled.splice(compiled.begin(), compiled, found->second);
      cubin = std::make_shared<const std::string>(found->second->second);
      ++profiler::counts.cache_hits;
    } else if (auto running = compiling.find(program_key); running != compiling.end()) {
      awaited = running->second;
      ++profiler::counts.cache_hits;
    } else {
      producing.emplace();
      compiling.emplace(program_key, producing->get_future().share());
    }
  }
  if (awaited) cubin = awaited->get();
  if (producing) {
    // This thread compiles; the others that need the program wait for its result or its error.
    try {
      keep_source(*text);
      const auto start = std::chrono::steady_clock::now();
      cubin = std::make_shared<const std::string>(compiler::compile(*text, architecture));
      ++profiler::counts.compiles;
      profiler::counts.compile_ns += static_cast<uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() -
                                                               start)
              .count());
    } catch (...) {
      producing->set_exception(std::current_exception());
      std::lock_guard<std::mutex> guard(lock);
      compiling.erase(program_key);
      throw;
    }
    producing->set_value(cubin);
    std::lock_guard<std::mutex> guard(lock);
    compiling.erase(program_key);
    if (cubin_of.find(program_key) == cubin_of.end()) {
      compiled_bytes += program_key.size() + cubin->size();
      compiled.push_front({program_key, *cubin});
      cubin_of[compiled.front().first] = compiled.begin();
      while (compiled.size() > programs || (compiled_bytes > bytes && compiled.size() > 1)) {
        compiled_bytes -= compiled.back().first.size() + compiled.back().second.size();
        cubin_of.erase(compiled.back().first);
        compiled.pop_back();
      }
    }
  }
  auto result = std::make_shared<CompiledKernel>();
  result->device = index;
  result->context = context;
  result->image = cubin->size();
  check_driver(gpu::load(&result->module, cubin->data()));
  check_driver(gpu::find(&result->function, result->module, "torchlean_kernel"));
  check_driver(gpu::block_limit(&result->block_limit, result->function));
  std::lock_guard<std::mutex> guard(lock);
  // Another thread may have loaded the same kernel on this context meanwhile: its module is kept,
  // and this one unloads when `result` goes.
  if (auto found = lookup(key)) {
    remember(*found, key, shared);
    return found->kernel;
  }
  cache_bytes += text->size() + result->image;
  cache.push_front({text, hash, result});
  loaded[ModuleKey{context, *text, hash}] = cache.begin();
  // Shared ownership retains evicted modules until any launch using them has finished.
  while (cache.size() > modules || (cache_bytes > bytes && cache.size() > 1)) {
    const auto& [kept, kept_hash, evicted] = cache.back();
    cache_bytes -= kept->size() + evicted->image;
    loaded.erase(ModuleKey{evicted->context, *kept, kept_hash});
    cache.pop_back();
  }
  remember(cache.front(), key, shared);
  return result;
}

// A zeroed error record on CUDA device `index` for launches that do not read theirs back. It is
// never freed.
Tensor unread_record(int32_t index) {
  struct Records {
    std::array<std::once_flag, device_slots> made;
    std::array<Tensor*, device_slots> record{};
  };
  static auto* table = new Records();  // never destroyed
  const size_t slot = slot_of(index);
  std::call_once(table->made[slot], [&] {
    table->record[slot] = new Tensor(
        aten<"zeros">({4}, tensor_options{}.dtype(kLong).device(Device(kCUDA, index))));
  });
  return *table->record[slot];
}

// The grid dimension of device `index` in blocks (`gpu::grid_dimension`), read from the runtime
// once per device.
uint64_t grid_dimension(int32_t index) {
  struct Limits {
    std::array<std::once_flag, device_slots> read;
    std::array<uint64_t, device_slots> blocks{};
  };
  static auto* table = new Limits();  // never destroyed
  const size_t slot = slot_of(index);
  std::call_once(table->read[slot],
                 [&] { check_driver(gpu::grid_dimension(&table->blocks[slot], index)); });
  return table->blocks[slot];
}

// The one launcher of generated kernels: the launches of `kernel` in order on `stream`, a stream
// of device `index`, in blocks of `lanes × 1 × 1` threads, skipping launches without threads. A
// block kernel's guard returns unless `blockDim.x` is its program's lanes, which its source carries
// (`TorchLean.Kernel.CUDA.Source.lanes`); thread and row kernels run under any width. It returns
// once they are queued; the caller waits for them or keeps their inputs for the stream.
void enqueue(const CompiledKernel& kernel, std::vector<launch>& launches, gpu::stream stream,
             int32_t index, uint64_t lanes) {
  const int limit = kernel.block_limit;
  TORCHLEAN_CHECK(lanes > 0 && lanes <= static_cast<uint64_t>(limit), "kernel: a block of ", lanes,
                  " threads is outside 1 to ", limit);
  const uint64_t grid = gpu::grid_extent(grid_dimension(index), lanes);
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

// The process's device count, which cannot change while it runs (the driver fixes the visible
// devices when it starts), queried once it is known: every buffer move and device selection asks
// for it. A failed or empty query is not kept, so a driver that starts later is asked again.
int device_count() {
  static std::atomic<int> known{0};
  if (const int count = known.load(std::memory_order_relaxed); count > 0) return count;
  int count = 0;
  if (gpu::count(&count) != gpu::ok) return 0;
  if (count > 0) known.store(count, std::memory_order_relaxed);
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
    for (const auto& input : inputs) unstable::record_stream(input.get(), stream, index);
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
  return run_source(source_of(source), inputs, scalar, count, stride, checked, workers, lanes);
}

rows_kernel compile_rows(b_lean_obj_arg source) {
  KernelText kept;
  return compile_kernel(lean_source(source, kept));
}

void launch_rows(const rows_kernel& handle, std::vector<launch>& launches) {
  const int32_t index = device_index();
  const auto stream = static_cast<gpu::stream>(current_stream(index));
  enqueue(*static_cast<const CompiledKernel*>(handle.get()), launches, stream, index,
          thread_lanes);
  // The caller holds the module until the launches have finished.
  check_driver(gpu::stream_synchronize(stream));
}

void enqueue_rows(const KernelText& source, std::vector<launch>& launches,
                  const std::vector<Tensor>& tensors) {
  const int32_t index = device_index();
  const auto kernel = compile_kernel(source_of(source));
  replay::retain(kernel);
  const auto stream = static_cast<gpu::stream>(current_stream(index));
  enqueue(*kernel, launches, stream, index, thread_lanes);
  for (const auto& value : tensors) unstable::record_stream(value.get(), stream, index);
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

namespace {

// The stream of device `target` that copies the values of device `source` (`copy_between_devices`):
// made by the first copy between the two, with `target`'s direct access to the memory of `source`
// enabled where the devices allow it, by the call ATen's copies between devices make
// (`unstable::enable_peer_access`), and kept for the life of the process. It does not wait for the
// work of `target`'s legacy default stream. Each pair of devices has its own, so a copy that waits
// for a busy source holds up no copy from another device, while the copies between one pair run
// one after another on it; later calls take no lock.
gpu::stream copy_stream(int32_t target, int32_t source) {
  struct Sources {
    std::array<std::once_flag, device_slots> made;
    std::array<gpu::stream, device_slots> stream{};
  };
  struct Targets {
    std::array<std::once_flag, device_slots> made;
    std::array<Sources*, device_slots> sources{};
  };
  static auto* table = new Targets();  // never destroyed, as the primary contexts
  const size_t to = slot_of(target), from = slot_of(source);
  std::call_once(table->made[to], [&] { table->sources[to] = new Sources(); });
  Sources& row = *table->sources[to];
  std::call_once(row.made[from], [&] {
    unstable::enable_peer_access(target, source);
    primary_context(target);
    check_driver(gpu::create(&row.stream[from]));
  });
  return row.stream[from];
}

// An event of CUDA device `device`, destroyed with its owner while that device's context is
// current. Waits queued on it keep their meaning, and the driver frees it once the work it was
// recorded after is done.
class Event {
 public:
  explicit Event(int32_t device) : device_(device) {
    primary_context(device);
    check_driver(gpu::create(&event_));
  }
  ~Event() {
    try {
      primary_context(device_);
    } catch (const std::exception&) {
    }
    (void)gpu::destroy(event_);
  }
  Event(const Event&) = delete;
  Event& operator=(const Event&) = delete;
  gpu::event get() const { return event_; }

 private:
  int32_t device_;
  gpu::event event_ = nullptr;
};

}  // namespace

Tensor copy_between_devices(const Tensor& source, int32_t target) {
  const int32_t from = source.get_device_index();
  TORCHLEAN_CHECK(source.is_cuda() && source.is_contiguous() && from != target,
                  "LibTorch: a copy between devices needs a contiguous tensor of another device");
  const auto copier = copy_stream(target, from);
  std::optional<Tensor> result;
  {
    // Allocated for the copy stream, which writes it, so the memory it is given is none that work
    // still queued on `target`'s current stream reads.
    const cuda_stream_guard on(copier, target);
    result = aten<"empty.memory_format">(
        {source.numel()},
        tensor_options{}.dtype(source.scalar_type()).device(Device(kCUDA, target)));
  }
  const size_t bytes = static_cast<size_t>(source.numel()) * source.element_size();
  if (bytes == 0) return *result;
  // Each stream handle is used while its device's context is current: the handle of a default
  // stream names the default stream of the current context.
  const cuda_guard on(from);
  const auto source_context = primary_context(from);
  const auto source_stream = static_cast<gpu::stream>(current_stream(from));
  const Event produced(from);
  check_driver(gpu::record(produced.get(), source_stream));
  void* target_stream = nullptr;
  {
    const cuda_guard there(target);
    const auto target_context = primary_context(target);
    target_stream = current_stream(target);
    // Both events are made before the copy is queued, so no allocation can fail after it.
    const Event copied(target);
    check_driver(gpu::wait(copier, produced.get()));
    check_driver(gpu::copy_peer(reinterpret_cast<gpu::address>(result->mutable_data_ptr()),
                                target_context,
                                reinterpret_cast<gpu::address>(source.data_ptr()),
                                source_context, bytes, copier));
    try {
      check_driver(gpu::record(copied.get(), copier));
      check_driver(gpu::wait(static_cast<gpu::stream>(target_stream), copied.get()));
      // The source's device waits for the copy too: a replay writes its own tensors in place at
      // each run (`replay.h`), so its next launch on that device must not change a source the copy
      // reads.
      primary_context(from);
      check_driver(gpu::wait(source_stream, copied.get()));
    } catch (...) {
      // A queued copy that cannot be ordered by its event is finished here, so no error returns
      // while the copy still reads the source or writes the result.
      primary_context(target);
      (void)gpu::stream_synchronize(copier);
      throw;
    }
  }
  primary_context(from);
  // The allocator gives the source's memory to no other work before the copy has read it, and
  // the result's to none before the work queued on `target`'s current stream until its release.
  unstable::record_stream(source.get(), copier, target);
  unstable::record_stream(result->get(), target_stream, target);
  return *result;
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

// The identity of device `index` (`gpu::identify`): its name and architecture and, in this order,
// its compute capability, multiprocessor count, core clock, memory clock, memory bus width, total
// memory and the release of the driver or runtime, as `TorchLean.LibTorch.deviceInfo` reads them.
// It reads the runtime by index and runs no torch operation (`torchlean::state_io`), so it is
// neutral to a replay region.
extern "C" LEAN_EXPORT lean_obj_res torchlean_libtorch_device_identity(uint32_t index) {
  TORCHLEAN_REPLAY_NEUTRAL;
  return state_io([&] {
    const int count = device_count();
    TORCHLEAN_CHECK(index < static_cast<uint32_t>(count), "LibTorch: CUDA device ", index,
                    " is outside the visible count ", count);
    gpu::identity identity;
    check_driver(gpu::identify(&identity, static_cast<int32_t>(index)));
    const uint64_t fields[] = {identity.capability,       identity.multiprocessors,
                               identity.clock_khz,        identity.memory_clock_khz,
                               identity.memory_bus_bits,  identity.total_bytes,
                               identity.release};
    lean_object* numbers = lean_mk_empty_array_with_capacity(lean_box(std::size(fields)));
    for (const uint64_t field : fields) numbers = lean_array_push(numbers, lean_box_uint64(field));
    lean_object* described = lean_alloc_ctor(0, 2, 0);
    lean_ctor_set(described, 0, lean_mk_string(identity.architecture.c_str()));
    lean_ctor_set(described, 1, numbers);
    lean_object* result = lean_alloc_ctor(0, 2, 0);
    lean_ctor_set(result, 0, lean_mk_string(identity.name.c_str()));
    lean_ctor_set(result, 1, described);
    return result;
  });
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
      const auto object = lean_array_get_core(arrays, i);
      TORCHLEAN_CHECK(lean_sarray_size(object) % width == 0, "kernel: invalid input byte extent");
      inputs.push_back(device_copy(host_words(object, scalar, "kernel: invalid input byte extent"),
                                   scalar));
    }
    KernelText kept;
    const auto result = run_source(lean_source(source, kept), inputs, scalar, count,
                                   format == 2 ? width : 1, true, std::nullopt, thread_lanes);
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
      const auto object = lean_array_get_core(objects, i);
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
    KernelText kept;
    auto output = run_source(lean_source(source, kept), inputs, scalar, count,
                             descriptor ? width : 1, !pointwise, std::nullopt, thread_lanes);
    return descriptor ? torchlean::encoded(std::move(output), descriptor, width)
                      : torchlean::box(std::move(output));
  });
}
