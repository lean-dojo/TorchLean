// Drives the exports of `downstream.cpp`, another library's, through the backend's replay ABI
// (README.md): regions of them replayed as CUDA graphs against the same calls run one by one, bit
// for bit, a guard that comes out otherwise than recorded, an export that is not marked replayable,
// the kernel cache of the reproducible product under the library's owner and the bridge's, regions
// whose captures make the bridge's module cache evict modules, on the capturing thread and on
// another one.
#include "torchlean_libtorch.h"

#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

extern "C" void lean_initialize_runtime_module();
extern "C" lean_obj_res torchlean_downstream_gate(b_lean_obj_arg x, b_lean_obj_arg w,
                                                  double scale);
extern "C" lean_obj_res torchlean_downstream_gate_unmarked(b_lean_obj_arg x, b_lean_obj_arg w,
                                                           double scale);
extern "C" uint8_t torchlean_downstream_nonfinite(b_lean_obj_arg x);
extern "C" lean_obj_res torchlean_downstream_source(b_lean_obj_arg key, b_lean_obj_arg generate);
extern "C" lean_obj_res torchlean_downstream_offset(b_lean_obj_arg x, uint32_t k);
extern "C" void torchlean_downstream_set_offset_hook(void (*hook)());

namespace {

int failures = 0;

void expect(bool ok, const char* what) {
  std::printf("%s: %s\n", what, ok ? "ok" : "FAILED");
  if (!ok) ++failures;
}

// A Lean object the check owns.
struct Object {
  lean_object* value;
  explicit Object(lean_object* object = nullptr) : value(object) {}
  ~Object() {
    if (value) lean_dec(value);
  }
  Object(const Object&) = delete;
  Object& operator=(const Object&) = delete;
  Object& operator=(lean_object* object) {
    if (value) lean_dec(value);
    value = object;
    return *this;
  }
  operator lean_object*() const { return value; }
};

// The value of an IO result; an error ends the check.
lean_object* take(lean_obj_res result, const char* what) {
  if (!lean_io_result_is_ok(result)) {
    lean_io_result_show_error(result);
    lean_dec(result);
    throw std::runtime_error(what);
  }
  lean_object* value = lean_io_result_get_value(result);
  lean_inc(value);
  lean_dec(result);
  return value;
}

void run(lean_obj_res result, const char* what) { lean_dec(take(result, what)); }

constexpr size_t n = 4096;

// A binary32 buffer of `f 0, …, f (n - 1)`.
template <typename F>
lean_object* upload(F f) {
  Object values(lean_alloc_sarray(sizeof(double), n, n));
  for (size_t i = 0; i < n; ++i) lean_float_array_cptr(values)[i] = f(static_cast<double>(i));
  return take(torchlean_cuda_buffer_of_float_array_io(values, 0), "upload");
}

// The words of a buffer's values.
std::vector<uint64_t> bits(b_lean_obj_arg buffer) {
  const Object values(take(torchlean_cuda_buffer_to_float_array_io(buffer), "download"));
  std::vector<uint64_t> words(n);
  std::memcpy(words.data(), lean_float_array_cptr(values), n * sizeof(double));
  return words;
}

// The input of step `step`; step 6's has an infinite entry.
lean_object* input(int step) {
  return upload([step](double i) {
    return step == 6 && i == 17 ? std::numeric_limits<double>::infinity()
                                : std::sin(i * 0.37 + step);
  });
}

// Two gates and whether the second's result has an entry that is not finite.
std::pair<lean_object*, bool> compute(b_lean_obj_arg x, b_lean_obj_arg w) {
  const Object y(torchlean_downstream_gate(x, w, 0.5));
  lean_object* z = torchlean_downstream_gate(y, w, -0.25);
  return {z, torchlean_downstream_nonfinite(z) != 0};
}

// The counts of `Replay.stats`, in its order: state, records, captures, replays, divergences,
// calls, values, outside, uploads, misses, checked.
std::vector<size_t> counts(b_lean_obj_arg replay) {
  const Object stats(take(torchlean_replay_stats(replay), "stats"));
  lean_object* array = lean_ctor_get(stats, 0);
  std::vector<size_t> result;
  for (size_t i = 0; i < lean_array_size(array); ++i) {
    result.push_back(lean_unbox(lean_array_get_core(array, i)));
  }
  result.resize(11);
  return result;
}

// Why the replay last did not replay, or empty.
std::string reason(b_lean_obj_arg replay) {
  const Object stats(take(torchlean_replay_stats(replay), "stats"));
  return lean_string_cstr(lean_ctor_get(stats, 1));
}

uint64_t launches() {
  const Object count(take(torchlean_replay_launches(), "launches"));
  return lean_unbox_uint64(count);
}

void marked(b_lean_obj_arg weight) {
  const Object replay(take(torchlean_replay_new(), "replay"));
  const uint64_t before = launches();
  bool agree = true, stands_but_six = true, six_missed = false;
  for (int step = 0; step < 10; ++step) {
    const Object x(input(step));
    const auto [eager, eager_flag] = compute(x, weight);
    const auto expected = bits(eager);
    lean_dec(eager);
    run(torchlean_replay_begin(replay), "begin");
    const auto [out, flag] = compute(x, weight);
    const bool stands = lean_unbox(Object(take(torchlean_replay_finish(replay), "finish"))) != 0;
    const Object result(out);
    if (step == 6) six_missed = !stands;
    else stands_but_six = stands_but_six && stands;
    if (stands) agree = agree && bits(result) == expected && flag == eager_flag;
  }
  const auto c = counts(replay);
  std::printf("replay: records %zu, captures %zu, replays %zu, divergences %zu, calls %zu, "
              "outside %zu, misses %zu, checked %zu; %llu launches\n",
              c[1], c[2], c[3], c[4], c[5], c[7], c[9], c[10],
              static_cast<unsigned long long>(launches() - before));
  expect(agree, "the regions that stand have the bits and the flag of the calls run one by one");
  expect(stands_but_six && six_missed,
         "only the region whose guard comes out otherwise than recorded does not stand");
  expect(c[3] >= 7 && c[4] == 0 && c[9] == 1 && c[10] >= 1 && launches() - before >= 7,
         "the downstream exports replay, a guard missed once, and the first replay is checked");
}

void unmarked(b_lean_obj_arg weight) {
  const Object replay(take(torchlean_replay_new(), "replay"));
  bool agree = true;
  for (int step = 0; step < 4; ++step) {
    const Object x(input(step));
    const Object eager(torchlean_downstream_gate_unmarked(x, weight, 0.5));
    run(torchlean_replay_begin(replay), "begin");
    const Object out(torchlean_downstream_gate_unmarked(x, weight, 0.5));
    lean_dec(take(torchlean_replay_finish(replay), "finish"));
    agree = agree && bits(out) == bits(eager);
  }
  const auto c = counts(replay);
  const auto why = reason(replay);
  std::printf("unmarked: replays %zu; %s\n", c[3], why.c_str());
  expect(agree && c[3] == 0 && !why.empty(),
         "an export not marked replayable runs eagerly in a region, and the replay says why");
}

// The kernels the closures of `generator` have generated.
int generated = 0;

// A `TorchLean.Kernel.Matmul.Launch` of the text `text`, one thread and no inputs, counted.
lean_obj_res generate(lean_obj_arg text, lean_obj_arg) {
  ++generated;
  lean_object* launch = lean_alloc_ctor(0, 2, 3 * sizeof(uint64_t));
  lean_ctor_set(launch, 0, text);
  lean_ctor_set(launch, 1, lean_mk_empty_array());
  for (unsigned i = 0; i < 3; ++i)
    lean_ctor_set_uint64(launch, 2 * sizeof(void*) + i * sizeof(uint64_t), 1);
  return launch;
}

// A Lean `Unit → TorchLean.Kernel.Matmul.Launch` that generates `text`.
lean_object* generator(const std::string& text) {
  lean_object* closure = lean_alloc_closure(reinterpret_cast<void*>(generate), 2, 1);
  lean_closure_set(closure, 0, lean_mk_string_from_bytes(text.data(), text.size()));
  return closure;
}

// The cache of the reproducible product's kernels under the library's owner and the bridge's
// (`torchlean`, whose entry the check makes itself, as the bridge's products make theirs), with a
// key of the bridge's form: each owner's kernel is generated once and kept apart from the other's,
// and an owner and a key split at another space name another entry, as do two keys that differ
// after a U+0000, whose texts keep their bytes after one.
void sources() {
  const std::string key = "batched tiled 4 4 6 1 8 8 8 0 0";
  const Object name(lean_mk_string(key.c_str()));
  const Object own(generator("downstream kernel")), bridge(generator("bridge kernel"));
  const int before = generated;
  const auto text = [](lean_obj_res string) {
    const Object value(string);
    return torchlean::string_of(value);
  };
  const auto first = text(torchlean_downstream_source(name, own));
  const auto theirs = *torchlean::matmul_source("torchlean", key, bridge).kernel.text;
  // Kept: neither generator runs again, so the other's would show.
  const auto again = text(torchlean_downstream_source(name, bridge));
  const auto theirs_again = *torchlean::matmul_source("torchlean", key, own).kernel.text;
  const bool apart = first == "downstream kernel" && again == first &&
                     theirs == "bridge kernel" && theirs_again == theirs && generated == before + 2;
  const Object x(generator("x")), y(generator("y"));
  const auto split = *torchlean::matmul_source("a b", "c", x).kernel.text;
  const auto other = *torchlean::matmul_source("a", "b c", y).kernel.text;
  const bool split_apart = split == "x" && other == "y" && generated == before + 4;
  const std::string zero_key("batched tiled\0a", 15), zero_other("batched tiled\0b", 15);
  const std::string zero_text("first\0kernel", 12);
  const Object at(lean_mk_string_from_bytes(zero_key.data(), zero_key.size()));
  const Object past(lean_mk_string_from_bytes(zero_other.data(), zero_other.size()));
  const Object z(generator(zero_text)), w(generator("second kernel"));
  const auto at_text = text(torchlean_downstream_source(at, z));
  const auto past_text = text(torchlean_downstream_source(past, w));
  std::printf("sources: %s, %s, %s, %s; %s, %s; %zu and %zu bytes; %d generated\n", first.c_str(),
              theirs.c_str(), again.c_str(), theirs_again.c_str(), split.c_str(), other.c_str(),
              at_text.size(), past_text.size(), generated - before);
  expect(apart, "the library's kernel and the bridge's under one key are generated once each, "
                "and kept apart");
  expect(split_apart, "an owner and a key split at another space name another entry");
  expect(at_text == zero_text && past_text == "second kernel" && generated == before + 6,
         "two keys that differ after a U+0000 name two entries, whose texts keep their bytes");
}

// A chain of `calls` offsets of `x`, by `0, 1, …, calls - 1`.
lean_object* chain(b_lean_obj_arg x, int calls) {
  Object y(torchlean_downstream_offset(x, 0));
  for (int k = 1; k < calls; ++k) y = torchlean_downstream_offset(y, k);
  lean_object* result = y.value;
  y.value = nullptr;
  return result;
}

// The words of that chain's result, its binary32 additions done in turn on the host, from the
// words of `x`.
std::vector<uint64_t> chained(const std::vector<uint64_t>& x, int calls) {
  std::vector<uint64_t> words(x.size());
  for (size_t i = 0; i < x.size(); ++i) {
    auto value = static_cast<float>(std::bit_cast<double>(x[i]));
    for (int k = 0; k < calls; ++k) value = value + static_cast<float>(k);
    words[i] = std::bit_cast<uint64_t>(static_cast<double>(value));
  }
  return words;
}

// Three regions of a chain of `calls` offsets, on a new input each time, with `hook` called first
// by each offset that runs: whether they have the bits of the chain computed on the host and are
// captured once and replayed twice.
void chains(const char* what, int calls, void (*hook)()) {
  const Object replay(take(torchlean_replay_new(), "replay"));
  torchlean_downstream_set_offset_hook(hook);
  bool agree = true;
  for (int step = 0; step < 3; ++step) {
    const Object x(input(step));
    const auto expected = chained(bits(x), calls);
    run(torchlean_replay_begin(replay), "begin");
    const Object out(chain(x, calls));
    const bool stands = lean_unbox(Object(take(torchlean_replay_finish(replay), "finish"))) != 0;
    agree = agree && stands && bits(out) == expected;
  }
  torchlean_downstream_set_offset_hook(nullptr);
  const auto c = counts(replay);
  const auto why = reason(replay);
  std::printf("%s: records %zu, captures %zu, replays %zu, divergences %zu%s%s\n", what, c[1], c[2],
              c[3], c[4], why.empty() ? "" : "; ", why.c_str());
  expect(agree, "the regions have the bits of their chain computed on the host");
  expect(c[1] == 1 && c[2] == 1 && c[3] == 2 && c[4] == 0, "they are captured once and replay");
}

// The offsets the hook has seen, the one during which it compiles kernels on another thread, and
// whether that thread compiled them.
int hook_calls = 0, compile_on = 0;
bool compiled = false;

// Compiles eight kernels new to the bridge's module cache on another thread, which evicts as many
// modules once the cache is full, and waits for it.
void compile_elsewhere() {
  std::thread([] {
    try {
      for (int k = 0; k < 8; ++k) {
        const std::string source = "// elsewhere " + std::to_string(k) +
                                   "\nextern \"C\" __global__ void torchlean_kernel() {}\n";
        torchlean::run_kernel(source, {}, torchlean::kFloat, 0);
      }
      compiled = true;
    } catch (const std::exception& error) {
      std::fprintf(stderr, "compiling on another thread: %s\n", error.what());
    }
  }).join();
}

void hook() {
  if (++hook_calls == compile_on) compile_elsewhere();
}

// A region of more kernels than the bridge's module cache keeps (1024), each offset a kernel of
// its own: its capture compiles them again, evicting modules on the capturing thread while its
// stream captures. Then, with the cache full, a region of one offset whose capture waits while
// another thread compiles kernels: the cache evicts modules on that thread while a stream of the
// device captures. Neither capture fails, and the evicted modules unload once it has ended.
void evictions() {
  chains("1100 kernels", 1100, nullptr);
  // The first offset runs as the replay records, the second as it captures.
  hook_calls = 0;
  compile_on = 2;
  chains("one kernel, eight compiled elsewhere", 1, hook);
  expect(compiled && hook_calls >= 2, "the other thread compiled its kernels during the capture");
}

}  // namespace

int main() {
  try {
    lean_initialize_runtime_module();
    run(torchlean_replay_set_check(1), "set_check");
    const Object weight(upload([](double i) { return (i - 2000) * 0.0005; }));
    marked(weight);
    unmarked(weight);
    sources();
    evictions();
  } catch (const std::exception& error) {
    std::fprintf(stderr, "FAIL: %s\n", error.what());
    return 1;
  }
  std::printf(failures == 0 ? "PASS\n" : "FAIL: %d checks\n", failures);
  return failures == 0 ? 0 : 1;
}
