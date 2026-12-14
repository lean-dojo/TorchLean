// No CUDA code: this executable calls the production C ABI and upstream ATen.
// Build it against the torch package or SDK it runs with. README.md gives the Lean reference input.
#include "../../torchlean_libtorch.h"

#include <ATen/ATen.h>
#include <ATen/core/grad_mode.h>
#include <ATen/record_function.h>
#include <torch/csrc/inductor/aoti_torch/utils.h>
#include <torch/version.h>

#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstring>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__x86_64__) || defined(__i386__)
#include <xmmintrin.h>
#endif

extern "C" void lean_initialize_runtime_module();
extern "C" lean_obj_res torchlean_libtorch_get_setting(uint32_t);
extern "C" lean_obj_res torchlean_libtorch_set_setting(uint32_t, uint32_t);
extern "C" lean_obj_res torchlean_libtorch_get_memory_fraction(void);
extern "C" uint32_t torchlean_cuda_buffer_size(b_lean_obj_arg);
extern "C" lean_obj_res torchlean_cuda_buffer_copy(b_lean_obj_arg);
extern "C" lean_obj_res torchlean_cuda_buffer_duplicate(b_lean_obj_arg);

#define DECLARE_UNARY(name) \
  extern "C" lean_obj_res torchlean_cuda_buffer_##name(b_lean_obj_arg);
#define DECLARE_BINARY(name) \
  extern "C" lean_obj_res torchlean_cuda_buffer_##name(b_lean_obj_arg, b_lean_obj_arg);
DECLARE_UNARY(abs)
DECLARE_UNARY(sqrt_clamp_negative)
DECLARE_UNARY(exp)
DECLARE_UNARY(sin)
DECLARE_UNARY(cos)
DECLARE_UNARY(log)
DECLARE_UNARY(inv)
DECLARE_UNARY(neg)
DECLARE_UNARY(relu)
DECLARE_UNARY(sigmoid)
DECLARE_UNARY(tanh)
DECLARE_UNARY(gelu)
DECLARE_UNARY(silu)
DECLARE_UNARY(reduce_sum)
DECLARE_UNARY(reduce_mean)
DECLARE_BINARY(max)
DECLARE_BINARY(min)
DECLARE_BINARY(fmax)
DECLARE_BINARY(fmin)
DECLARE_BINARY(pow)
DECLARE_BINARY(lt)
DECLARE_BINARY(le)
DECLARE_BINARY(gt)
DECLARE_BINARY(ge)
DECLARE_BINARY(div)
DECLARE_BINARY(add)
DECLARE_BINARY(sub)
DECLARE_BINARY(mul)
DECLARE_BINARY(abs_bwd)
DECLARE_BINARY(sqrt_clamp_negative_bwd)
DECLARE_BINARY(relu_bwd)
DECLARE_BINARY(sigmoid_bwd)
DECLARE_BINARY(tanh_bwd)
DECLARE_BINARY(gelu_bwd)
DECLARE_BINARY(silu_bwd)
#undef DECLARE_BINARY
#undef DECLARE_UNARY
extern "C" lean_obj_res torchlean_cuda_buffer_scale(b_lean_obj_arg, double);
extern "C" lean_obj_res torchlean_cuda_buffer_axpy(b_lean_obj_arg, b_lean_obj_arg, double);
extern "C" lean_obj_res torchlean_cuda_buffer_mean_update(b_lean_obj_arg, b_lean_obj_arg, double);
extern "C" lean_obj_res torchlean_cuda_buffer_scaled_prod_exp(
    b_lean_obj_arg, b_lean_obj_arg, double);
extern "C" lean_obj_res torchlean_cuda_buffer_huber_terms(
    b_lean_obj_arg, b_lean_obj_arg, double);
extern "C" lean_obj_res torchlean_cuda_buffer_huber_slope(b_lean_obj_arg, double);
extern "C" lean_obj_res torchlean_cuda_buffer_mean_updates(b_lean_obj_arg, b_lean_obj_arg, double);
extern "C" lean_obj_res torchlean_cuda_buffer_clamp(b_lean_obj_arg, double, double);
extern "C" lean_obj_res torchlean_cuda_buffer_clamp_bwd(
    b_lean_obj_arg, b_lean_obj_arg, double, double);
extern "C" lean_obj_res torchlean_cuda_buffer_max_bwd(
    b_lean_obj_arg, b_lean_obj_arg, b_lean_obj_arg, uint32_t);
extern "C" lean_obj_res torchlean_cuda_buffer_min_bwd(
    b_lean_obj_arg, b_lean_obj_arg, b_lean_obj_arg, uint32_t);
extern "C" lean_obj_res torchlean_cuda_buffer_adam_step(
    b_lean_obj_arg, b_lean_obj_arg, b_lean_obj_arg, b_lean_obj_arg,
    double, double, double, double, double, double, double, b_lean_obj_arg, double);
extern "C" lean_obj_res torchlean_host_axpy(b_lean_obj_arg, b_lean_obj_arg, uint8_t, double);
extern "C" lean_obj_res torchlean_host_adam_step(
    b_lean_obj_arg, b_lean_obj_arg, b_lean_obj_arg, b_lean_obj_arg, uint8_t,
    double, double, double, double, double, double, double, b_lean_obj_arg, double);
extern "C" lean_obj_res torchlean_cuda_buffer_reduce_sum_axis(
    b_lean_obj_arg, b_lean_obj_arg, uint32_t);
extern "C" lean_obj_res torchlean_cuda_buffer_scatter_add_outer(
    b_lean_obj_arg, b_lean_obj_arg, uint32_t, b_lean_obj_arg, b_lean_obj_arg);
extern "C" lean_obj_res torchlean_cuda_buffer_gather_outer(
    b_lean_obj_arg, uint32_t, b_lean_obj_arg, b_lean_obj_arg);

namespace {

void check(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}

float from_bits(uint32_t bits) {
  float value;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

uint32_t to_bits(float value) {
  uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

bool is_nan(uint32_t bits) {
  return (bits & 0x7f800000u) == 0x7f800000u && (bits & 0x007fffffu) != 0;
}

std::string hex(uint32_t bits) {
  std::ostringstream out;
  out << "0x" << std::hex << std::setfill('0') << std::setw(8) << bits;
  return out.str();
}

size_t comparisons = 0;
size_t nan_payload_differences = 0;

void equal_bits(uint32_t actual, uint32_t expected, const std::string& label) {
  ++comparisons;
  if (actual == expected) return;
  // This is exactly EqUpToNaN: never use a tolerance for finite values or signed zeros.
  if (is_nan(actual) && is_nan(expected)) {
    ++nan_payload_differences;
    return;
  }
  throw std::runtime_error(label + ": got " + hex(actual) + ", expected " + hex(expected));
}

at::Tensor on_device(const std::vector<uint32_t>& bits) {
  auto cpu = at::empty({static_cast<int64_t>(bits.size())},
                       at::TensorOptions().dtype(at::kFloat).device(at::kCPU));
  if (!bits.empty()) std::memcpy(cpu.data_ptr<float>(), bits.data(), bits.size() * sizeof(float));
  return cpu.to(at::kCUDA);
}

std::vector<uint32_t> tensor_bits(const at::Tensor& value) {
  check(value.scalar_type() == at::kFloat, "result is not float32");
  const auto cpu = value.to(at::kCPU).contiguous();
  std::vector<uint32_t> bits(cpu.numel());
  if (!bits.empty()) std::memcpy(bits.data(), cpu.data_ptr<float>(), bits.size() * sizeof(float));
  return bits;
}

void equal_tensor(const at::Tensor& value, const std::vector<uint32_t>& expected,
                  const std::string& label) {
  const auto actual = tensor_bits(value);
  check(actual.size() == expected.size(), label + ": wrong length");
  for (size_t i = 0; i < actual.size(); ++i)
    equal_bits(actual[i], expected[i], label + "[" + std::to_string(i) + "]");
}

// The harness computes with ATen and the bridge with the Stable ABI. A tensor crosses between
// them as an `AtenTensorHandle`, which both read as the same `at::Tensor`. The bridge cannot read
// whether a tensor requires gradients, so `buffer_of` refuses one that does.
lean_object* buffer_of(const at::Tensor& tensor) {
  check(!tensor.requires_grad(), "a buffer's tensor must not require gradients");
  return torchlean_cuda_buffer_of_handle(
      torch::aot_inductor::new_tensor_handle(at::Tensor(tensor)));
}

const at::Tensor& tensor_of(b_lean_obj_arg object) {
  return *torch::aot_inductor::tensor_handle_to_tensor_pointer(
      torchlean_cuda_buffer_handle(object));
}

struct Object {
  lean_object* value;
  explicit Object(lean_object* object) : value(object) {}
  explicit Object(const at::Tensor& tensor) : value(buffer_of(tensor)) {}
  ~Object() { lean_dec(value); }
  Object(const Object&) = delete;
  Object& operator=(const Object&) = delete;
  operator lean_object*() const { return value; }
  const at::Tensor& tensor() const { return tensor_of(value); }
};

void activation_regressions() {
  // These weighted tails fit even though the local derivative does not. A wider host
  // expression checks the production ABI independently of its range-repair implementation.
  for (const auto dtype : {at::kFloat, at::kDouble}) {
    const auto options = at::TensorOptions().device(at::kCUDA).dtype(dtype);
    const double epsilon = dtype == at::kFloat ? std::numeric_limits<float>::epsilon()
                                              : std::numeric_limits<double>::epsilon();
    for (const bool tanh : {false, true}) {
      const double input = dtype == at::kFloat ? (tanh ? 60 : 120) : (tanh ? 400 : 800);
      const double seed = dtype == at::kFloat ? 1e30 : 1e200;
      for (const double input_sign : {-1., 1.}) {
        for (const double seed_sign : {-1., 1.}) {
          const Object x(at::full({1}, input_sign * input, options));
          const Object g(at::full({1}, seed_sign * seed, options));
          const Object result(tanh ? torchlean_cuda_buffer_tanh_bwd(x, g)
                                   : torchlean_cuda_buffer_sigmoid_bwd(x, g));
          const long double upstream = g.tensor().item<double>();
          const long double z = std::exp(-static_cast<long double>(input));
          const long double expected = tanh
              ? upstream / std::pow(std::cosh(static_cast<long double>(input)), 2)
              : upstream * z / ((1 + z) * (1 + z));
          const double actual = result.tensor().item<double>();
          check(std::isfinite(actual) && actual != 0 &&
                std::abs(actual - expected) <= 8 * epsilon * std::abs(expected),
                "activation weighted tail lost before applying the incoming gradient");
        }
      }
    }
  }
}

// GELU and SiLU take the formulas of `Activation.geluTanh`, `silu` and their slopes at every
// input. The values are `+inf` at `+inf` and the NaN of `inf * 0` at `-inf`. GELU's slope drops its
// second term where `Numeric.tanhDeriv` is zero, so it is `1` at `+inf` and `+0` at `-inf` times
// the gradient; SiLU's slope is the NaN of `inf * 0` at both infinities. A NaN stays a NaN, and
// both zeros keep the staged formulas' exact values.
void activation_limit_regressions() {
  const Object x(on_device({0xff800000, 0xff800000, 0x7f800000, 0x7fc00000, 0x00000000,
                            0x80000000}));
  const Object g(on_device({0x3f800000, 0xbf800000, 0xbf800000, 0x3f800000, 0x3f800000,
                            0x3f800000}));
  const std::vector<uint32_t> value{0x7fc00000, 0x7fc00000, 0x7f800000, 0x7fc00000, 0x00000000,
                                    0x80000000};
  const std::vector<uint32_t> gelu_slope{0x00000000, 0x80000000, 0xbf800000, 0x7fc00000,
                                         0x3f000000, 0x3f000000};
  const std::vector<uint32_t> silu_slope{0x7fc00000, 0x7fc00000, 0x7fc00000, 0x7fc00000,
                                         0x3f000000, 0x3f000000};
  const Object gelu(torchlean_cuda_buffer_gelu(x));
  equal_tensor(gelu.tensor(), value, "gelu at the infinities");
  const Object silu(torchlean_cuda_buffer_silu(x));
  equal_tensor(silu.tensor(), value, "silu at the infinities");
  const Object gelu_bwd(torchlean_cuda_buffer_gelu_bwd(x, g));
  equal_tensor(gelu_bwd.tensor(), gelu_slope, "gelu VJP at the infinities");
  const Object silu_bwd(torchlean_cuda_buffer_silu_bwd(x, g));
  equal_tensor(silu_bwd.tensor(), silu_slope, "silu VJP at the infinities");
}

// Setting IDs of the LibTorch control ABI, shared with `LibTorch.Controls`.
constexpr uint32_t kDeterministic = 2;
constexpr uint32_t kCuDNNBenchmark = 3;

uint32_t get_setting(uint32_t setting) {
  const Object result(torchlean_libtorch_get_setting(setting));
  check(lean_io_result_is_ok(result), "LibTorch setting read failed: " +
                                    std::to_string(setting));
  const auto value = lean_unbox_uint32(lean_ctor_get(result, 0));
  check(value <= 1, "LibTorch setting returned an invalid boolean");
  return value;
}

void set_setting(uint32_t setting, uint32_t value) {
  const Object result(torchlean_libtorch_set_setting(setting, value));
  check(lean_io_result_is_ok(result), "LibTorch setting request failed: " +
                                    std::to_string(setting) + "=" + std::to_string(value));
  check(get_setting(setting) == value, "LibTorch setting readback disagrees with request");
}

bool read_setting_ok(uint32_t setting) {
  const Object result(torchlean_libtorch_get_setting(setting));
  return lean_io_result_is_ok(result);
}

void control_getter_regressions() {
  const auto deterministic = get_setting(kDeterministic);
  // The settings are the IDs below a count. The count is read from the backend, so a new
  // setting moves the first unknown ID with it.
  uint32_t count = 0;
  while (count < 1024 && read_setting_ok(count)) {
    (void)get_setting(count);
    ++count;
  }
  check(count > kCuDNNBenchmark && count < 1024, "LibTorch settings are not the IDs below a count");
  check(!read_setting_ok(count), "unknown LibTorch setting must return an IO error");
  check(!read_setting_ok(std::numeric_limits<uint32_t>::max()), "the largest setting ID must return an IO error");
  check(get_setting(kDeterministic) == deterministic,
        "failed LibTorch setting read changed determinism");
  const Object memory_fraction(torchlean_libtorch_get_memory_fraction());
  check(lean_io_result_is_ok(memory_fraction), "LibTorch memory fraction read failed");
  const auto fraction = lean_unbox_float(lean_ctor_get(memory_fraction, 0));
  check(std::isfinite(fraction) && fraction >= 0.0 && fraction <= 1.0,
        "LibTorch memory fraction returned an invalid Float");
}

void external_buffer_class_regression() {
  auto* other_class = lean_register_external_class(
      [](void*) {}, [](void*, b_lean_obj_arg) {});
  // A valid Lean external object can hold unrelated native data. Never read it
  // as an at::Tensor merely because the Lean object has the external tag.
  const Object other(lean_alloc_external(other_class, nullptr));
  bool rejected = false;
  try {
    // The bridge exports only its entry points, and `handle` unboxes before anything else.
    (void)torchlean_cuda_buffer_handle(other);
  } catch (const std::exception& error) {
    rejected = std::string(error.what()).find("not a tensor buffer") != std::string::npos;
  }
  check(rejected, "foreign external object must be rejected before reading its payload");
}

// Volatile materializes each binary32 stage independently; CMake forbids contraction/fast math.
float rounded_mul(float a, float b) { volatile float r = a * b; return r; }
float rounded_add(float a, float b) { volatile float r = a + b; return r; }
float rounded_div(float a, float b) { volatile float r = a / b; return r; }
float rounded_sqrt(float a) { volatile float r = std::sqrt(a); return r; }

struct FmaCase {
  uint32_t x, y, z, expected;
  const char* label;
};

void fused_discriminators() {
  const std::vector<FmaCase> cases{
      {0x3f800001, 0x3f800001, 0xbf800002, 0x28800000, "cancellation: 2^-46"},
      // The product is halfway between 0x3fc00001 and 0x3fc00002. Subtracting 2^-80
      // puts the exact sum just below halfway; binary64 addition loses that perturbation.
      {0x3f800001, 0x3fc00000, 0x97800000, 0x3fc00001, "binary64 double rounding"},
      {0x7f7fffff, 0x40000000, 0xff7fffff, 0x7f7fffff, "overflow cancellation"},
      {0x00800000, 0x3f000000, 0x00000000, 0x00400000, "subnormal result"},
      {0x00000001, 0x3f000000, 0x00000000, 0x00000000, "underflow tie"},
      {0x80000000, 0x3f800000, 0x80000000, 0x80000000, "two negative zeros"},
      {0x80000000, 0x3f800000, 0x00000000, 0x00000000, "opposite zeros"},
      {0x00000000, 0x7f800000, 0x3f800000, 0x7fc00000, "zero times infinity"},
      {0x7fc00123, 0x00000000, 0x3f800000, 0x7fc00000, "NaN times zero"},
      {0x3f800000, 0x3f800000, 0x7fc00123, 0x7fc00000, "NaN addend"},
  };
  std::vector<uint32_t> xs, ys, zs, expected;
  for (const auto& c : cases) {
    xs.push_back(c.x); ys.push_back(c.y); zs.push_back(c.z); expected.push_back(c.expected);
    equal_bits(to_bits(std::fma(from_bits(c.x), from_bits(c.y), from_bits(c.z))),
               c.expected, std::string("host FMA: ") + c.label);
    const Object a(on_device({c.z})), b(on_device({c.y}));
    const Object actual(torchlean_cuda_buffer_axpy(a, b, static_cast<double>(from_bits(c.x))));
    equal_tensor(actual.tensor(), {c.expected}, std::string("C ABI AXPY: ") + c.label);
    const auto coefficient = at::scalar_tensor(
        from_bits(c.x), at::TensorOptions().dtype(at::kFloat).device(at::kCPU));
    equal_tensor(at::addcmul(a.tensor(), b.tensor(), coefficient, 1.0f),
                 {c.expected}, std::string("CPU scalar tensor2: ") + c.label);
    equal_tensor(at::addcmul(a.tensor(), b.tensor(), coefficient.to(at::kCUDA), 1.0f),
                 {c.expected}, std::string("CUDA scalar tensor2: ") + c.label);
  }
  const auto x = on_device(xs), y = on_device(ys), z = on_device(zs);
  equal_tensor(at::addcmul(z, x, y, 1.0f), expected, "CUDA tensor FMA");
  // Negative controls demonstrate that the fixtures reject these plausible replacements.
  equal_tensor(at::add(at::mul(x, y), z).slice(0, 0, 1), {0}, "split negative control");
  const auto widened = at::add(at::mul(x.to(at::kDouble), y.to(at::kDouble)),
                               z.to(at::kDouble)).to(at::kFloat);
  equal_tensor(widened.slice(0, 1, 2), {0x3fc00002}, "binary64 negative control");

  // The C ABI first rounds its double coefficient to float32, even at a halfway value.
  const Object zero(on_device({0})), one(on_device({0x3f800000}));
  const Object rounded(torchlean_cuda_buffer_axpy(zero, one, 1.0 + 0x1p-24));
  equal_tensor(rounded.tensor(), {0x3f800000}, "AXPY scalar rounds to float32");
}

// The sub and div pullbacks to the second operand negate with the neg kernel, as the CPU rules
// negate with Tensor.neg: neg gives -0 at +0 and +0 at -0, where the composed 0 - g gives +0 at
// both. The mse target pullback scales by -1, which also gives -0 at +0.
void negation_regressions() {
  const Object g(on_device({0x00000000, 0x80000000, 0x3f800000, 0xff800000, 0x7fc00000}));
  const Object zeros(on_device({0, 0, 0, 0, 0}));
  const Object negated(torchlean_cuda_buffer_neg(g));
  const Object difference(torchlean_cuda_buffer_sub(zeros, g));
  const Object scaled(torchlean_cuda_buffer_scale(g, -1.0));
  equal_tensor(negated.tensor(), {0x80000000, 0x00000000, 0xbf800000, 0x7f800000, 0x7fc00000},
               "neg at +0, -0, 1, -inf and a NaN");
  equal_tensor(difference.tensor(), {0x00000000, 0x00000000, 0xbf800000, 0x7f800000, 0x7fc00000},
               "0 - g negative control");
  equal_tensor(scaled.tensor(), {0x80000000, 0x00000000, 0xbf800000, 0x7f800000, 0x7fc00000},
               "scale by -1");
}

// The max and min pullbacks select as the CPU rules: the strict winner receives g bit for bit, the
// strict loser +0 at every g (+inf, -inf, a NaN, -1, -0, the largest finite), and a tie, opposite
// zeros or a NaN operand half of g each (+0 from the smallest subnormal by ties to even).
void selection_regressions() {
  const std::vector<uint32_t> greater{0x40000000, 0x40000000, 0x40000000, 0x40000000, 0x40000000,
                                      0x40000000, 0x3f800000, 0x80000000, 0x7fc00000, 0x3f800000,
                                      0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000};
  const std::vector<uint32_t> less{0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000,
                                   0x3f800000, 0x3f800000, 0x00000000, 0x3f800000, 0x7fc00000,
                                   0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000};
  const std::vector<uint32_t> seed{0x7f800000, 0xff800000, 0x7fc00123, 0xbf800000, 0x80000000,
                                   0x7f7fffff, 0x40400000, 0xc0c00000, 0x40c00000, 0x40c00000,
                                   0x00000001, 0x00000003, 0x7f7fffff, 0x7f800000};
  std::vector<uint32_t> winner(seed.begin(), seed.begin() + 6), loser(6, 0x00000000);
  const std::vector<uint32_t> tie{0x3fc00000, 0xc0400000, 0x40400000, 0x40400000,
                                  0x00000000, 0x00000002, 0x7effffff, 0x7f800000};
  winner.insert(winner.end(), tie.begin(), tie.end());
  loser.insert(loser.end(), tie.begin(), tie.end());
  const Object a(on_device(greater)), b(on_device(less)), g(on_device(seed));
  const Object maximum(torchlean_cuda_buffer_max_bwd(a, b, g, 3));
  const Object minimum(torchlean_cuda_buffer_min_bwd(a, b, g, 3));
  equal_tensor(tensor_of(lean_ctor_get(maximum, 0)), winner, "max_bwd winner");
  equal_tensor(tensor_of(lean_ctor_get(maximum, 1)), loser, "max_bwd loser");
  equal_tensor(tensor_of(lean_ctor_get(minimum, 0)), loser, "min_bwd loser");
  equal_tensor(tensor_of(lean_ctor_get(minimum, 1)), winner, "min_bwd winner");
}

using AdamScalars = std::array<double, 9>;

std::array<float, 3> adam_oracle(float p, float g, float m0, float v0, const AdamScalars& s) {
  const float b1 = static_cast<float>(s[0]), omb1 = static_cast<float>(s[1]);
  const float b2 = static_cast<float>(s[2]), omb2 = static_cast<float>(s[3]);
  const float c1 = static_cast<float>(1.0 / s[4]), c2 = static_cast<float>(1.0 / s[5]);
  const float eps = static_cast<float>(s[6]), decay = static_cast<float>(s[7]);
  const float update = static_cast<float>(s[8]);
  const float m = std::fma(omb1, g, rounded_mul(m0, b1));
  const float g2 = rounded_mul(g, g);
  const float v = std::isfinite(g2) ? std::fma(omb2, g2, rounded_mul(v0, b2))
      : rounded_add(rounded_mul(v0, b2), rounded_mul(rounded_mul(g, omb2), g));
  const float d1 = static_cast<float>(s[4]), d2 = static_cast<float>(s[5]);
  const float m_hat = std::isfinite(c1) ? rounded_mul(m, c1) : rounded_div(m, d1);
  const float v_hat = std::isfinite(c2) ? rounded_mul(v, c2) : rounded_div(v, d2);
  const float root = std::isfinite(v_hat) || !(d2 > 0) ? rounded_sqrt(v_hat)
      : rounded_div(rounded_sqrt(v), rounded_sqrt(d2));
  const float denom = rounded_add(root, eps);
  const float normalized = rounded_div(m_hat, denom);
  const float decayed = std::fma(decay, p, p);
  float next = std::fma(update, normalized, decayed);
  if (std::isfinite(update) && std::isfinite(m_hat) && std::isfinite(denom) &&
      denom != 0 && std::isfinite(decayed) &&
      (!std::isfinite(normalized) || (m_hat != 0 &&
        std::abs(normalized) < std::numeric_limits<float>::min()))) {
    if (update == 0) {
      next = rounded_add(decayed, rounded_div(rounded_mul(m_hat, update), denom));
    } else {
      int me = 0, de = 0, se = 0;
      const float mf = std::frexp(m_hat, &me), df = std::frexp(denom, &de);
      const float sf = std::frexp(update, &se);
      const float fraction = rounded_mul(rounded_div(mf, df), sf);
      const int exponent = me - de + se;
      const float scaled = std::ldexp(decayed, -exponent);
      next = std::isfinite(scaled)
          ? std::ldexp(rounded_add(scaled, fraction), exponent) : decayed;
    }
  }
  return {next, m, v};
}

lean_obj_res adam(const Object& p, const Object& g, const Object& m, const Object& v,
                  const AdamScalars& s) {
  // The fixtures and their oracle std::fma(decay, p, p) take the decay step, zero included.
  lean_object* decay = lean_alloc_ctor(1, 1, 0);
  lean_ctor_set(decay, 0, lean_box_float(s[7]));
  const Object owned(decay);
  return torchlean_cuda_buffer_adam_step(
      p, g, m, v, s[0], s[1], s[2], s[3], s[4], s[5], s[6], owned, s[8]);
}

std::array<lean_object*, 3> triple_fields(lean_object* result) {
  const auto tail = lean_ctor_get(result, 1);
  return {lean_ctor_get(result, 0), lean_ctor_get(tail, 0), lean_ctor_get(tail, 1)};
}

void adam_fixture(const std::string& label, const std::array<uint32_t, 4>& input,
                  const AdamScalars& scalars, const std::array<uint32_t, 3>& expected) {
  const Object p(on_device({input[0]})), g(on_device({input[1]}));
  const Object m(on_device({input[2]})), v(on_device({input[3]}));
  const Object result(adam(p, g, m, v, scalars));
  const auto fields = triple_fields(result);
  const auto oracle = adam_oracle(from_bits(input[0]), from_bits(input[1]),
                                  from_bits(input[2]), from_bits(input[3]), scalars);
  for (size_t i = 0; i < 3; ++i) {
    equal_bits(to_bits(oracle[i]), expected[i], label + " independent fixture/oracle");
    equal_tensor(tensor_of(fields[i]), {expected[i]},
                 label + " output " + std::to_string(i));
  }
}

void adam_regressions() {
  const double t = static_cast<double>(from_bits(0x3f800001));
  const double s = static_cast<double>(from_bits(0x3f800002));
  // Both moment residuals vanish if either explicit FMA is replaced by mul then add.
  adam_fixture("moment FMA residuals", {0, 0x3f800001, 0xbf800002, 0xbf800004},
               {1, t, 1, s, 1, 1, 0, 0, 0}, {0, 0x28800000, 0x29800000});
  adam_fixture("parameter update FMA", {0xbf800002, 0, 0x3f800001, 0x3f800000},
               {1, 0, 1, 0, 1, 1, 0, 0, t}, {0x28800000, 0x3f800001, 0x3f800000});
  // (1+2^-23)*(-1+2^-23) + (1+2^-23) = 2^-23 + 2^-46.
  adam_fixture("decay FMA", {0x3f800001, 0, 0, 0x3f800000},
               {1, 0, 1, 0, 1, 1, 0, from_bits(0xbf7ffffe), 0},
               {0x34000001, 0, 0x3f800000});
  // The initial multiplications are rounded BEFORE the moment FMAs.
  adam_fixture("first moment multiplication boundary", {0, 0xbf800000, 0x3f800001, 0x3f800000},
               {t, s, 1, 0, 1, 1, 0, 0, 0}, {0, 0, 0x3f800000});
  adam_fixture("second moment multiplication boundary", {0, 0x3f800000, 0, 0x3f800001},
               {1, 0, t, -s, 1, 1, 1, 0, 0}, {0, 0, 0});
  // Squaring the gradient must be a separate rounded stage too.
  adam_fixture("gradient square boundary", {0, 0x3f800001, 0, 0xbf800002},
               {1, 0, 1, 1, 1, 1, 1, 0, 0}, {0, 0, 0});
  adam_fixture("Adam raw sqrt remains NaN", {0, 0, 0x3f800000, 0xbf800000},
               {1, 0, 1, 0, 1, 1, 0, 0, 1}, {0x7fc00000, 0x3f800000, 0xbf800000});
  // g=2^68 has no finite square, but (1-beta)*g^2=2^126 and the update both fit.
  adam_fixture("weighted square and corrected RMS", {0, 0x61800000, 0, 0},
               {1023.0/1024, 0x1p-10, 1023.0/1024, 0x1p-10, 0x1p-10, 0x1p-10, 1, 0, -1},
               {0xbf800000, 0x5c800000, 0x7e800000});
  // The reciprocal of 2^-130 overflows; dividing equal moments gives exactly one.
  adam_fixture("correction reciprocal overflow", {0, 0, 0x00080000, 0x00080000},
               {1, 0, 1, 0, 0x1p-130, 0x1p-130, 1, 0, -1},
               {0xbf000000, 0x00080000, 0x00080000});
  // The second step of beta1=1/2, beta2=0 retains m=1/16 after v vanishes.
  adam_fixture("retained momentum with a tiny denominator",
               {0x80000001, 0, 0x3e000000, 0x3d800000},
               {0.5, 0.5, 0, 1, 0.75, 1, 0x1p-149, 0, -0x1p-149},
               {0xbdaaaaab, 0x3d800000, 0});
  adam_fixture("weighted update overflow cancellation", {0xff7fffff, 0, 0x7f000000, 0x3e800000},
               {1, 0, 1, 0, 1, 1, 0, 0, 1.5}, {0x7f000001, 0x7f000000, 0x3e800000});
  adam_fixture("zero rate after quotient overflow", {0x3f800000, 0, 0x7f000000, 0x3e800000},
               {1, 0, 1, 0, 1, 1, 0, 0, 0}, {0x3f800000, 0x7f000000, 0x3e800000});

  constexpr size_t count = 1024;
  std::array<std::vector<uint32_t>, 4> input;
  uint32_t random = 0x72ef941a;
  for (size_t i = 0; i < count; ++i) {
    for (size_t j = 0; j < 4; ++j) {
      random ^= random << 13; random ^= random >> 17; random ^= random << 5;
      // Finite magnitudes [0.5, 1), signed except the second moment.
      input[j].push_back(0x3f000000u | (random & 0x007fffffu) |
                         (j == 3 ? 0u : (random & 0x80000000u)));
    }
  }
  const Object p(on_device(input[0])), g(on_device(input[1]));
  const Object m(on_device(input[2])), v(on_device(input[3]));
  const AdamScalars ordinary{0.9, 0.1, 0.999, 0.001, 1.25, 1.5, 1e-8, -0.01, -0.001};
  // Independently perturb each host scalar. Correction denominators are inverted on the host;
  // the other coefficients round directly, independently of beta and oneMinusBeta.
  for (size_t variant = 0; variant <= ordinary.size(); ++variant) {
    auto scalars = ordinary;
    if (variant != 0) scalars[variant - 1] = 1.0 + 0x1p-24;
    std::array<std::vector<uint32_t>, 3> expected;
    for (size_t i = 0; i < count; ++i) {
      const auto row = adam_oracle(from_bits(input[0][i]), from_bits(input[1][i]),
                                   from_bits(input[2][i]), from_bits(input[3][i]), scalars);
      for (size_t j = 0; j < 3; ++j) expected[j].push_back(to_bits(row[j]));
    }
    const Object result(adam(p, g, m, v, scalars));
    const auto fields = triple_fields(result);
    for (size_t j = 0; j < 3; ++j)
      equal_tensor(tensor_of(fields[j]), expected[j],
                   "Adam staged oracle variant " + std::to_string(variant) +
                   " output " + std::to_string(j));
  }
}

// The bytes of host words, as a Lean `ByteArray`, and back.
template <typename Word>
lean_object* byte_array(const std::vector<Word>& words) {
  const size_t size = words.size() * sizeof(Word);
  lean_object* bytes = lean_alloc_sarray(1, size, size);
  if (size != 0) std::memcpy(lean_sarray_cptr(bytes), words.data(), size);
  return bytes;
}

template <typename Word>
std::vector<Word> words_of(b_lean_obj_arg bytes, const std::string& label) {
  const size_t size = lean_sarray_size(bytes);
  check(size % sizeof(Word) == 0, label + ": not whole words");
  std::vector<Word> words(size / sizeof(Word));
  if (size != 0) std::memcpy(words.data(), lean_sarray_cptr(bytes), size);
  return words;
}

// The calling thread's floating-point controls: the rounding `fegetround` reads (the x87 unit's
// on x86) and, on x86, MXCSR without its exception flags, which the arithmetic sets.
std::pair<int, unsigned> float_controls() {
#if defined(__x86_64__) || defined(__i386__)
  return {std::fegetround(), _mm_getcsr() & ~0x3fu};
#else
  return {std::fegetround(), 0u};
#endif
}

// Sets the rounding of the x87 unit and of MXCSR and, on x86, MXCSR's FTZ and DAZ bits.
void set_float_environment(int rounding, bool flush) {
  check(std::fesetround(rounding) == 0, "cannot set the host rounding");
#if defined(__x86_64__) || defined(__i386__)
  _mm_setcsr((_mm_getcsr() & ~0x8040u) | (flush ? 0x8040u : 0u));
#else
  check(!flush, "no flush bits to set");
#endif
}

// Runs a host step with the caller's environment set as given, checks that the step gives the
// caller's controls back, and returns the step's value, with the harness's environment (rounding
// to nearest, subnormals kept) restored.
lean_object* from_environment(int rounding, bool flush, const std::string& label,
                              const std::function<lean_obj_res()>& step) {
  set_float_environment(rounding, flush);
  const auto before = float_controls();
  const Object result(step());
  const auto after = float_controls();
  set_float_environment(FE_TONEAREST, false);
  check(after == before, label + ": the caller's floating-point environment was not restored");
  check(lean_io_result_is_ok(result), label + ": the host step failed");
  lean_object* value = lean_io_result_get_value(result);
  lean_inc(value);
  return value;
}

template <typename Word>
void equal_words(const std::vector<Word>& actual, const std::vector<Word>& expected,
                 const std::string& label) {
  check(actual.size() == expected.size(), label + ": wrong length");
  for (size_t i = 0; i < actual.size(); ++i) {
    ++comparisons;
    if (actual[i] == expected[i]) continue;
    std::ostringstream out;
    out << label << "[" << i << "]: got 0x" << std::hex << uint64_t{actual[i]} << ", expected 0x"
        << uint64_t{expected[i]};
    throw std::runtime_error(out.str());
  }
}

// The host steps (`torchlean_host_axpy`, `torchlean_host_adam_step`) compute in their own
// environment, rounding to nearest even with subnormals kept, whatever the caller's, and give the
// caller's back. From each rounding mode, with MXCSR's FTZ and DAZ bits clear and set, `axpy`
// gives the words of rounding to nearest with subnormals kept, in binary64, binary32 and binary16,
// at entries where another rounding, a flushed input or a flushed result gives another word (in
// binary16 through the coefficient, rounded to the dtype first), and the Adam step on 256 binary32
// entries gives the CUDA step's words, the moments of every eighth entry subnormal.
void host_step_environment_regressions() {
  struct AxpyCase {
    const char* label;
    uint8_t dtype;
    double c;
    std::function<lean_obj_res()> step;
    std::function<void(b_lean_obj_arg, const std::string&)> expect;
  };
  const auto axpy_case = [](const char* label, uint8_t dtype, double c, auto a, auto b,
                            auto expected) {
    using Word = typename decltype(a)::value_type;
    return AxpyCase{label, dtype, c,
        [=] {
          const Object x(byte_array(a)), y(byte_array(b));
          return torchlean_host_axpy(x, y, dtype, c);
        },
        [=](b_lean_obj_arg bytes, const std::string& name) {
          equal_words(words_of<Word>(bytes, name), expected, name);
        }};
  };
  // 1 + 2^-53 and -1 - 2^-53 are ties, 1 + 3 2^-54 rounds up, 2^-1074 is a subnormal input and
  // 2^-1023 + 2^-1075 a subnormal result that ties.
  const std::vector<AxpyCase> axpy_cases = {
      axpy_case("binary64 axpy", 1, 0.5,
                std::vector<uint64_t>{0x3ff0000000000000, 0xbff0000000000000, 0x3ff0000000000000,
                                      0x0000000000000001, 0},
                std::vector<uint64_t>{0x3cb0000000000000, 0xbcb0000000000000, 0x3cb8000000000000,
                                      0, 0x0010000000000001},
                std::vector<uint64_t>{0x3ff0000000000000, 0xbff0000000000000, 0x3ff0000000000001,
                                      0x0000000000000001, 0x0008000000000000}),
      // c = 1 + 2^-30 rounds to one; 1 + 3 2^-25 rounds up.
      axpy_case("binary32 axpy", 0, 1 + 0x1p-30,
                std::vector<uint32_t>{0, 0x00000001, 0x3f800000},
                std::vector<uint32_t>{0x3f800000, 0, 0x33c00000},
                std::vector<uint32_t>{0x3f800000, 0x00000001, 0x3f800001}),
      // c = 1 + 2^-12 rounds to one in binary16, upward to 1 + 2^-10; 1 + 3 2^-12 rounds up.
      axpy_case("binary16 axpy", 3, 1 + 0x1p-12,
                std::vector<uint16_t>{0, 0x3c00}, std::vector<uint16_t>{0x3c00, 0x1200},
                std::vector<uint16_t>{0x3c00, 0x3c01}),
  };

  constexpr size_t count = 256;
  std::array<std::vector<uint32_t>, 4> input;
  uint32_t random = 0x5bd1e995;
  for (size_t i = 0; i < count; ++i) {
    for (size_t j = 0; j < 4; ++j) {
      random ^= random << 13; random ^= random >> 17; random ^= random << 5;
      const uint32_t sign = j == 3 ? 0u : (random & 0x80000000u);
      if (i % 8 != 0) {
        input[j].push_back(0x3f000000u | (random & 0x007fffffu) | sign);
      } else {
        // No gradient, so that each moment is its subnormal input scaled.
        input[j].push_back(j == 1 ? 0u : ((random & 0x007fffffu) | 0x1u | sign));
      }
    }
  }
  const AdamScalars ordinary{0.9, 0.1, 0.999, 0.001, 1.25, 1.5, 1e-8, -0.01, -0.001};
  std::array<std::vector<uint32_t>, 3> device;
  {
    const Object p(on_device(input[0])), g(on_device(input[1]));
    const Object m(on_device(input[2])), v(on_device(input[3]));
    const Object result(adam(p, g, m, v, ordinary));
    const auto fields = triple_fields(result);
    for (size_t j = 0; j < 3; ++j) device[j] = tensor_bits(tensor_of(fields[j]));
  }
  const auto host_adam = [&] {
    const Object p(byte_array(input[0])), g(byte_array(input[1]));
    const Object m(byte_array(input[2])), v(byte_array(input[3]));
    lean_object* decay = lean_alloc_ctor(1, 1, 0);
    lean_ctor_set(decay, 0, lean_box_float(ordinary[7]));
    const Object owned(decay);
    return torchlean_host_adam_step(p, g, m, v, 0, ordinary[0], ordinary[1], ordinary[2],
                                    ordinary[3], ordinary[4], ordinary[5], ordinary[6], owned,
                                    ordinary[8]);
  };

  const std::vector<std::pair<int, const char*>> roundings = {
      {FE_TONEAREST, "to nearest"}, {FE_UPWARD, "upward"}, {FE_DOWNWARD, "downward"},
      {FE_TOWARDZERO, "toward zero"}};
#if defined(__x86_64__) || defined(__i386__)
  const std::vector<bool> flushes = {false, true};
#else
  const std::vector<bool> flushes = {false};
#endif
  size_t environments = 0;
  for (const auto& [rounding, name] : roundings) {
    for (const bool flush : flushes) {
      ++environments;
      const auto environment =
          std::string(" from rounding ") + name + (flush ? " with FTZ and DAZ" : "");
      for (const auto& test : axpy_cases) {
        const auto label = test.label + environment;
        const Object value(from_environment(rounding, flush, label, test.step));
        test.expect(value, label);
      }
      const auto label = "host Adam step" + environment;
      const Object value(from_environment(rounding, flush, label, host_adam));
      const auto fields = triple_fields(value);
      for (size_t j = 0; j < 3; ++j) {
        const auto words = words_of<uint32_t>(fields[j], label);
        check(words.size() == count, label + ": wrong length");
        for (size_t i = 0; i < count; ++i)
          equal_bits(words[i], device[j][i],
                     label + " output " + std::to_string(j) + "[" + std::to_string(i) + "]");
      }
    }
  }
  std::cout << "host steps: axpy words in 3 dtypes and Adam's against CUDA from " << environments
            << " caller environments, each given back\n";
}

void deterministic_reduction_regressions() {
  const auto old_deterministic = get_setting(kDeterministic);
  const auto old_benchmark = get_setting(kCuDNNBenchmark);
  const auto restore_settings = [&] {
    set_setting(kDeterministic, old_deterministic);
    set_setting(kCuDNNBenchmark, old_benchmark);
  };
  try {
    set_setting(kDeterministic, 1);
    const auto sum_case = [](const std::vector<uint32_t>& input, uint32_t expected,
                             const std::string& label) {
      const Object x(on_device(input));
      const Object first(torchlean_cuda_buffer_reduce_sum(x));
      const Object second(torchlean_cuda_buffer_reduce_sum(x));
      equal_tensor(first.tensor(), {expected}, label);
      equal_tensor(second.tensor(), {expected}, label + " repeat");
    };
    sum_case({}, 0, "empty sum");
    sum_case({0x80000000}, 0, "sum starts with positive zero");
    sum_case({0x00000001, 0x00000001}, 0x00000002, "sum retains subnormals");
    sum_case({0x7f800000, 0xff800000}, 0x7fc00000, "sum opposite infinities");
    // The 256-lane tree first combines lanes 0 and 2, then adds lane 1.
    // These two cases distinguish it from both a float32 left fold and a double sum.
    constexpr uint32_t large = 0x4cbebc20;      // 100000000
    constexpr uint32_t negative = 0xccbebc20;  // -100000000
    sum_case({large, 0x3f800000, negative}, 0x3f800000,
             "tree cancellation retains middle unit");
    sum_case({large, negative, 0x3f800000}, 0,
             "tree cancellation rounds lane pair before final add");
    check(to_bits(rounded_add(rounded_add(from_bits(large), from_bits(negative)), 1.0f)) ==
              0x3f800000,
          "left-fold negative control changed");
    check(to_bits(static_cast<float>(
              static_cast<double>(from_bits(large)) + from_bits(negative) + 1.0)) ==
              0x3f800000,
          "double-sum negative control changed");

    std::vector<uint32_t> boundary(257, 0);
    boundary[0] = large;
    boundary[128] = negative;
    boundary[255] = 0x3f800000;
    boundary[256] = 0x40000000;
    sum_case(boundary, 0x40400000, "partial final block");
    std::vector<uint32_t> recursive(513, 0);
    recursive[0] = large;
    recursive[256] = negative;
    recursive[512] = 0x3f800000;
    sum_case(recursive, 0, "recursive partial sums use the same tree");

    // Above the grid cap, lane 0 adds the trailing unit BEFORE cancellation with lane 128.
    // Removing the cap would place that unit in a separate block and produce one instead.
    constexpr size_t capped_stride = 65535u * 256u;
    std::vector<uint32_t> capped(capped_stride + 1, 0);
    capped[0] = large;
    capped[128] = negative;
    capped[capped_stride] = 0x3f800000;
    sum_case(capped, 0, "capped grid-stride accumulation precedes block tree");

    const Object mean_input(on_device({0x40e00000, 0, 0}));  // [7, 0, 0]
    const Object mean(torchlean_cuda_buffer_reduce_mean(mean_input));
    equal_tensor(mean.tensor(), {0x40155555}, "mean divides the sum once by the count");
    equal_bits(to_bits(rounded_mul(7.0f, rounded_div(1.0f, 3.0f))), 0x40155556,
               "reciprocal-product negative control");
    const Object overflowing(on_device({0x7f7fffff, 0x7f7fffff}));
    const Object overflow_mean(torchlean_cuda_buffer_reduce_mean(overflowing));
    equal_tensor(overflow_mean.tensor(), {0x7f800000}, "mean rounds sum before dividing");
    const Object empty(on_device({}));
    const Object empty_mean(torchlean_cuda_buffer_reduce_mean(empty));
    equal_tensor(empty_mean.tensor(), {0x00000000}, "empty mean is the zero sum");
  } catch (...) {
    restore_settings();
    throw;
  }
  restore_settings();
  std::cout << "deterministic reductions: exact tree/grid-cap and mean stages\n";
}

lean_object* nat_array(const std::vector<uint32_t>& values) {
  auto* array = lean_mk_empty_array();
  for (const auto value : values) array = lean_array_push(array, lean_box(value));
  return array;
}

// Deterministic sums along an axis and row scatters are left folds in index order, from +0 and
// from the base row (after -0) respectively. Each is checked against the host's left fold, on
// columns whose rounding tells that order from a tree, for one row (the fold is `0 + x`) and more.
void ordered_reduction_regressions() {
  const auto old_deterministic = get_setting(kDeterministic);
  const auto old_benchmark = get_setting(kCuDNNBenchmark);
  const auto restore_settings = [&] {
    set_setting(kDeterministic, old_deterministic);
    set_setting(kCuDNNBenchmark, old_benchmark);
  };
  constexpr uint32_t large = 0x4cbebc20, negative = 0xccbebc20, one = 0x3f800000;
  const auto fold = [](float start, const std::vector<uint32_t>& terms) {
    for (const auto term : terms) start = rounded_add(start, from_bits(term));
    return to_bits(start);
  };
  try {
    set_setting(kDeterministic, 1);
    const auto axis_case = [&](const std::vector<std::vector<uint32_t>>& rows,
                               const std::string& label) {
      const auto cols = rows.front().size();
      std::vector<uint32_t> input, expected;
      for (const auto& row : rows) input.insert(input.end(), row.begin(), row.end());
      for (size_t j = 0; j < cols; ++j) {
        std::vector<uint32_t> column;
        for (const auto& row : rows) column.push_back(row[j]);
        expected.push_back(fold(0.0f, column));
      }
      const Object x(on_device(input));
      const Object dims(nat_array({static_cast<uint32_t>(rows.size()),
                                   static_cast<uint32_t>(cols)}));
      const Object sum(torchlean_cuda_buffer_reduce_sum_axis(x, dims, 0));
      equal_tensor(sum.tensor(), expected, label);
    };
    axis_case({{0x80000000, 0x00000001, 0x7f800000, 0xbf800000, 0x7fc00123}}, "one-row axis sum");
    axis_case({{large, 0x80000000}, {one, 0x80000000}, {negative, 0x80000000}, {one, 0x00000001}},
              "axis sum folds rows in order");
    // Row 0: -0 plus -0 stays -0. Row 1 folds its base, then updates 0, 1 and 3 in that order.
    // Row 2 is untouched.
    const Object base(on_device({0x80000000, large, one}));
    const Object values(on_device({one, negative, 0x80000000, one}));
    const Object indices(nat_array({1, 1, 0, 1}));
    const Object column(nat_array({0}));
    const Object scattered(
        torchlean_cuda_buffer_scatter_add_outer(base, values, 3, indices, column));
    equal_tensor(scattered.tensor(),
                 {fold(-0.0f, {0x80000000, 0x80000000}),
                  fold(-0.0f, {large, one, negative, one}), one},
                 "row scatter folds the base first, then updates in order");
    // Positions base[i] + rest[j] that are not whole rows: 1, 3, 0, 2, 1, 3. Each position folds
    // its base entry, then its updates in row-major order of (i, j).
    const Object flat(on_device({0x80000000, large, one, negative}));
    const Object updates(on_device({one, negative, 0x80000000, one, large, one}));
    const Object bases(nat_array({1, 0, 1}));
    const Object offsets(nat_array({0, 2}));
    const Object outer(torchlean_cuda_buffer_scatter_add_outer(flat, updates, 4, bases, offsets));
    equal_tensor(outer.tensor(),
                 {fold(-0.0f, {0x80000000, 0x80000000}), fold(-0.0f, {large, one, large}),
                  fold(-0.0f, {one, one}), fold(-0.0f, {negative, negative, one})},
                 "outer scatter folds each position's base first, then updates in order");
    const Object read(torchlean_cuda_buffer_gather_outer(flat, 4, bases, offsets));
    equal_tensor(read.tensor(), {large, negative, 0x80000000, one, large, negative},
                 "outer gather reads base[i] + rest[j] in row-major order");
  } catch (...) {
    restore_settings();
    throw;
  }
  restore_settings();
  std::cout << "ordered reductions: axis sums of one row and more, base-first row and outer "
               "scatter\n";
}

at::Tensor of_words(at::ScalarType dtype, const std::vector<uint64_t>& words) {
  auto cpu = at::empty({static_cast<int64_t>(words.size())},
                       at::TensorOptions().dtype(dtype).device(at::kCPU));
  auto* bytes = static_cast<unsigned char*>(cpu.data_ptr());
  for (size_t i = 0; i < words.size(); ++i)  // The low bytes of each word, on a little-endian host.
    std::memcpy(bytes + i * cpu.element_size(), &words[i], cpu.element_size());
  return cpu.to(at::kCUDA);
}

std::vector<unsigned char> bytes_of(const at::Tensor& value) {
  const auto cpu = value.to(at::kCPU).contiguous();
  std::vector<unsigned char> bytes(cpu.nbytes());
  if (!bytes.empty()) std::memcpy(bytes.data(), cpu.data_ptr(), bytes.size());
  return bytes;
}

// copy and duplicate keep the source's bytes, NaN payloads included; strict
// bytes, not AgreeUpToNaN. Each dtype has a signaling NaN, a quiet NaN with a payload, a negative
// zero, the least subnormal and one. A buffer that spans its storage is shared, and part of a
// larger allocation, at its start or past it, is copied; duplicate shares one copy between its two
// results. Each result is its own handle: releasing the others and dropping every other owner of
// the storage leaves it intact.
void sharing_regressions() {
  const std::vector<std::pair<at::ScalarType, std::vector<uint64_t>>> cases = {
      {at::kFloat, {0x7f800001, 0x7fc00123, 0x80000000, 0x00000001, 0x3f800000}},
      {at::kDouble,
       {0x7ff0000000000001, 0x7ff8000000000123, 0x8000000000000000, 1, 0x3ff0000000000000}},
      {at::kHalf, {0x7c01, 0x7e23, 0x8000, 0x0001, 0x3c00}},
      {at::kBFloat16, {0x7f81, 0x7fc3, 0x8000, 0x0001, 0x3f80}}};
  for (const auto& [dtype, words] : cases) {
    const auto label = std::string("sharing ") + c10::toString(dtype);
    const auto expected = bytes_of(of_words(dtype, words));
    const auto n = static_cast<int64_t>(words.size());
    lean_object* survivor = nullptr;
    {
      const auto whole = of_words(dtype, words);
      const Object source(whole);
      const Object copied(torchlean_cuda_buffer_copy(source));
      const Object pair(torchlean_cuda_buffer_duplicate(copied));
      for (auto* handle : {copied.value, lean_ctor_get(pair, 0), lean_ctor_get(pair, 1)})
        check(tensor_of(handle).data_ptr() == whole.data_ptr(),
              label + ": a whole buffer was copied");
      for (const bool release_first : {true, false}) {
        const Object twins(torchlean_cuda_buffer_duplicate(copied));
        auto* gone = lean_ctor_get(twins, release_first ? 0 : 1);
        auto* kept = lean_ctor_get(twins, release_first ? 1 : 0);
        check(torchlean_cuda_buffer_release(gone) == 1 && torchlean_cuda_buffer_size(gone) == 0,
              label + ": duplicate did not release one handle");
        check(bytes_of(tensor_of(kept)) == expected && bytes_of(copied.tensor()) == expected,
              label + ": releasing one duplicate changed the other");
      }
      survivor = lean_ctor_get(pair, 1);
      lean_inc(survivor);
      check(torchlean_cuda_buffer_release(lean_ctor_get(pair, 0)) == 1 &&
            torchlean_cuda_buffer_release(copied) == 1 &&
            torchlean_cuda_buffer_release(source) == 1,
            label + ": a shared handle was not released");
    }
    {
      const Object last(survivor);
      const auto options = at::TensorOptions().dtype(dtype).device(at::kCUDA);
      for (int i = 0; i < 4; ++i) (void)at::zeros({n}, options);
      check(bytes_of(last.tensor()) == expected, label + ": the last handle lost its bytes");
    }
    const auto wide = at::cat({of_words(dtype, words), of_words(dtype, words)});
    for (const int64_t start : {int64_t{0}, n}) {
      const auto part_label = label + " part at " + std::to_string(start);
      const Object part(wide.narrow(0, start, n));
      const Object copied(torchlean_cuda_buffer_copy(part));
      const Object pair(torchlean_cuda_buffer_duplicate(part));
      for (auto* handle : {copied.value, lean_ctor_get(pair, 0), lean_ctor_get(pair, 1)}) {
        const auto& run = tensor_of(handle);
        check(run.storage_offset() == 0 && run.nbytes() == run.storage().nbytes() &&
              !run.is_alias_of(wide), part_label + ": part of an allocation was shared");
        check(bytes_of(run) == expected, part_label + ": the bytes changed");
      }
      check(tensor_of(lean_ctor_get(pair, 0)).data_ptr() ==
            tensor_of(lean_ctor_get(pair, 1)).data_ptr(),
            part_label + ": duplicate copied twice");
    }
  }
  std::cout << "sharing: exact bytes in 4 dtypes, whole buffers shared, parts copied\n";
}

// Words that cover a dtype's classes: every encoding of a 16-bit dtype; for float32 and float64
// both signs of zero, the subnormal and normal boundaries, one, the largest finite value,
// infinity, signaling and quiet NaNs with payloads, and pseudo-random words.
std::vector<uint64_t> class_words(at::ScalarType dtype) {
  std::vector<uint64_t> words;
  if (dtype == at::kHalf || dtype == at::kBFloat16) {
    for (uint64_t word = 0; word <= 0xffff; ++word) words.push_back(word);
    return words;
  }
  const bool wide = dtype == at::kDouble;
  const uint64_t sign = wide ? 0x8000000000000000 : 0x80000000;
  const uint64_t infinity = wide ? 0x7ff0000000000000 : 0x7f800000;
  const uint64_t quiet = wide ? 0x0008000000000000 : 0x00400000;
  const uint64_t one = wide ? 0x3ff0000000000000 : 0x3f800000;
  const uint64_t mantissa = 2 * quiet - 1;
  for (const uint64_t magnitude : {uint64_t{0}, uint64_t{1}, mantissa, mantissa + 1, one,
                                   infinity - 1, infinity, infinity + 1, infinity + quiet - 1,
                                   infinity + quiet, infinity + quiet + 0x123, infinity + mantissa})
    for (const uint64_t s : {uint64_t{0}, sign}) words.push_back(s | magnitude);
  uint64_t state = 0x9e3779b97f4a7c15;
  for (int i = 0; i < 4096; ++i) {
    state = state * 6364136223846793005u + 1442695040888963407u;
    words.push_back(wide ? state : state >> 32);
  }
  return words;
}

// The bridge's magnitude mask `torchlean::finite` of an ATen tensor, crossing as handles.
at::Tensor finite_mask(const at::Tensor& x) {
  const torchlean::Tensor input(torch::aot_inductor::new_tensor_handle(at::Tensor(x)));
  const auto mask = torchlean::finite(input);
  return *torch::aot_inductor::tensor_handle_to_tensor_pointer(mask.get());
}

// The one-kernel selections against the expressions they replaced, in strict bytes: relu and
// sqrt's clamp (`threshold` for `where(x <= 0, 0, x)`), the scalar zero of `where` for a zero
// tensor, and the magnitude mask `finite` for `isfinite`.
void threshold_regressions() {
  for (const auto dtype : {at::kFloat, at::kDouble, at::kHalf, at::kBFloat16}) {
    const auto label = std::string("selection ") + c10::toString(dtype);
    const auto x = of_words(dtype, class_words(dtype));
    const auto clamped = at::where(at::le(x, 0.0f), 0.0f, x);
    const Object input(x);
    const Object relu(torchlean_cuda_buffer_relu(input));
    const Object root(torchlean_cuda_buffer_sqrt_clamp_negative(input));
    check(bytes_of(relu.tensor()) == bytes_of(clamped), label + ": relu changed bytes");
    check(bytes_of(root.tensor()) == bytes_of(at::sqrt(clamped)), label + ": sqrt changed bytes");
    const auto mask = finite_mask(x);
    check(at::equal(mask, at::isfinite(x)), label + ": the magnitude mask is not isfinite");
    for (const auto& selected : {mask, at::logical_not(mask)})
      check(bytes_of(at::where(selected, x, 0.0)) ==
            bytes_of(at::where(selected, x, at::zeros_like(x))),
            label + ": the scalar zero changed bytes");
  }
  std::cout << "selection: threshold, the scalar zero and the magnitude mask keep every byte "
            << "in 4 dtypes\n";
}

// Observe GradMode *inside* ATen dispatch: merely checking detached outputs could conceal a
// graph that was constructed and then detached by the runtime's boxing helper.
thread_local bool observing_export = false;
thread_local size_t observed_ops = 0;
thread_local size_t observed_grad_enabled = 0;

std::unique_ptr<at::ObserverContext> observe(const at::RecordFunction&) {
  if (observing_export) {
    ++observed_ops;
    if (at::GradMode::is_enabled()) ++observed_grad_enabled;
  }
  return nullptr;
}

struct Observer {
  at::CallbackHandle handle = at::addThreadLocalCallback(at::RecordFunctionCallback(&observe));
  ~Observer() { at::removeCallback(handle); }
};

// The ATen composition that `torchlean.cpp`'s `stable_sigmoid` and `activation_backward` run for
// other operands, written here with ATen's operators: sigmoid's value and the slopes of sigmoid
// and tanh at `x` times `g`, with the range repair of `Numeric.sigmoidTanhSlope`.
at::Tensor composed_sigmoid(const at::Tensor& x) {
  const auto z = at::exp(at::neg(at::abs(x)));
  const auto denominator = z + 1.0;
  return at::where(x > 0.0, at::reciprocal(denominator), z / denominator);
}

at::Tensor composed_slope(const at::Tensor& x, const at::Tensor& g, bool tanh) {
  const bool single = x.scalar_type() == at::kFloat;
  const double least = single ? std::numeric_limits<float>::min()
                              : std::numeric_limits<double>::min();
  const double inf = std::numeric_limits<double>::infinity();
  const auto magnitude = at::abs(x);
  const auto z = at::exp(at::neg(magnitude));
  const auto denominator = (tanh ? z * z : z) + 1.0;
  const auto slope = tanh ? ((z + z) / denominator) * ((z + z) / denominator)
                          : z / (denominator * denominator);
  const auto ordinary = slope * g;
  const auto half = magnitude * -0.5;
  const auto q = at::exp(half);
  at::Tensor repaired;
  if (single) {
    const auto wide_q = at::where(q < least, at::exp(magnitude.to(at::kDouble) * -0.5),
                                  q.to(at::kDouble));
    auto power = wide_q * wide_q;
    if (tanh) power = power * power;
    const auto wide_denominator = power + 1.0;
    auto weighted = (power * g.to(at::kDouble)) / (wide_denominator * wide_denominator);
    if (tanh) {
      weighted = weighted * 4.0;
    } else {
      weighted = at::where(at::logical_and(magnitude > 0.0, half > -least),
                           at::nextafter(weighted, weighted * 0.0), weighted);
    }
    repaired = weighted.to(at::kFloat);
  } else {
    auto amplitude = at::sqrt(at::abs(g)) * q;
    if (tanh) amplitude = (amplitude * q) * 2.0;
    amplitude = amplitude / denominator;
    repaired = at::copysign(amplitude * amplitude, g);
  }
  const auto lost = at::logical_or(at::abs(slope) < least, at::abs(ordinary) < least);
  const auto repair =
      at::logical_and(lost, at::logical_and(at::abs(x) < inf, at::abs(g) < inf));
  return at::where(repair, repaired, ordinary);
}

// Every entry of `actual` has the native word of `expected`, the sign and payload of a NaN
// included: the words are compared in their own format, not widened.
void same_words(const at::Tensor& actual, const at::Tensor& expected, const std::string& label) {
  check(actual.scalar_type() == expected.scalar_type() && actual.numel() == expected.numel(),
        label + ": dtype or size");
  const auto a = actual.to(at::kCPU).contiguous();
  const auto e = expected.to(at::kCPU).contiguous();
  const auto width = static_cast<size_t>(a.element_size());
  const auto* u = static_cast<const unsigned char*>(a.data_ptr());
  const auto* v = static_cast<const unsigned char*>(e.data_ptr());
  for (int64_t i = 0; i < a.numel(); ++i) {
    ++comparisons;
    check(std::memcmp(u + i * width, v + i * width, width) == 0,
          label + "[" + std::to_string(i) + "]");
  }
}

// Sigmoid's value and the sigmoid and tanh pullbacks of binary32 and binary64 CUDA buffers, which
// the bridge computes in one kernel each with at most eight ATen calls, have the words of the ATen
// composition at every pair of
// a list of special inputs and gradients (zeros, subnormals, the least normals, values where the
// slope underflows, infinities, NaN) and at 65536 seeded pairs, a quarter of the inputs and every
// gradient with magnitudes across the format and the other inputs within 2^±8 (binary32) or
// 2^±64 (binary64).
void fused_activation_regressions() {
  const std::vector<double> special{0.0, 1e-310, 1e-40, 1.1754943508222875e-38,
                                    2.2250738585072014e-308, 1e-8, 0.5, 1.0, 3.0, 20.0, 45.0,
                                    60.0, 89.0, 104.0, 120.0, 400.0, 709.0, 745.0, 800.0, 1e30,
                                    1e200, std::numeric_limits<double>::infinity(),
                                    std::numeric_limits<double>::quiet_NaN()};
  for (const auto dtype : {at::kFloat, at::kDouble}) {
    const bool single = dtype == at::kFloat;
    std::vector<double> xs, gs;
    for (const double a : special) {
      for (const double b : special) {
        for (const double sa : {-1.0, 1.0}) {
          for (const double sb : {-1.0, 1.0}) {
            xs.push_back(sa * a);
            gs.push_back(sb * b);
          }
        }
      }
    }
    std::mt19937_64 random(20261213);
    std::uniform_real_distribution<double> exponent(single ? -130.0 : -1030.0,
                                                    single ? 130.0 : 1030.0);
    for (int i = 0; i < 65536; ++i) {
      xs.push_back((random() & 1 ? -1.0 : 1.0) *
                   std::exp2(exponent(random) / (i % 4 == 0 ? 1.0 : 16.0)));
      gs.push_back((random() & 1 ? -1.0 : 1.0) * std::exp2(exponent(random)));
    }
    const auto host = at::TensorOptions().dtype(at::kDouble).device(at::kCPU);
    const auto x = at::tensor(xs, host).to(dtype).to(at::kCUDA);
    const auto g = at::tensor(gs, host).to(dtype).to(at::kCUDA);
    const std::string format = single ? "binary32" : "binary64";
    const Object xo(x), go(g);
    const Object value(torchlean_cuda_buffer_sigmoid(xo));
    same_words(value.tensor(), composed_sigmoid(x), "fused sigmoid in " + format);
    const Object sigmoid_slope(torchlean_cuda_buffer_sigmoid_bwd(xo, go));
    same_words(sigmoid_slope.tensor(), composed_slope(x, g, false),
               "fused sigmoid VJP in " + format);
    const Object tanh_slope(torchlean_cuda_buffer_tanh_bwd(xo, go));
    same_words(tanh_slope.tensor(), composed_slope(x, g, true), "fused tanh VJP in " + format);
    // One kernel: the composition makes about forty ATen calls, the fused entry its two
    // `contiguous` calls and the allocation of its result.
    const Observer observer;
    for (const int kind : {0, 1, 2}) {
      observed_ops = 0;
      observing_export = true;
      const Object result(kind == 0   ? torchlean_cuda_buffer_sigmoid_bwd(xo, go)
                          : kind == 1 ? torchlean_cuda_buffer_tanh_bwd(xo, go)
                                      : torchlean_cuda_buffer_sigmoid(xo));
      observing_export = false;
      check(observed_ops <= 8, "fused activation " + std::to_string(kind) + " in " + format +
                                   ": " + std::to_string(observed_ops) + " ATen calls");
    }
  }
}

void running_mean_regressions() {
  for (const auto dtype : {at::kFloat, at::kDouble}) {
    const double limit = dtype == at::kFloat ? std::numeric_limits<float>::max()
                                            : std::numeric_limits<double>::max();
    const auto options = at::TensorOptions().dtype(dtype).device(at::kCUDA);
    const auto sample = at::full({1}, limit, options);
    auto mean = sample;
    for (unsigned count = 2; count <= 10; ++count) {
      const Object old(mean), next(sample);
      const Object updated(torchlean_cuda_buffer_mean_update(old, next, 1.0 / count));
      mean = updated.tensor();
      check(mean.item<double>() == limit, "running mean overflowed equal finite samples");
    }
    const Object positive(sample), negative(at::neg(sample));
    const Object midpoint(torchlean_cuda_buffer_mean_update(positive, negative, 0.5));
    check(midpoint.tensor().item<double>() == 0.0, "opposite-sign mean overflowed subtraction");

    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const auto a = at::tensor({nan, inf, inf, -inf}, at::TensorOptions().dtype(at::kDouble))
                       .to(options);
    const auto b = at::tensor({1.0, inf, -inf, inf}, at::TensorOptions().dtype(at::kDouble))
                       .to(options);
    const Object left(a), right(b);
    const Object result(torchlean_cuda_buffer_mean_update(left, right, 0.5));
    const auto expected = at::add(at::mul(a, 0.5), at::mul(b, 0.5));
    check(at::equal(at::isnan(result.tensor()), at::isnan(expected)),
          "running mean masked a NaN");
    check(at::equal(at::isinf(result.tensor()), at::isinf(expected)),
          "running mean changed infinity propagation");
  }
}

// mean_updates against mean_update of each pair alone, in strict bytes, with the number of ATen
// calls of the batch. Returns the results.
std::pair<std::vector<at::Tensor>, size_t> mean_updates(const std::string& label,
                                                        const std::vector<at::Tensor>& means,
                                                        const std::vector<at::Tensor>& samples,
                                                        double weight) {
  const size_t n = means.size();
  lean_object* mean_array = lean_alloc_array(n, n);
  lean_object* sample_array = lean_alloc_array(n, n);
  for (size_t i = 0; i < n; ++i) {
    lean_array_set_core(mean_array, i, buffer_of(means[i]));
    lean_array_set_core(sample_array, i, buffer_of(samples[i]));
  }
  observed_ops = 0;
  observing_export = true;
  const Object results(torchlean_cuda_buffer_mean_updates(mean_array, sample_array, weight));
  observing_export = false;
  lean_dec(mean_array);
  lean_dec(sample_array);
  check(lean_array_size(results) == n, label + ": wrong count");
  std::vector<at::Tensor> updated;
  for (size_t i = 0; i < n; ++i) {
    const Object mean(means[i]), sample(samples[i]);
    const Object alone(torchlean_cuda_buffer_mean_update(mean, sample, weight));
    updated.push_back(tensor_of(lean_array_get_core(results, i)));
    check(bytes_of(updated.back()) == bytes_of(alone.tensor()),
          label + ": pair " + std::to_string(i) + " differs from its own update");
  }
  return {updated, observed_ops};
}

// In the four dtypes, the class words of a dtype against the same words reversed, cut into buffers
// of several lengths, updated together from buffers of their own, from the parts of the last
// result in its order (read where they are, with fewer ATen calls) and from those parts in the
// reverse order. Then groups at the 2^24-byte cap, a buffer over it, an empty buffer, two dtypes
// in one call, no buffers at all, and a lazily negated view of a part, which is not read in place.
void mean_updates_regressions() {
  Observer observer;
  for (const auto dtype : {at::kFloat, at::kDouble, at::kHalf, at::kBFloat16}) {
    const auto label = std::string("mean_updates ") + c10::toString(dtype);
    auto words = class_words(dtype);
    const auto x = of_words(dtype, words);
    std::reverse(words.begin(), words.end());
    const auto y = of_words(dtype, words);
    std::vector<at::Tensor> means, samples;
    int64_t start = 0;
    for (const int64_t length : {int64_t{1}, int64_t{3}, int64_t{200}, int64_t{129},
                                 x.numel() - 333}) {
      means.push_back(x.narrow(0, start, length).clone());
      samples.push_back(y.narrow(0, start, length).clone());
      start += length;
    }
    const auto [cold, cold_ops] = mean_updates(label, means, samples, 1.0 / 3.0);
    const auto [warm, warm_ops] = mean_updates(label, cold, samples, 0.25);
    check(warm_ops < cold_ops, label + ": the parts of the last result were copied");
    (void)mean_updates(label, std::vector<at::Tensor>(warm.rbegin(), warm.rend()),
                       std::vector<at::Tensor>(samples.rbegin(), samples.rend()), 0.2);
  }
  const auto f32 = at::TensorOptions().dtype(at::kFloat).device(at::kCUDA);
  const auto f64 = at::TensorOptions().dtype(at::kDouble).device(at::kCUDA);
  std::vector<at::Tensor> means, samples;
  // The first group fills the cap exactly; the buffer of one f32 after it starts another.
  const std::vector<std::pair<int64_t, at::TensorOptions>> sizes = {
      {3 << 20, f32}, {7, f64}, {0, f32}, {1 << 20, f32}, {1, f32}, {5 << 20, f32}, {1, f64}};
  for (const auto& [n, options] : sizes) {
    means.push_back(at::randn({n}, options));
    samples.push_back(at::randn({n}, options));
  }
  const auto [cold, cold_ops] = mean_updates("mean_updates groups", means, samples, 1.0 / 3.0);
  const auto [warm, warm_ops] = mean_updates("mean_updates groups", cold, samples, 0.25);
  check(warm_ops < cold_ops, "mean_updates groups: the parts of the last result were copied");
  (void)mean_updates("mean_updates of none", {}, {}, 0.5);
  const auto ones = at::ones({256}, f32);
  (void)mean_updates("mean_updates negated view",
                     {ones.narrow(0, 0, 1), at::_neg_view(ones.narrow(0, 128, 1))},
                     {at::zeros({1}, f32), at::zeros({1}, f32)}, 0.5);
  std::cout << "mean_updates: exact bytes in 4 dtypes, from buffers of their own, from the parts "
            << "of the last result in place and in another order, at the cap, past it, of two "
            << "dtypes, and of a negated view\n";
}

void no_graph(lean_object* object, const std::string& label) {
  const auto& value = tensor_of(object);
  check(!value.requires_grad(), label + ": result requires gradients");
  check(value.grad_fn() == nullptr, label + ": result has an autograd node");
}

void no_autograd_regressions() {
  Observer observer;
  for (const bool ambient_grad : {true, false}) {
    at::AutoGradMode ambient(ambient_grad);
    const Object x(on_device({0x3f000000, 0x3f800000}));
    const Object y(on_device({0x3fc00000, 0x40000000}));
    const Object g(on_device({0x3f800000, 0x3f800000}));
    // Buffers never hold gradient-bearing tensors (`buffer_of`). Use a separate ATen leaf to
    // calibrate observation and exercise invoke with gradients, then valid Buffer inputs
    // for all exports. Observation detects a missing guard even with no-grad inputs.
    auto leaf = on_device({0x3f800000});
    leaf.set_requires_grad(true);
    observed_ops = observed_grad_enabled = 0;
    observing_export = true;
    const auto calibration = at::mul(leaf, leaf);
    observing_export = false;
    check(observed_ops > 0 && (observed_grad_enabled > 0) == ambient_grad,
          "ATen observer calibration failed");
    check(calibration.requires_grad() == ambient_grad, "autograd calibration failed");
    const auto guarded = torchlean::invoke([&] {
      check(!at::GradMode::is_enabled(), "invoke did not disable gradients");
      return at::mul(leaf, leaf);
    });
    check(!guarded.requires_grad() && guarded.grad_fn() == nullptr,
          "invoke recorded a graph from a gradient-bearing tensor");
    check(at::GradMode::is_enabled() == ambient_grad && leaf.requires_grad(),
          "invoke changed caller state");

    size_t export_count = 0;
    auto run = [&](const std::string& name, const std::function<lean_object*()>& call,
                   size_t fields = 1, bool computes = true) {
      observed_ops = observed_grad_enabled = 0;
      observing_export = true;
      const Object result(call());
      observing_export = false;
      check(at::GradMode::is_enabled() == ambient_grad, name + ": ambient GradMode changed");
      check((observed_ops > 0) == computes,
            name + (computes ? ": observer saw no ATen operations" : ": ATen operations ran"));
      check(observed_grad_enabled == 0, name + ": ATen executed with gradients enabled");
      if (fields == 1) no_graph(result, name);
      if (fields == 2) {
        no_graph(lean_ctor_get(result, 0), name + " first");
        no_graph(lean_ctor_get(result, 1), name + " second");
      }
      if (fields == 3)
        for (auto* field : triple_fields(result)) no_graph(field, name);
      ++export_count;
    };
#define CHECK_UNARY(name) run(#name, [&] { return torchlean_cuda_buffer_##name(x); });
    CHECK_UNARY(abs)
    CHECK_UNARY(sqrt_clamp_negative)
    CHECK_UNARY(exp)
    CHECK_UNARY(sin)
    CHECK_UNARY(cos)
    CHECK_UNARY(log)
    CHECK_UNARY(inv)
    CHECK_UNARY(relu)
    CHECK_UNARY(sigmoid)
    CHECK_UNARY(tanh)
    CHECK_UNARY(gelu)
    CHECK_UNARY(reduce_sum)
    CHECK_UNARY(reduce_mean)
    CHECK_UNARY(isnan)
    CHECK_UNARY(isinf)
    CHECK_UNARY(isfinite)
#undef CHECK_UNARY
#define CHECK_BINARY(name) run(#name, [&] { return torchlean_cuda_buffer_##name(x, y); });
    CHECK_BINARY(max)
    CHECK_BINARY(min)
    CHECK_BINARY(fmax)
    CHECK_BINARY(fmin)
    CHECK_BINARY(pow)
    CHECK_BINARY(lt)
    CHECK_BINARY(le)
    CHECK_BINARY(gt)
    CHECK_BINARY(ge)
    CHECK_BINARY(eq)
    CHECK_BINARY(ne)
    CHECK_BINARY(div)
    CHECK_BINARY(add)
    CHECK_BINARY(sub)
    CHECK_BINARY(mul)
#undef CHECK_BINARY
#define CHECK_VJP(name) run(#name "_bwd", [&] { return torchlean_cuda_buffer_##name##_bwd(x, g); });
    CHECK_VJP(abs)
    CHECK_VJP(sqrt_clamp_negative)
    CHECK_VJP(relu)
    CHECK_VJP(sigmoid)
    CHECK_VJP(tanh)
    CHECK_VJP(gelu)
#undef CHECK_VJP
    run("scale", [&] { return torchlean_cuda_buffer_scale(x, 0.25); });
    run("axpy", [&] { return torchlean_cuda_buffer_axpy(x, y, 0.25); });
    run("mean_update", [&] { return torchlean_cuda_buffer_mean_update(x, y, 0.25); });
    run("scaled_prod_exp", [&] { return torchlean_cuda_buffer_scaled_prod_exp(x, y, 0.25); });
    run("huber_terms", [&] { return torchlean_cuda_buffer_huber_terms(x, y, 1.0); });
    run("huber_slope", [&] { return torchlean_cuda_buffer_huber_slope(x, 1.0); });
    run("clamp", [&] { return torchlean_cuda_buffer_clamp(x, 0.0, 1.0); });
    run("clamp_bwd", [&] { return torchlean_cuda_buffer_clamp_bwd(x, g, 0.0, 1.0); });
    run("full_like", [&] { return torchlean_cuda_buffer_full_like(x, 0.25, 3); });
    run("max_bwd", [&] { return torchlean_cuda_buffer_max_bwd(x, y, g, 3); }, 2);
    run("min_bwd", [&] { return torchlean_cuda_buffer_min_bwd(x, y, g, 3); }, 2);
    run("adam_step", [&] { return adam(x, g, x, y, {1, 0, 1, 0, 1, 1, 0, 0, 1}); }, 3);
    // A whole buffer is shared, with no ATen operation to observe.
    const Object copied(on_device({0x3f800000}));
    run("copy", [&] { return torchlean_cuda_buffer_copy(copied); }, 1, false);
    check(export_count == 50, "noAutograd export coverage changed");
    check(!x.tensor().requires_grad() && !y.tensor().requires_grad() && !g.tensor().requires_grad(),
          "export mutated an input's requires_grad flag");
    const auto old_deterministic = get_setting(kDeterministic);
    const auto old_benchmark = get_setting(kCuDNNBenchmark);
    const auto restore_settings = [&] {
      set_setting(kDeterministic, old_deterministic);
      set_setting(kCuDNNBenchmark, old_benchmark);
    };
    try {
      set_setting(kDeterministic, !old_deterministic);
      if (!old_deterministic)
        check(get_setting(kCuDNNBenchmark) == 0,
              "strict determinism did not disable cuDNN benchmarking");
      run("other reduction mode: sum", [&] { return torchlean_cuda_buffer_reduce_sum(x); });
      run("other reduction mode: mean", [&] { return torchlean_cuda_buffer_reduce_mean(x); });
    } catch (...) {
      restore_settings();
      throw;
    }
    restore_settings();
    check(at::GradMode::is_enabled() == ambient_grad,
          "LibTorch settings changed caller GradMode");
    std::cout << "noAutograd: " << export_count << " calls across both reduction modes, ambient="
              << ambient_grad << '\n';
  }
}

struct PrimitiveCase { uint32_t x, y = 0, z = 0, expected = 0; };

uint32_t parse_bits(const std::string& text) {
  size_t consumed = 0;
  const auto value = std::stoull(text, &consumed, 0);
  check(consumed == text.size() && value <= UINT32_MAX, "invalid reference bits: " + text);
  return static_cast<uint32_t>(value);
}

void lean_primitive_parity(const char* path) {
  std::ifstream file(path);
  check(file.good(), "cannot open Lean reference case file");
  std::map<std::string, std::vector<PrimitiveCase>> groups;
  std::string line;
  while (std::getline(file, line)) {
    std::istringstream fields(line);
    std::string op, word;
    if (!(fields >> op)) continue;
    check(op == "add" || op == "mul" || op == "div" || op == "fma" || op == "sqrt",
          "unknown reference primitive: " + op);
    std::vector<uint32_t> bits;
    while (fields >> word) bits.push_back(parse_bits(word));
    const size_t arity = op == "sqrt" ? 1 : (op == "fma" ? 3 : 2);
    check(bits.size() == arity + 1, "malformed reference row: " + line);
    PrimitiveCase c{bits[0], arity > 1 ? bits[1] : 0, arity > 2 ? bits[2] : 0, bits.back()};
    groups[op].push_back(c);
  }
  for (const std::string op : {"add", "mul", "div", "sqrt", "fma"}) {
    const auto& cases = groups[op];
    check(!cases.empty(), "reference file omitted " + op);
    std::vector<uint32_t> xs, ys, zs, expected, selected;
    for (const auto& c : cases) {
      xs.push_back(c.x); ys.push_back(c.y); zs.push_back(c.z); expected.push_back(c.expected);
      const float x = from_bits(c.x), y = from_bits(c.y), z = from_bits(c.z);
      const float host = op == "add" ? rounded_add(x, y) :
                         op == "mul" ? rounded_mul(x, y) :
                         op == "div" ? rounded_div(x, y) :
                         op == "sqrt" ? rounded_sqrt(x) : std::fma(x, y, z);
      equal_bits(to_bits(host), c.expected, "host oracle against Lean " + op);
      // torchlean_cuda_buffer_sqrt_clamp_negative (Buffer.sqrt .clampNegative) is selected_sqrt,
      // whereas .sqrt in TorchLean.LibTorch.Contract.Agreement names raw IEEE sqrt.
      selected.push_back(op == "sqrt" && x <= 0.0f ? 0 : c.expected);
    }
    const Object x(on_device(xs)), y(on_device(ys)), z(on_device(zs));
    if (op == "fma") {
      equal_tensor(at::addcmul(z.tensor(), x.tensor(), y.tensor(), 1.0f), expected,
                   "Lean FMA / CUDA tensor addcmul");
      // Bound temporary scalar allocations for the default 200000-case sweep. Every case
      // still traverses production AXPY; only the device-to-host comparison is batched.
      constexpr size_t chunk_size = 4096;
      for (size_t begin = 0; begin < cases.size(); begin += chunk_size) {
        const size_t end = std::min(begin + chunk_size, cases.size());
        std::vector<at::Tensor> results;
        results.reserve(end - begin);
        for (size_t i = begin; i < end; ++i) {
          const Object a(z.tensor().slice(0, i, i + 1)), b(y.tensor().slice(0, i, i + 1));
          const Object result(torchlean_cuda_buffer_axpy(
              a, b, static_cast<double>(from_bits(xs[i]))));
          results.push_back(result.tensor());
        }
        equal_tensor(at::cat(results),
                     std::vector<uint32_t>(expected.begin() + begin, expected.begin() + end),
                     "Lean FMA / production scalar AXPY chunk " + std::to_string(begin));
      }
    } else if (op == "sqrt") {
      equal_tensor(at::sqrt(x.tensor()), expected, "Lean raw IEEE sqrt / ATen");
      const Object result(torchlean_cuda_buffer_sqrt_clamp_negative(x));
      equal_tensor(result.tensor(), selected, "Lean sqrt / Buffer.sqrt .clampNegative");
    } else {
      const Object result(op == "add" ? torchlean_cuda_buffer_add(x, y) :
                          op == "mul" ? torchlean_cuda_buffer_mul(x, y) :
                                        torchlean_cuda_buffer_div(x, y));
      equal_tensor(result.tensor(), expected, "Lean " + op + " / production C ABI");
    }
    std::cout << "Lean primitive " << op << ": " << cases.size() << " cases\n";
  }
}

}  // namespace

// `torchlean::reshape`, the bridge's view of a contiguous tensor at other sizes, is ATen's
// `reshape`: the same sizes, strides, data and storage position, also for a part of a larger
// allocation (the shim it calls adds its offset to the tensor's own), and a tensor that is not
// contiguous goes to ATen's `reshape`, a copy.
void reshape_regressions() {
  const auto options = at::TensorOptions().dtype(at::kFloat).device(at::kCUDA);
  const auto wide = at::arange(16, options);
  const std::vector<std::vector<int64_t>> shapes = {{2, 4}, {4, -1}, {8}, {2, 2, 2}, {-1, 2}};
  const auto as_stable = [](const at::Tensor& value) {
    return torch::stable::Tensor(torch::aot_inductor::new_tensor_handle(at::Tensor(value)));
  };
  for (const int64_t start : {int64_t{0}, int64_t{4}, int64_t{8}}) {
    const auto part = wide.narrow(0, start, 8);
    const auto stable = as_stable(part);
    for (const auto& sizes : shapes) {
      const auto label = "reshape at offset " + std::to_string(start);
      const auto view = torchlean::reshape(stable, sizes);
      const at::Tensor& got = *torch::aot_inductor::tensor_handle_to_tensor_pointer(view.get());
      const auto expected = part.reshape(sizes);
      check(got.sizes() == expected.sizes() && got.strides() == expected.strides(),
            label + ": sizes or strides differ from ATen's reshape");
      check(got.data_ptr() == expected.data_ptr() &&
                got.storage_offset() == expected.storage_offset(),
            label + ": not the view ATen's reshape returns");
      check(at::equal(got, expected), label + ": values differ from ATen's reshape");
    }
  }
  const auto transposed = at::arange(6, options).reshape({2, 3}).t();
  const auto view = torchlean::reshape(as_stable(transposed), {6});
  const at::Tensor& got = *torch::aot_inductor::tensor_handle_to_tensor_pointer(view.get());
  check(at::equal(got, transposed.reshape({6})),
        "reshape of a tensor that is not contiguous differs from ATen's");
}

int main(int argc, char** argv) {
  if (argc > 2) {
    std::cerr << "usage: torchlean_elementwise_regression [LEAN_CASES.txt]\n";
    return 2;
  }
  const char* reference_path = argc == 2 ? argv[1] : "/dev/stdin";
  try {
    check(std::fesetround(FE_TONEAREST) == 0, "cannot set host round-to-nearest");
    lean_initialize_runtime_module();
    std::cout << "LibTorch headers: " << TORCH_VERSION << '\n';
    external_buffer_class_regression();
    control_getter_regressions();
    {
      at::NoGradGuard no_grad;
      fused_discriminators();
      negation_regressions();
      selection_regressions();
      activation_regressions();
      activation_limit_regressions();
      fused_activation_regressions();
      adam_regressions();
      host_step_environment_regressions();
      deterministic_reduction_regressions();
      ordered_reduction_regressions();
      running_mean_regressions();
      mean_updates_regressions();
      sharing_regressions();
      reshape_regressions();
      threshold_regressions();
      lean_primitive_parity(reference_path);
    }
    no_autograd_regressions();
    std::cout << "PASS: " << comparisons << " exact/EqUpToNaN comparisons; "
              << nan_payload_differences << " NaN encoding differences\n";
    return 0;
  } catch (const std::exception& error) {
    observing_export = false;
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
  }
}
