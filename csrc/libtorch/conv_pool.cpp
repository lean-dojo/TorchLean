// Convolution and pooling over TorchLean CUDA buffers: grouped and transposed convolutions and
// max, average and smooth max pools, each with its explicit backward call.
#include "torchlean_libtorch.h"
#include "replay.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <tuple>
#include <vector>

// The ATen schemas we call are in schemas.h, and the build checks them against the torch it
// builds with.
// Backward calls return explicit cotangents to the Lean tape and record no autograd graph.

namespace torchlean __attribute__((visibility("hidden"))) {
namespace conv_pool {

// The LibTorch backend follows PyTorch's convolution and pooling families: one, two, or three
// spatial dimensions. Lean specifies higher ranks too, and the native backend does not emulate
// kernels that LibTorch does not provide.
constexpr size_t kMaxSpatialRank = 3;

// The extent of a pooled axis, `Shape.poolExtent`: windows of `k` cells spaced by `dilation`,
// moved by `stride` over the axis padded by `low` and `high`, in floor mode or in ceil mode, where
// a last window that starts in the high padding is dropped. An empty axis or kernel and padding
// beyond half the kernel give no window.
static uint32_t pool_extent(uint64_t in, uint64_t k, uint64_t stride, uint64_t low,
                            uint64_t high, uint64_t dilation, bool ceil) {
  torchlean::require(stride != 0, "LibTorch conv/pool: stride must be > 0");
  if (in == 0 || k == 0 || low > k / 2 || high > k / 2) return 0;
  const uint64_t extent = dilation * (k - 1) + 1, padded = in + low + high;
  uint64_t count;
  if (ceil) {
    if (padded + (stride - 1) < extent) return 0;
    count = (padded + (stride - 1) - extent) / stride + 1;
    if ((count - 1) * stride >= in + low) --count;
  } else {
    if (padded < extent) return 0;
    count = (padded - extent) / stride + 1;
  }
  torchlean::require(count <= UINT32_MAX, "LibTorch conv/pool: pool extent overflow");
  return static_cast<uint32_t>(count);
}

// Validate in the input dtype: a finite nonzero host coefficient can overflow or
// underflow when a binary32 buffer requires conversion.
static double checked_smoothmax_beta(double beta, ScalarType dtype, const char* msg) {
  const double betaF = rounded(beta, dtype);
  torchlean::require(std::isfinite(betaF) && betaF != 0.0f, msg);
  return betaF;
}

// Floor and ceiling division for b > 0.
static int64_t floor_div_i64(int64_t a, int64_t b) {
  const int64_t q = a / b;
  return (a % b != 0 && a < 0) ? q - 1 : q;
}

static int64_t ceil_div_i64(int64_t a, int64_t b) { return -floor_div_i64(-a, b); }

using Shape = std::vector<int64_t>;
using Gradients = std::tuple<Tensor, Tensor, Tensor>;

// The number of positions of spatial extents, which may exceed an ATen size (see `Geometry`).
static size_t spatial_volume(const Shape& shape) {
  return checked_volume(shape, SIZE_MAX, require);
}

static Shape with_channels(int64_t channels, const Shape& spatial) {
  Shape shape{channels};
  shape.insert(shape.end(), spatial.begin(), spatial.end());
  return shape;
}

// `(samples, channels, spatial...)`: a batch of channel-first samples.
static Shape with_samples(int64_t samples, int64_t channels, const Shape& spatial) {
  Shape shape{samples, channels};
  shape.insert(shape.end(), spatial.begin(), spatial.end());
  return shape;
}

// `padding` is the padding before each axis and `padding_high` the padding after it; with the
// dilation, ceil mode and, for an average, whether the divisor counts padding cells, the geometry
// is the whole `Shape.Window` of a pool. Transposed convolutions have their own geometry
// (`TransposedGeometry`).
struct Geometry {
  Shape input, kernel, stride, padding, output, padding_high, dilation;
  size_t kernel_volume, output_volume;
  bool ceil = false, include_pad = true;

  Geometry(Shape in, Shape k, Shape s, Shape p, Shape high = {}, Shape dil = {},
           bool ceil_mode = false, bool count_include_pad = true)
      : input(std::move(in)), kernel(std::move(k)),
        stride(std::move(s)), padding(std::move(p)), padding_high(std::move(high)),
        dilation(std::move(dil)), ceil(ceil_mode), include_pad(count_include_pad) {
    require(!input.empty() && input.size() <= kMaxSpatialRank,
            "torchlean conv/pool: spatial rank must be one, two, or three");
    if (padding_high.empty()) padding_high = padding;
    if (dilation.empty()) dilation.assign(input.size(), 1);
    require(kernel.size() == input.size() && stride.size() == input.size() &&
                padding.size() == input.size() && padding_high.size() == input.size() &&
                dilation.size() == input.size(),
            "torchlean conv/pool: array rank mismatch");
    for (size_t axis = 0; axis < input.size(); ++axis) {
      require(input[axis] >= 0 && input[axis] <= UINT32_MAX &&
                  kernel[axis] > 0 && kernel[axis] <= UINT32_MAX &&
                  stride[axis] > 0 && stride[axis] <= UINT32_MAX &&
                  padding[axis] >= 0 && padding[axis] <= UINT32_MAX &&
                  padding_high[axis] >= 0 && padding_high[axis] <= UINT32_MAX &&
                  dilation[axis] > 0 && dilation[axis] <= UINT32_MAX,
              "torchlean conv/pool: invalid spatial dimension, kernel, stride, padding or "
              "dilation");
      output.push_back(pool_extent(input[axis], kernel[axis], stride[axis], padding[axis],
                                   padding_high[axis], dilation[axis], ceil));
    }
    // Validate spatial products even when a channel count subsequently makes the buffer empty.
    // Keep these unsigned: zero-channel buffers can carry larger spatial metadata than
    // a nonempty ATen tensor can represent. Validate actual buffer sizes separately.
    spatial_volume(input);
    kernel_volume = spatial_volume(kernel);
    output_volume = spatial_volume(output);
  }

  bool symmetric() const { return padding == padding_high; }
  bool unit_dilation() const {
    return std::all_of(dilation.begin(), dilation.end(), [](int64_t d) { return d == 1; });
  }
};

// For one kernel offset, valid input/output pairs form a Cartesian product of intervals.
// Strided views express that product without allocating an im2col tensor or device index grid.
// The cell of kernel coordinate `k` of output `o` lies at `o * stride + k * dilation` of the padded
// input, which is position `o * stride + k * dilation - padding` of the input; with `padded` the
// base is the padded input itself (`Geometry::padded_input`), whose cells an average's
// `count_include_pad` divisor counts.
struct Window {
  Shape first, last, base_first, base_last, step;
  int64_t elements = 1;

  Window(const Shape& base, const Shape& windows, const Geometry& g, size_t offset,
         bool padded = false)
      : step(g.stride) {
    Shape coordinate(g.kernel.size());
    for (size_t a = g.kernel.size(); a-- > 0;) {
      coordinate[a] = offset % g.kernel[a];
      offset /= g.kernel[a];
    }
    for (size_t a = 0; a < base.size(); ++a) {
      const int64_t shift = coordinate[a] * g.dilation[a] - (padded ? 0 : g.padding[a]);
      const int64_t lo = std::max<int64_t>(0, ceil_div_i64(-shift, g.stride[a]));
      const int64_t hi = std::min<int64_t>(
          windows[a], floor_div_i64(base[a] - 1 - shift, g.stride[a]) + 1);
      if (hi <= lo) {
        elements = 0;
        return;
      }
      first.push_back(lo);
      last.push_back(hi);
      base_first.push_back(lo * g.stride[a] + shift);
      base_last.push_back((hi - 1) * g.stride[a] + shift + 1);
      elements *= hi - lo;
    }
  }

  Tensor base_view(Tensor value) const {
    for (size_t a = 0; a < first.size(); ++a)
      value = aten<"slice.Tensor">(value, a + 1, base_first[a], base_last[a], step[a]);
    return value;
  }

  Tensor window_view(Tensor value) const {
    for (size_t a = 0; a < first.size(); ++a)
      value = aten<"slice.Tensor">(value, a + 1, first[a], last[a]);
    return value;
  }

};

// The geometry of a transposed convolution (`Shape.convTranspose`): per spatial axis the input
// extent, kernel extent, stride, padding before and after, output padding and dilation; `full` is
// the extent without padding, `(n - 1) * stride + dilation * (kernel - 1) + 1`, and `output` the
// extent `full + outputPadding - padLow - padHigh` in `Nat` (each subtraction saturating), `0`
// for an empty input or kernel axis.
struct TransposedGeometry {
  Shape input, kernel, stride, pad_low, pad_high, output_padding, dilation, full, output;
  size_t output_volume = 1;
  bool symmetric = true;  // padLow = padHigh and no output padding on every axis

  TransposedGeometry(Shape in, Shape k, Shape s, Shape lo, Shape hi, Shape op, Shape d)
      : input(std::move(in)), kernel(std::move(k)), stride(std::move(s)), pad_low(std::move(lo)),
        pad_high(std::move(hi)), output_padding(std::move(op)), dilation(std::move(d)) {
    const size_t rank = input.size();
    require(rank >= 1 && rank <= kMaxSpatialRank,
            "torchlean conv transpose: spatial rank must be one, two, or three");
    require(kernel.size() == rank && stride.size() == rank && pad_low.size() == rank &&
                pad_high.size() == rank && output_padding.size() == rank && dilation.size() == rank,
            "torchlean conv transpose: array rank mismatch");
    for (size_t a = 0; a < rank; ++a) {
      for (int64_t v : {input[a], kernel[a], stride[a], pad_low[a], pad_high[a], output_padding[a],
                        dilation[a]})
        require(v >= 0 && v <= UINT32_MAX, "torchlean conv transpose: invalid geometry");
      require(kernel[a] > 0 && stride[a] > 0 && dilation[a] > 0,
              "torchlean conv transpose: kernel, stride and dilation must be positive");
      // Each factor is at most UINT32_MAX, so the extent is computed without overflow in 128 bits.
      const __int128 wide = input[a] == 0
          ? 0
          : static_cast<__int128>(input[a] - 1) * stride[a] +
                static_cast<__int128>(dilation[a]) * (kernel[a] - 1) + 1;
      require(wide <= static_cast<__int128>(UINT32_MAX) * 4,
              "torchlean conv transpose: output extent overflow");
      const int64_t f = static_cast<int64_t>(wide);
      const int64_t after_low = std::max<int64_t>(0, f + output_padding[a] - pad_low[a]);
      const int64_t out = input[a] == 0 ? 0 : std::max<int64_t>(0, after_low - pad_high[a]);
      require(out <= UINT32_MAX, "torchlean conv transpose: output extent overflow");
      full.push_back(f);
      output.push_back(out);
      symmetric = symmetric && pad_low[a] == pad_high[a] && output_padding[a] == 0;
    }
    output_volume = spatial_volume(output);
  }

  // ATen's (and TorchLean's) transposed-convolution weight layout
  // `(in_channels, out_channels / groups, kernel...)`.
  Shape kernel_shape(int64_t in_channels, int64_t out_channels, int64_t groups) const {
    Shape shape{in_channels, out_channels / groups};
    shape.insert(shape.end(), kernel.begin(), kernel.end());
    return shape;
  }
};

// The view of `value` (`(samples, channels, spatial...)`) at the cells `start[a] ..
// start[a] + extent[a]` of every spatial axis.
static Tensor spatial_window(Tensor value, const Shape& start, const Shape& extent) {
  for (size_t a = 0; a < start.size(); ++a)
    value = aten<"narrow">(value, static_cast<int64_t>(a + 2), start[a], extent[a]);
  return value;
}

// Every spatial axis extended by its output padding: `full + outputPadding` cells.
static Shape padded_extent(const TransposedGeometry& g) {
  Shape shape;
  for (size_t a = 0; a < g.full.size(); ++a) shape.push_back(g.full[a] + g.output_padding[a]);
  return shape;
}

// The bias at every output entry of a batch; without input channels every window is empty, so
// each output is the empty sum `+0` plus the bias, which is `+0` for a `-0` bias.
static Tensor bias_output(const Tensor& bias, const TransposedGeometry& g, int64_t samples,
                          int64_t channels) {
  Shape singleton(g.input.size() + 2, 1);
  singleton[1] = channels;
  return add(aten<"zeros">(with_samples(samples, channels, g.output), options(bias)),
             torchlean::reshape(bias, singleton));
}

// The transposed convolution of a batch of `samples` channel-first samples, as one ATen call.
// Symmetric padding without output padding is ATen's own padding; otherwise the unpadded
// product (extent `full`) is placed on zeros extended by the output padding, cut from `padLow`
// to the output extent, and the bias added.
static Tensor transposed_convolution_forward(
    const Tensor& input, const Tensor& kernel, const Tensor& bias, const TransposedGeometry& g,
    int64_t samples, int64_t in_channels, int64_t out_channels, int64_t groups) {
  if (samples == 0 || out_channels == 0 || g.output_volume == 0)
    return aten<"empty.memory_format">({0}, options(input));
  if (input.numel() == 0) return bias_output(bias, g, samples, out_channels);
  const auto x = torchlean::reshape(input, with_samples(samples, in_channels, g.input));
  const auto w = torchlean::reshape(kernel, g.kernel_shape(in_channels, out_channels, groups));
  const Shape zeros(g.input.size(), 0);
  if (g.symmetric)
    return aten<"convolution">(x, w, bias, g.stride, g.pad_low, g.dilation,
                               /*transposed=*/true, zeros, groups);
  const auto unpadded = aten<"convolution">(
      x, w, aten<"zeros">({out_channels}, options(bias)), g.stride, zeros, g.dilation,
      /*transposed=*/true, zeros, groups);
  auto extended = aten<"zeros">(with_samples(samples, out_channels, padded_extent(g)),
                                options(unpadded));
  add_(spatial_window(extended, zeros, g.full), unpadded);
  Shape singleton(g.input.size() + 2, 1);
  singleton[1] = out_channels;
  return add(aten<"contiguous">(spatial_window(extended, g.pad_low, g.output)),
             torchlean::reshape(bias, singleton));
}

// The kernel (bit 0 of `need`), bias (bit 1) and input (bit 2) gradients of a batch, as one ATen
// call: the kernel and bias gradients are summed over the samples by ATen's reductions. An
// unrequested one is an empty buffer, and ATen's output mask computes only the requested ones. Outside the symmetric case the output gradient
// is placed back at `padLow` on zeros of the extended extent, and its first `full` cells are the
// gradient of the unpadded product.
static Gradients transposed_convolution_backward(
    const Tensor& input, const Tensor& kernel, const Tensor& gradient, const TransposedGeometry& g,
    int64_t samples, int64_t in_channels, int64_t out_channels, int64_t groups, uint32_t need) {
  const bool want_kernel = need & 1u, want_bias = need & 2u, want_input = need & 4u;
  std::vector<int64_t> reduced{0};
  for (size_t a = 0; a < g.input.size(); ++a) reduced.push_back(static_cast<int64_t>(a + 2));
  const auto bias_gradient = [&] {
    return gradient.numel() == 0
        ? aten<"zeros">({out_channels}, options(gradient))
        : aten<"sum.dim_IntList">(
              torchlean::reshape(gradient, with_samples(samples, out_channels, g.output)), reduced);
  };
  if (gradient.numel() == 0 || input.numel() == 0 || kernel.numel() == 0)
    return {want_kernel ? aten<"zeros_like">(kernel) : no_entries(kernel),
            want_bias ? bias_gradient() : no_entries(gradient),
            want_input ? aten<"zeros_like">(input) : no_entries(input)};
  const auto x = torchlean::reshape(input, with_samples(samples, in_channels, g.input));
  const auto w = torchlean::reshape(kernel, g.kernel_shape(in_channels, out_channels, groups));
  const auto grad = torchlean::reshape(gradient, with_samples(samples, out_channels, g.output));
  const Shape zeros(g.input.size(), 0), bias_shape{out_channels};
  if (g.symmetric) {
    const auto result = aten<"convolution_backward">(
        grad, x, w, bias_shape, g.stride, g.pad_low, g.dilation, /*transposed=*/true, zeros,
        groups, std::array<bool, 3>{want_input, want_kernel, want_bias});
    // ATen returns (input, weight, bias), and the Lean ABI is (weight, bias, input).
    return {want_kernel ? std::get<1>(result) : no_entries(kernel),
            want_bias ? std::get<2>(result) : no_entries(gradient),
            want_input ? std::get<0>(result) : no_entries(input)};
  }
  auto extended = aten<"zeros">(with_samples(samples, out_channels, padded_extent(g)),
                                options(grad));
  add_(spatial_window(extended, g.pad_low, g.output), grad);
  const auto unpadded = aten<"contiguous">(spatial_window(extended, zeros, g.full));
  const auto result = aten<"convolution_backward">(
      unpadded, x, w, bias_shape, g.stride, zeros, g.dilation, /*transposed=*/true, zeros, groups,
      std::array<bool, 3>{want_input, want_kernel, false});
  return {want_kernel ? std::get<1>(result) : no_entries(kernel),
          want_bias ? bias_gradient() : no_entries(gradient),
          want_input ? std::get<0>(result) : no_entries(input)};
}

// The arguments of ATen's pools, which pad both sides alike: `Geometry::symmetric`, and for an
// average unit dilation (`aten_pool`).
struct PoolArguments {
  Shape kernel, stride, padding, dilation, explicit_padding;
  explicit PoolArguments(const Geometry& g, bool average = false)
      : kernel(g.kernel), stride(g.stride), padding(g.padding), dilation(g.dilation) {
    // avg_pool3d rejects a small unpadded input even when its padded windows are valid.
    // Materializing those zeros keeps the full-window divisor and uses the same ATen operator.
    if (average && kernel.size() == 3) {
      bool small = false;
      for (size_t axis = 0; axis < kernel.size(); ++axis)
        small = small || g.input[axis] < kernel[axis];
      if (small) {
        for (size_t axis = kernel.size(); axis-- > 0;) {
          explicit_padding.push_back(padding[axis]);
          explicit_padding.push_back(padding[axis]);
        }
        padding.assign(kernel.size(), 0);
      }
    }
    // ATen exposes 1-D pooling backward through its 2-D operators.
    if (kernel.size() == 1) {
      kernel.insert(kernel.begin(), 1);
      stride.insert(stride.begin(), 1);
      padding.insert(padding.begin(), 0);
      dilation.insert(dilation.begin(), 1);
    }
  }
  Tensor batched(const Tensor& x, const Geometry& g) const {
    return g.input.size() == 1 ? aten<"unsqueeze">(aten<"unsqueeze">(x, 0), 2)
                               : aten<"unsqueeze">(x, 0);
  }
  Tensor unbatched(const Tensor& x, const Geometry& g) const {
    return g.input.size() == 1 ? aten<"squeeze.dim">(aten<"squeeze.dim">(x, 0), 1)
                               : aten<"squeeze.dim">(x, 0);
  }
};

static std::tuple<Tensor, Tensor> max_pool_with_indices(
    const Tensor& x, const Geometry& g) {
  const PoolArguments args(g);
  const auto pool = [&](const Tensor& t) {
    const auto input = args.batched(t, g);
    const auto result = g.input.size() == 3
        ? aten<"max_pool3d_with_indices">(input, args.kernel, args.stride, args.padding,
                                          args.dilation, g.ceil)
        : aten<"max_pool2d_with_indices">(input, args.kernel, args.stride, args.padding,
                                          args.dilation, g.ceil);
    return std::make_tuple(args.unbatched(std::get<0>(result), g),
                           args.unbatched(std::get<1>(result), g));
  };
  const auto [value, index] = pool(x);
  // ATen keeps the first of a `-0` and `0` tie. The IEEE 754-2019 `maximum` is `0`, as in
  // `Tensor.pool.isWinner`, so a window whose maximum is zero and that holds a `0` selects its
  // first `0`.
  const auto positive_zero =
      aten<"logical_and">(aten<"eq.Tensor">(x, scalar_for(x, std::int64_t{0})),
                          aten<"logical_not">(aten<"signbit">(x)));
  const auto [has_positive_zero, positive_index] =
      pool(aten<"to.dtype">(positive_zero, x.scalar_type()));
  const auto take = aten<"logical_and">(
      aten<"eq.Tensor">(value, scalar_for(value, std::int64_t{0})),
      aten<"eq.Tensor">(has_positive_zero, scalar_for(has_positive_zero, std::int64_t{1})));
  return {where(take, aten<"zeros_like">(value), value),
          where(take, positive_index, index)};
}

// Whether ATen's average pools take the geometry: both sides padded alike, unit dilation, and
// not a small 3-D input that `PoolArguments` pads explicitly in ceil mode or without counted
// padding, where explicit zeros would change ATen's ceil-mode rule or its divisor.
static bool aten_average(const Geometry& g) {
  if (!g.symmetric() || !g.unit_dilation()) return false;
  if (g.input.size() == 3 && (g.ceil || !g.include_pad))
    for (size_t axis = 0; axis < 3; ++axis)
      if (g.input[axis] < g.kernel[axis]) return false;
  return true;
}

// The pools ATen does not take (padding that differs between the two sides of an axis, and a
// dilated average) run one step per kernel offset in row-major order over strided views. A window
// sum therefore adds its input cells to zero in `Tensor.poolSum`'s order (a padding cell adds `+0`
// to a sum that is never `-0`, which changes nothing), and a maximum folds `pool.isWinner` in
// `Tensor.poolSelect`'s order. The pullbacks run the offsets in reverse: the windows that hold an
// input cell at offset `k` have outputs `(cell + padding - k * dilation) / stride`, which decrease
// as `k` grows along every axis, so each input cell receives its cotangents in row-major output
// order, from zero, as `Tensor.poolBackward` adds them.

// The divisor of every window of an average, `Tensor.poolCount`, as a `(1, output...)` integer
// tensor on the device of `like`: the window's input cells, or with `include_pad` its cells in the
// padded input. The counts are integers, so none is rounded in a narrow dtype (`divide_by_counts`).
static Tensor window_counts(const Geometry& g, const Tensor& like) {
  const auto count = aten<"zeros">(with_channels(1, g.output), options(like).dtype(kLong));
  const auto ones = aten<"ones_like">(count);
  Shape padded = g.input;
  for (size_t axis = 0; axis < padded.size(); ++axis)
    padded[axis] += g.padding[axis] + g.padding_high[axis];
  for (size_t k = 0; k < g.kernel_volume; ++k) {
    const Window window(g.include_pad ? padded : g.input, g.output, g, k, g.include_pad);
    if (window.elements != 0) add_(window.window_view(count), window.window_view(ones));
  }
  return count;
}

static Tensor window_average(const Tensor& x, const Geometry& g) {
  const auto sum = aten<"zeros">(with_channels(x.size(0), g.output), options(x));
  for (size_t k = 0; k < g.kernel_volume; ++k) {
    const Window window(g.input, g.output, g, k);
    if (window.elements != 0) add_(window.window_view(sum), window.base_view(x));
  }
  // The kernel volume bounds every count; from 2^29 on the largest count is read (`count_bound`).
  const auto counts = window_counts(g, x);
  return divide_by_counts(
      sum, counts,
      count_bound(counts, g.kernel_volume, x.scalar_type(), "average pool: a count bound read"));
}

static Tensor window_average_backward(const Tensor& grad, const Geometry& g, int64_t channels) {
  const auto counts = window_counts(g, grad);
  const auto share = divide_by_counts(
      grad, counts,
      count_bound(counts, g.kernel_volume, grad.scalar_type(),
                  "average pool pullback: a count bound read"));
  const auto dx = aten<"zeros">(with_channels(channels, g.input), options(grad));
  for (size_t k = g.kernel_volume; k-- > 0;) {
    const Window window(g.input, g.output, g, k);
    if (window.elements != 0) add_(window.base_view(dx), window.window_view(share));
  }
  return dx;
}

// The maximum of every window and the kernel offset of the cell it selects, `-1` for a window of
// padding only, whose maximum is zero: the first input cell in row-major order that
// `pool.isWinner` keeps against the cells before it (a larger value, `0` over `-0`, a NaN over
// anything, and a later NaN over an earlier one).
static std::tuple<Tensor, Tensor> window_maximum(const Tensor& x, const Geometry& g) {
  const auto shape = with_channels(x.size(0), g.output);
  const auto best = aten<"zeros">(shape, options(x));
  const auto chosen =
      full(shape, std::int64_t{-1}, options(x).dtype(kLong));
  for (size_t k = 0; k < g.kernel_volume; ++k) {
    const Window window(g.input, g.output, g, k);
    if (window.elements == 0) continue;
    const auto v = window.base_view(x);
    const auto b = window.window_view(best), c = window.window_view(chosen);
    const auto first = aten<"eq.Tensor">(c, scalar_for(c, std::int64_t{-1}).tensor);
    const auto tie = aten<"logical_and">(
        aten<"logical_not">(aten<"gt.Tensor">(b, v)),
        aten<"logical_or">(
            aten<"isnan">(v),
            aten<"logical_and">(aten<"eq.Tensor">(b, b),
                                aten<"logical_and">(aten<"signbit">(b),
                                                    aten<"logical_not">(aten<"signbit">(v))))));
    const auto wins = aten<"logical_or">(
        first, aten<"logical_or">(aten<"gt.Tensor">(v, b), tie));
    aten<"copy_">(b, where(wins, v, b));
    aten<"copy_">(c, where(wins, scalar_for(c, static_cast<std::int64_t>(k)), c));
  }
  return {best, chosen};
}

static Tensor window_maximum_backward(const Tensor& x, const Tensor& grad, const Geometry& g) {
  const auto chosen = std::get<1>(window_maximum(x, g));
  const auto dx = aten<"zeros_like">(x);
  for (size_t k = g.kernel_volume; k-- > 0;) {
    const Window window(g.input, g.output, g, k);
    if (window.elements == 0) continue;
    const auto c = window.window_view(chosen);
    const auto mask = aten<"eq.Tensor">(c, scalar_for(c, static_cast<std::int64_t>(k)).tensor);
    add_(window.base_view(dx), where(mask, window.window_view(grad), scalar_for(grad, 0.0)));
  }
  return dx;
}

static Tensor max_pool_forward(const Tensor& input, const Geometry& g, int64_t channels) {
  if (channels == 0 || g.output_volume == 0)
    return aten<"empty.memory_format">({0}, options(input));
  const auto x = torchlean::reshape(input, with_channels(channels, g.input));
  return std::get<0>(g.symmetric() ? max_pool_with_indices(x, g) : window_maximum(x, g));
}

static Tensor max_pool_backward(
    const Tensor& input, const Tensor& gradient, const Geometry& g, int64_t channels) {
  if (gradient.numel() == 0) return aten<"zeros_like">(input);
  const auto x = torchlean::reshape(input, with_channels(channels, g.input));
  const auto grad = torchlean::reshape(gradient, with_channels(channels, g.output));
  if (!g.symmetric()) return window_maximum_backward(x, grad, g);
  const PoolArguments args(g);
  const auto indices = args.batched(std::get<1>(max_pool_with_indices(x, g)), g);
  const auto dy = args.batched(grad, g), source = args.batched(x, g);
  const auto result = g.input.size() == 3
      ? aten<"max_pool3d_with_indices_backward">(
            dy, source, args.kernel, args.stride, args.padding, args.dilation, g.ceil, indices)
      : aten<"max_pool2d_with_indices_backward">(
            dy, source, args.kernel, args.stride, args.padding, args.dilation, g.ceil, indices);
  return args.unbatched(result, g);
}

static Tensor avg_pool_forward(const Tensor& input, const Geometry& g, int64_t channels) {
  if (channels == 0 || g.output_volume == 0)
    return aten<"empty.memory_format">({0}, options(input));
  const auto x = torchlean::reshape(input, with_channels(channels, g.input));
  if (!aten_average(g)) return window_average(x, g);
  const PoolArguments args(g, true);
  auto source = args.batched(x, g);
  if (!args.explicit_padding.empty())
    source = zero_pad(source, args.explicit_padding);
  const auto result = g.input.size() == 3
      ? aten<"avg_pool3d">(source, args.kernel, args.stride, args.padding, g.ceil, g.include_pad,
                           std::nullopt)
      : aten<"avg_pool2d">(source, args.kernel, args.stride, args.padding, g.ceil, g.include_pad,
                           std::nullopt);
  return args.unbatched(result, g);
}

static Tensor avg_pool_backward(
    const Tensor& gradient, const Geometry& g, int64_t channels) {
  const auto count = element_count(with_channels(channels, g.input));
  if (gradient.numel() == 0) return aten<"zeros">({count}, options(gradient));
  const auto grad = torchlean::reshape(gradient, with_channels(channels, g.output));
  if (!aten_average(g)) return window_average_backward(grad, g, channels);
  const PoolArguments args(g, true);
  // The upstream backward needs the input's shape, but never its values.
  auto input_shape = with_channels(channels, g.input);
  if (!args.explicit_padding.empty())
    for (size_t axis = 0; axis < g.input.size(); ++axis)
      input_shape[axis + 1] += 2 * g.padding[axis];
  const auto source =
      args.batched(aten<"empty.memory_format">(input_shape, options(grad)), g);
  const auto dy = args.batched(grad, g);
  auto result = g.input.size() == 3
      ? aten<"avg_pool3d_backward">(
            dy, source, args.kernel, args.stride, args.padding, g.ceil, g.include_pad,
            std::nullopt)
      : aten<"avg_pool2d_backward">(
            dy, source, args.kernel, args.stride, args.padding, g.ceil, g.include_pad,
            std::nullopt);
  if (!args.explicit_padding.empty())
    for (size_t axis = 0; axis < g.input.size(); ++axis)
      result = aten<"narrow">(result, axis + 2, g.padding[axis], g.input[axis]);
  return args.unbatched(result, g);
}

// Widen before subtraction, not before scaling each operand. The latter loses nearby
// differences, and a narrow subtraction can overflow for finite inputs of opposite signs.
static Tensor smooth_pool_exp(const Tensor& values, const Tensor& shift, double beta) {
  const auto dtype = values.scalar_type();
  if (dtype == kHalf || dtype == kBFloat16 || dtype == kFloat) {
    const auto difference =
        sub(aten<"to.dtype">(values, kDouble), aten<"to.dtype">(shift, kDouble));
    return aten<"to.dtype">(
        aten<"exp">(aten<"mul.Tensor">(difference, scalar_for(difference, beta))), dtype);
  }
  const auto difference = sub(values, shift);
  return aten<"exp">(aten<"mul.Tensor">(difference, scalar_for(difference, beta)));
}

// The window pivots (maxima for positive beta, minima otherwise) and the sums of exponentials
// shifted by them. With zero_infinite_pivot, as Tensor.smoothMaxPoolShift, an infinite pivot
// shifts by zero instead, where inf - inf would be NaN, and the first result is that shift.
static std::tuple<Tensor, Tensor> smooth_pool_statistics(
    const Tensor& x, const Geometry& g, double beta, bool zero_infinite_pivot) {
  const auto output_shape = with_channels(x.size(0), g.output);
  auto pivot = full(output_shape, beta > 0 ? -std::numeric_limits<float>::infinity()
                                         : std::numeric_limits<float>::infinity(), options(x));
  auto values = aten<"zeros">(output_shape, options(x));
  // Padding contributes the literal value zero, including to the pivot and denominator.
  for (size_t k = 0; k < g.kernel_volume; ++k) {
    aten<"zero_">(values);
    const Window window(g.input, g.output, g, k);
    if (window.elements != 0) aten<"copy_">(window.window_view(values), window.base_view(x));
    pivot = beta > 0 ? aten<"fmax">(pivot, values) : aten<"fmin">(pivot, values);
  }
  const auto shift = zero_infinite_pivot
      ? where(aten<"isinf">(pivot), aten<"zeros_like">(pivot), pivot) : pivot;
  auto denominator = aten<"zeros_like">(shift);
  for (size_t k = 0; k < g.kernel_volume; ++k) {
    aten<"zero_">(values);
    const Window window(g.input, g.output, g, k);
    if (window.elements != 0) aten<"copy_">(window.window_view(values), window.base_view(x));
    add_(denominator, smooth_pool_exp(values, shift, beta));
  }
  return {shift, denominator};
}

static Tensor smooth_pool_forward(
    const Tensor& input, const Geometry& g, int64_t channels, double beta) {
  // The forward ABI does not check beta when the output is empty.
  if (channels == 0 || g.output_volume == 0)
    return aten<"empty.memory_format">({0}, options(input));
  const double b = checked_smoothmax_beta(beta, input.scalar_type(),
                                         "torchlean smooth pool: beta must be finite and nonzero");
  const auto x = torchlean::reshape(input, with_channels(channels, g.input));
  const auto statistics = smooth_pool_statistics(x, g, b, true);
  // ATen's CUDA division by a CPU scalar multiplies by the scalar's rounded reciprocal, which
  // overflows at a subnormal `beta` such as binary32 `2^-149`, so a window whose sum is 1 would
  // give `0 * inf`, NaN. A device tensor divisor divides once, as `Tensor.smoothMaxPool` does.
  return add(std::get<0>(statistics), aten<"div.Tensor">(aten<"log">(std::get<1>(statistics)),
                                                      scalar_tensor(b, options(x))));
}

static Tensor smooth_pool_backward(
    const Tensor& input, const Tensor& gradient,
    const Geometry& g, int64_t channels, double beta) {
  const double b = checked_smoothmax_beta(beta, input.scalar_type(),
                                         "torchlean smooth pool: beta must be finite and nonzero");
  if (gradient.numel() == 0) return aten<"zeros_like">(input);
  const auto x = torchlean::reshape(input, with_channels(channels, g.input));
  const auto grad = torchlean::reshape(gradient, with_channels(channels, g.output));
  const auto statistics = smooth_pool_statistics(x, g, b, false);
  auto dx = aten<"zeros_like">(x);
  for (size_t k = 0; k < g.kernel_volume; ++k) {
    const Window window(g.input, g.output, g, k);
    if (window.elements == 0) continue;
    const auto numerator = smooth_pool_exp(window.base_view(x),
        window.window_view(std::get<0>(statistics)), b);
    const auto weight =
        aten<"div.Tensor">(numerator, window.window_view(std::get<1>(statistics)));
    add_(window.base_view(dx), aten<"mul.Tensor">(window.window_view(grad), weight));
  }
  return dx;
}

static Geometry read_geometry(b_lean_obj_arg input, b_lean_obj_arg kernel,
                              b_lean_obj_arg stride, b_lean_obj_arg padding) {
  for (auto object : {input, kernel, stride, padding})
    require(lean_is_array(object), "torchlean conv/pool: expected shape arrays");
  return Geometry(dimensions(input, "torchlean conv/pool: bad input dimension"),
                  dimensions(kernel, "torchlean conv/pool: bad kernel dimension"),
                  dimensions(stride, "torchlean conv/pool: bad stride"),
                  dimensions(padding, "torchlean conv/pool: bad padding"));
}

static Tensor checked_tensor(b_lean_obj_arg object, const Shape& shape) {
  auto value = tensor(object);
  require(value.numel() == element_count(shape), "torchlean conv/pool: buffer size mismatch");
  return value;
}

static lean_obj_res transposed_convolution_ffi(
    b_lean_obj_arg input, b_lean_obj_arg kernel, b_lean_obj_arg bias_or_gradient,
    b_lean_obj_arg spatial, b_lean_obj_arg kernel_spatial, b_lean_obj_arg stride,
    b_lean_obj_arg pad_low, b_lean_obj_arg pad_high, b_lean_obj_arg output_padding,
    b_lean_obj_arg dilation, uint32_t samples, uint32_t in_channels, uint32_t out_channels,
    uint32_t groups, bool backward, uint32_t need = 7) {
  return invoke([&]() -> lean_obj_res {
    for (auto object : {spatial, kernel_spatial, stride, pad_low, pad_high, output_padding,
                        dilation})
      require(lean_is_array(object), "torchlean conv transpose: expected shape arrays");
    const TransposedGeometry g(
        dimensions(spatial, "torchlean conv transpose: bad input dimension"),
        dimensions(kernel_spatial, "torchlean conv transpose: bad kernel dimension"),
        dimensions(stride, "torchlean conv transpose: bad stride"),
        dimensions(pad_low, "torchlean conv transpose: bad padding"),
        dimensions(pad_high, "torchlean conv transpose: bad padding"),
        dimensions(output_padding, "torchlean conv transpose: bad output padding"),
        dimensions(dilation, "torchlean conv transpose: bad dilation"));
    require(groups > 0 && in_channels % groups == 0 && out_channels % groups == 0,
            "torchlean conv transpose: groups must divide both channel counts");
    const auto& x = checked_tensor(input, with_samples(samples, in_channels, g.input));
    const auto& w = checked_tensor(kernel, g.kernel_shape(in_channels, out_channels, groups));
    const auto& other = checked_tensor(
        bias_or_gradient,
        backward ? with_samples(samples, out_channels, g.output) : Shape{out_channels});
    // Check the output size even when this is a forward call with no output buffer yet.
    element_count(with_samples(samples, out_channels, g.output));
    if (!backward)
      return box(transposed_convolution_forward(x, w, other, g, samples, in_channels,
                                                out_channels, groups));
    const auto result = transposed_convolution_backward(x, w, other, g, samples, in_channels,
                                                        out_channels, groups, need);
    return product(std::get<0>(result), std::get<1>(result), std::get<2>(result));
  });
}

enum class Pool { maximum, average, smooth };

// The bits of a pool's `mode` word: ceil mode, and for an average whether the divisor counts
// padding cells (PyTorch's `count_include_pad`).
constexpr uint32_t kCeilMode = 1, kIncludePad = 2;

static lean_obj_res pooling_ffi(
    b_lean_obj_arg input, b_lean_obj_arg gradient, double beta,
    b_lean_obj_arg spatial, b_lean_obj_arg kernel, b_lean_obj_arg stride, b_lean_obj_arg padding,
    b_lean_obj_arg padding_high, b_lean_obj_arg dilation, uint32_t mode,
    uint32_t channels, Pool pool, bool backward) {
  return invoke([&]() -> lean_obj_res {
    for (auto object : {padding_high, dilation})
      require(lean_is_array(object), "torchlean conv/pool: expected shape arrays");
    const auto base = read_geometry(spatial, kernel, stride, padding);
    const Geometry g(base.input, base.kernel, base.stride, base.padding,
                     dimensions(padding_high, "torchlean conv/pool: bad padding"),
                     dimensions(dilation, "torchlean conv/pool: bad dilation"),
                     (mode & kCeilMode) != 0, (mode & kIncludePad) != 0);
    element_count(with_channels(channels, g.input));
    element_count(with_channels(channels, g.output));
    if (backward) {
      const auto& grad = checked_tensor(gradient, with_channels(channels, g.output));
      if (pool == Pool::average) return box(avg_pool_backward(grad, g, channels));
      const auto& x = checked_tensor(input, with_channels(channels, g.input));
      return box(pool == Pool::maximum ? max_pool_backward(x, grad, g, channels)
                                      : smooth_pool_backward(x, grad, g, channels, beta));
    }
    const auto& x = checked_tensor(input, with_channels(channels, g.input));
    if (pool == Pool::maximum) return box(max_pool_forward(x, g, channels));
    if (pool == Pool::average) return box(avg_pool_forward(x, g, channels));
    return box(smooth_pool_forward(x, g, channels, beta));
  });
}

}  // namespace conv_pool
}  // namespace torchlean

namespace {

using namespace torchlean;

// A grouped convolution over the spatial suffix of an input `(batch..., C, spatial...)` with
// PyTorch's packed kernel `(O, C / groups, window...)`, its padding before and after each axis and
// its dilation. The batch axes are folded into one.
struct GroupedConvolution {
  std::vector<int64_t> input, weight, stride, before, after, dilation, batched, output;
  int64_t groups = 1;
  bool symmetric = true;
};

GroupedConvolution grouped_convolution(
    b_lean_obj_arg input_dims, b_lean_obj_arg kernel_dims, b_lean_obj_arg strides,
    b_lean_obj_arg padding_before, b_lean_obj_arg padding_after, b_lean_obj_arg dilations,
    uint32_t groups) {
  GroupedConvolution c;
  c.input = io_dimensions(input_dims);
  c.weight = io_dimensions(kernel_dims);
  c.stride = io_dimensions(strides);
  c.before = io_dimensions(padding_before);
  c.after = io_dimensions(padding_after);
  c.dilation = io_dimensions(dilations);
  c.groups = groups;
  const size_t rank = c.stride.size();
  TORCHLEAN_CHECK(rank >= 1 && rank <= torchlean::conv_pool::kMaxSpatialRank,
                  "LibTorch conv: spatial rank must be one, two, or three");
  TORCHLEAN_CHECK(c.input.size() >= rank + 1 && c.weight.size() == rank + 2 &&
                  c.before.size() == rank && c.after.size() == rank && c.dilation.size() == rank,
                  "LibTorch conv: rank mismatch");
  const size_t channel_axis = c.input.size() - rank - 1;
  const int64_t in_channels = c.input[channel_axis], out_channels = c.weight[0];
  TORCHLEAN_CHECK(groups > 0 && in_channels % groups == 0 && out_channels % groups == 0 &&
                  c.weight[1] == in_channels / groups, "LibTorch conv: invalid channel groups");
  const int64_t batch = io_volume(std::vector<int64_t>(c.input.begin(),
                                                       c.input.begin() + channel_axis));
  TORCHLEAN_CHECK(batch <= UINT32_MAX, "LibTorch conv: batch exceeds ABI");
  c.batched = {batch};
  c.batched.insert(c.batched.end(), c.input.begin() + channel_axis, c.input.end());
  c.output = {batch, out_channels};
  for (size_t axis = 0; axis < rank; ++axis) {
    const auto k = c.weight[axis + 2];
    TORCHLEAN_CHECK(k > 0 && c.stride[axis] > 0 && c.dilation[axis] > 0,
                    "LibTorch conv: kernel, stride and dilation must be positive");
    // The dilated window's extent and the number of strided positions it fits in the padded axis.
    const uint64_t effective = static_cast<uint64_t>(k - 1) * c.dilation[axis] + 1;
    const uint64_t padded = static_cast<uint64_t>(c.batched[2 + axis]) + c.before[axis] +
                            c.after[axis];
    const uint64_t extent = padded < effective ? 0 : (padded - effective) / c.stride[axis] + 1;
    TORCHLEAN_CHECK(extent <= UINT32_MAX, "LibTorch conv: output dimension exceeds ABI");
    c.output.push_back(static_cast<int64_t>(extent));
    c.symmetric = c.symmetric && c.before[axis] == c.after[axis];
  }
  TORCHLEAN_CHECK(io_volume(c.output) <= UINT32_MAX, "LibTorch conv: output exceeds ABI");
  return c;
}

// The input with its zero padding: ATen pads symmetrically itself, so only an asymmetric padding,
// or the padding of an input without entries, is materialized, in `constant_pad_nd`'s
// last-axis-first order.
Tensor padded_input(const GroupedConvolution& c, const Tensor& x,
                    std::vector<int64_t>& padding) {
  if (c.symmetric && x.numel() != 0) {
    padding = c.before;
    return x;
  }
  std::vector<int64_t> pads;
  for (size_t axis = c.stride.size(); axis-- > 0;) {
    pads.push_back(c.before[axis]);
    pads.push_back(c.after[axis]);
  }
  padding.assign(c.stride.size(), 0);
  return zero_pad(x, pads);
}

// The input with all of its zero padding, materialized.
Tensor fully_padded(const GroupedConvolution& c, const Tensor& x) {
  std::vector<int64_t> pads;
  bool any = false;
  for (size_t axis = c.stride.size(); axis-- > 0;) {
    pads.push_back(c.before[axis]);
    pads.push_back(c.after[axis]);
    any = any || c.before[axis] != 0 || c.after[axis] != 0;
  }
  return any ? zero_pad(x, pads) : x;
}

// The shape `(groups, batch, windows..., C / groups, kernel...)` of the windows of a convolution:
// for each feature group and batch element, one row per output position, holding the group's
// input features under the kernel in the kernel's row-major order.
std::vector<int64_t> window_shape(const GroupedConvolution& c) {
  std::vector<int64_t> shape{c.groups, c.batched[0]};
  shape.insert(shape.end(), c.output.begin() + 2, c.output.end());
  shape.insert(shape.end(), c.weight.begin() + 1, c.weight.end());
  return shape;
}

// The axes of `(batch, groups, C / groups, windows..., kernel...)` in the order of `window_shape`.
std::vector<int64_t> window_order(size_t rank) {
  std::vector<int64_t> order{1, 0};
  for (size_t axis = 0; axis < rank; ++axis) order.push_back(static_cast<int64_t>(3 + axis));
  order.push_back(2);
  for (size_t axis = 0; axis < rank; ++axis) order.push_back(static_cast<int64_t>(3 + rank + axis));
  return order;
}

// The shape `(batch, groups, C / groups, windows..., kernel...)`.
std::vector<int64_t> window_grid(const GroupedConvolution& c) {
  std::vector<int64_t> shape{c.batched[0], c.groups, c.weight[1]};
  shape.insert(shape.end(), c.output.begin() + 2, c.output.end());
  shape.insert(shape.end(), c.weight.begin() + 2, c.weight.end());
  return shape;
}

// The bias gradient: the output gradient summed over every axis but the feature axis.
Tensor bias_gradient(const Tensor& gradient, const GroupedConvolution& c) {
  if (gradient.numel() == 0) return aten<"zeros">({c.weight[0]}, options(gradient));
  std::vector<int64_t> axes{0};
  for (size_t axis = 2; axis < c.output.size(); ++axis) axes.push_back(static_cast<int64_t>(axis));
  return aten<"sum.dim_IntList">(torchlean::reshape(gradient, c.output), axes);
}

}  // namespace

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_conv_io(
    b_lean_obj_arg input, b_lean_obj_arg kernel, b_lean_obj_arg bias,
    b_lean_obj_arg input_dims, b_lean_obj_arg kernel_dims, b_lean_obj_arg strides,
    b_lean_obj_arg padding_before, b_lean_obj_arg padding_after, b_lean_obj_arg dilations,
    uint32_t groups) {
  TORCHLEAN_REPLAYABLE_IO(torchlean_cuda_buffer_conv_io, input, kernel, bias, input_dims,
                          kernel_dims, strides, padding_before, padding_after, dilations, groups);
  return torchlean::io([&] {
    using namespace torchlean;
    const auto c = grouped_convolution(input_dims, kernel_dims, strides, padding_before,
                                       padding_after, dilations, groups);
    const auto& x_flat = io_tensor(input, c.input);
    const auto& w_flat = io_tensor(kernel, c.weight);
    const auto& b = io_tensor(bias, std::vector<int64_t>{c.weight[0]});
    if (io_volume(c.output) == 0)
      return box(aten<"empty.memory_format">({0}, options(x_flat)));
    // Without input channels every window is empty: each output is the empty sum `+0` plus the
    // bias, which is `+0` for a `-0` bias.
    if (c.weight[1] == 0) {
      std::vector<int64_t> singleton(c.output.size(), 1);
      singleton[1] = c.weight[0];
      return box(add(aten<"zeros">(c.output, options(b)), torchlean::reshape(b, singleton)));
    }
    std::vector<int64_t> padding;
    const auto x = padded_input(c, torchlean::reshape(x_flat, c.batched), padding);
    const std::vector<int64_t> zeros(c.stride.size(), 0);
    const auto result = aten<"convolution">(x, torchlean::reshape(w_flat, c.weight), b, c.stride,
                                            padding, c.dilation, false, zeros, c.groups);
    TORCHLEAN_CHECK(result.sizes().vec() == c.output, "LibTorch conv: unexpected output geometry");
    return box(result);
  });
}

// The kernel (bit 0 of `need`), bias (bit 1) and input (bit 2) gradients; an unrequested one is an
// empty buffer, and ATen's output mask computes only the requested ones.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_conv_bwd(
    b_lean_obj_arg input, b_lean_obj_arg kernel, b_lean_obj_arg gradient,
    b_lean_obj_arg input_dims, b_lean_obj_arg kernel_dims, b_lean_obj_arg strides,
    b_lean_obj_arg padding_before, b_lean_obj_arg padding_after, b_lean_obj_arg dilations,
    uint32_t groups, uint32_t need) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_conv_bwd, input, kernel, gradient, input_dims,
                       kernel_dims, strides, padding_before, padding_after, dilations, groups,
                       need);
  return torchlean::invoke([&]() -> lean_obj_res {
    using namespace torchlean;
    const auto c = grouped_convolution(input_dims, kernel_dims, strides, padding_before,
                                       padding_after, dilations, groups);
    const auto& x_flat = io_tensor(input, c.input);
    const auto& w_flat = io_tensor(kernel, c.weight);
    const auto& g_flat = io_tensor(gradient, c.output);
    const bool want_kernel = need & 1u, want_bias = need & 2u, want_input = need & 4u;
    if (g_flat.numel() == 0 || c.weight[1] == 0)
      return product(want_kernel ? aten<"zeros_like">(w_flat) : no_entries(w_flat),
                     want_bias ? bias_gradient(g_flat, c) : no_entries(g_flat),
                     want_input ? aten<"zeros_like">(x_flat) : no_entries(x_flat));
    std::vector<int64_t> padding;
    const auto x = padded_input(c, torchlean::reshape(x_flat, c.batched), padding);
    const std::vector<int64_t> zeros(c.stride.size(), 0), bias_shape{c.weight[0]};
    const auto result = aten<"convolution_backward">(
        torchlean::reshape(g_flat, c.output), x, torchlean::reshape(w_flat, c.weight), bias_shape,
        c.stride, padding, c.dilation, false, zeros, c.groups,
        std::array<bool, 3>{want_input, want_kernel, want_bias});
    auto dx = want_input ? std::get<0>(result) : no_entries(x_flat);
    if (want_input && (!c.symmetric || x_flat.numel() == 0))
      for (size_t axis = 0; axis < c.stride.size(); ++axis)
        dx = aten<"narrow">(dx, static_cast<int64_t>(axis + 2), c.before[axis],
                            c.batched[axis + 2]);
    // ATen returns (input, weight, bias), and the Lean ABI is (weight, bias, input).
    return product(want_kernel ? std::get<1>(result) : no_entries(w_flat),
                   want_bias ? std::get<2>(result) : no_entries(g_flat), dx);
  });
}

// The windows of a convolution's input (`window_shape`), flat: copies of input entries, and zeros
// at the padding. No arithmetic runs.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_conv_windows(
    b_lean_obj_arg input, b_lean_obj_arg input_dims, b_lean_obj_arg kernel_dims,
    b_lean_obj_arg strides, b_lean_obj_arg padding_before, b_lean_obj_arg padding_after,
    b_lean_obj_arg dilations, uint32_t groups) {
  TORCHLEAN_REPLAYABLE_IO(torchlean_cuda_buffer_conv_windows, input, input_dims, kernel_dims,
                          strides, padding_before, padding_after, dilations, groups);
  return torchlean::io([&] {
    using namespace torchlean;
    const auto c = grouped_convolution(input_dims, kernel_dims, strides, padding_before,
                                       padding_after, dilations, groups);
    const auto& x_flat = io_tensor(input, c.input);
    const auto shape = window_shape(c);
    std::vector<int64_t> padded{c.batched[0], c.batched[1]};
    for (size_t axis = 0; axis < c.stride.size(); ++axis)
      padded.push_back(c.batched[axis + 2] + c.before[axis] + c.after[axis]);
    TORCHLEAN_CHECK(io_volume(shape) <= UINT32_MAX && io_volume(padded) <= UINT32_MAX,
                    "LibTorch conv: the windows or the padded input exceed the ABI");
    if (io_volume(shape) == 0) return box(no_entries(x_flat));
    const size_t rank = c.stride.size();
    // `(batch, C, windows..., kernel...)`: `unfold` appends the window of one axis, whose
    // entries `0, dilation, 2 dilation, ...` are the kernel's.
    auto view = fully_padded(c, torchlean::reshape(x_flat, c.batched));
    for (size_t axis = 0; axis < rank; ++axis) {
      const int64_t span = (c.weight[axis + 2] - 1) * c.dilation[axis] + 1;
      view = aten<"slice.Tensor">(
          aten<"unfold">(view, static_cast<int64_t>(axis + 2), span, c.stride[axis]), -1, 0, span,
          c.dilation[axis]);
    }
    return box(aten<"contiguous">(
        aten<"permute">(torchlean::reshape(view, window_grid(c)), window_order(rank))));
  });
}

// The input cotangent from the cotangent of the windows (`window_shape`): each window entry's
// cotangent added to its input entry, the kernel offsets one after another in row-major order
// onto zeros, so that an input entry adds its terms in the order of the kernel offsets that
// reach it. Cotangents of padding entries are dropped.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_conv_windows_bwd(
    b_lean_obj_arg cotangent, b_lean_obj_arg input_dims, b_lean_obj_arg kernel_dims,
    b_lean_obj_arg strides, b_lean_obj_arg padding_before, b_lean_obj_arg padding_after,
    b_lean_obj_arg dilations, uint32_t groups) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_conv_windows_bwd, cotangent, input_dims, kernel_dims,
                       strides, padding_before, padding_after, dilations, groups);
  return torchlean::invoke([&]() -> lean_obj_res {
    using namespace torchlean;
    const auto c = grouped_convolution(input_dims, kernel_dims, strides, padding_before,
                                       padding_after, dilations, groups);
    const auto shape = window_shape(c);
    const auto& d = io_tensor(cotangent, shape);
    const size_t rank = c.stride.size();
    std::vector<int64_t> padded{c.batched[0], c.batched[1]};
    for (size_t axis = 0; axis < rank; ++axis)
      padded.push_back(c.batched[axis + 2] + c.before[axis] + c.after[axis]);
    // The result is a buffer, and the padded workspace is bounded like one, before any allocation.
    TORCHLEAN_CHECK(io_volume(c.batched) <= UINT32_MAX && io_volume(padded) <= UINT32_MAX,
                    "LibTorch conv: the input or its padded workspace exceeds the ABI");
    auto total = aten<"zeros">(padded, options(d));
    if (d.numel() != 0) {
      // The inverse of `window_order`, then the two channel axes as one.
      const auto order = window_order(rank);
      std::vector<int64_t> inverse(order.size());
      for (size_t axis = 0; axis < order.size(); ++axis)
        inverse[static_cast<size_t>(order[axis])] = static_cast<int64_t>(axis);
      std::vector<int64_t> cells{c.batched[0], c.batched[1]};
      cells.insert(cells.end(), c.output.begin() + 2, c.output.end());
      cells.insert(cells.end(), c.weight.begin() + 2, c.weight.end());
      const auto windows =
          torchlean::reshape(aten<"permute">(torchlean::reshape(d, shape), inverse), cells);
      const int64_t offsets = io_volume(std::vector<int64_t>(c.weight.begin() + 2, c.weight.end()));
      std::vector<int64_t> offset(rank, 0);
      for (int64_t index = 0; index < offsets; ++index) {
        auto target = total;
        auto source = windows;
        for (size_t axis = 0; axis < rank; ++axis) {
          const int64_t first = offset[axis] * c.dilation[axis];
          target = aten<"slice.Tensor">(target, static_cast<int64_t>(axis + 2), first,
                                        first + (c.output[axis + 2] - 1) * c.stride[axis] + 1,
                                        c.stride[axis]);
          source = aten<"select.int">(source, static_cast<int64_t>(2 + rank), offset[axis]);
        }
        add_(target, source);
        for (size_t axis = rank; axis-- > 0;) {
          if (++offset[axis] < c.weight[axis + 2]) break;
          offset[axis] = 0;
        }
      }
    }
    for (size_t axis = 0; axis < rank; ++axis)
      total = aten<"narrow">(total, static_cast<int64_t>(axis + 2), c.before[axis],
                             c.batched[axis + 2]);
    return box(aten<"contiguous">(total));
  });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_convtranspose_fwd(
    b_lean_obj_arg input, b_lean_obj_arg kernel, b_lean_obj_arg bias,
    b_lean_obj_arg spatial, b_lean_obj_arg kernel_spatial, b_lean_obj_arg stride,
    b_lean_obj_arg pad_low, b_lean_obj_arg pad_high, b_lean_obj_arg output_padding,
    b_lean_obj_arg dilation, uint32_t samples, uint32_t in_channels, uint32_t out_channels,
    uint32_t groups) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_convtranspose_fwd,
                       input, kernel, bias, spatial, kernel_spatial, stride, pad_low, pad_high,
                       output_padding, dilation, samples, in_channels, out_channels, groups);
  return torchlean::conv_pool::transposed_convolution_ffi(
      input, kernel, bias, spatial, kernel_spatial, stride, pad_low, pad_high, output_padding,
      dilation, samples, in_channels, out_channels, groups, false);
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_convtranspose_bwd(
    b_lean_obj_arg input, b_lean_obj_arg kernel, b_lean_obj_arg gradient,
    b_lean_obj_arg spatial, b_lean_obj_arg kernel_spatial, b_lean_obj_arg stride,
    b_lean_obj_arg pad_low, b_lean_obj_arg pad_high, b_lean_obj_arg output_padding,
    b_lean_obj_arg dilation, uint32_t samples, uint32_t in_channels, uint32_t out_channels,
    uint32_t groups, uint32_t need) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_convtranspose_bwd,
                       input, kernel, gradient, spatial, kernel_spatial, stride, pad_low, pad_high,
                       output_padding, dilation, samples, in_channels, out_channels, groups, need);
  return torchlean::conv_pool::transposed_convolution_ffi(
      input, kernel, gradient, spatial, kernel_spatial, stride, pad_low, pad_high, output_padding,
      dilation, samples, in_channels, out_channels, groups, true, need);
}

// Each pool export takes the window of `Shape.Window` over the spatial axes: kernel, stride,
// padding before (`padding`) and after (`padding_high`) each axis and dilation, and the `mode`
// word (`kCeilMode`, `kIncludePad`).
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_maxpool_fwd(
    b_lean_obj_arg input, b_lean_obj_arg spatial, b_lean_obj_arg kernel,
    b_lean_obj_arg stride, b_lean_obj_arg padding, b_lean_obj_arg padding_high,
    b_lean_obj_arg dilation, uint32_t mode, uint32_t channels) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_maxpool_fwd, input, spatial, kernel, stride, padding,
                       padding_high, dilation, mode, channels);
  return torchlean::conv_pool::pooling_ffi(
      input, nullptr, 0, spatial, kernel, stride, padding, padding_high, dilation, mode, channels,
      torchlean::conv_pool::Pool::maximum, false);
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_maxpool_bwd(
    b_lean_obj_arg input, b_lean_obj_arg gradient, b_lean_obj_arg spatial, b_lean_obj_arg kernel,
    b_lean_obj_arg stride, b_lean_obj_arg padding, b_lean_obj_arg padding_high,
    b_lean_obj_arg dilation, uint32_t mode, uint32_t channels) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_maxpool_bwd, input, gradient, spatial, kernel, stride,
                       padding, padding_high, dilation, mode, channels);
  return torchlean::conv_pool::pooling_ffi(
      input, gradient, 0, spatial, kernel, stride, padding, padding_high, dilation, mode,
      channels, torchlean::conv_pool::Pool::maximum, true);
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_avgpool_fwd(
    b_lean_obj_arg input, b_lean_obj_arg spatial, b_lean_obj_arg kernel,
    b_lean_obj_arg stride, b_lean_obj_arg padding, b_lean_obj_arg padding_high,
    b_lean_obj_arg dilation, uint32_t mode, uint32_t channels) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_avgpool_fwd, input, spatial, kernel, stride, padding,
                       padding_high, dilation, mode, channels);
  return torchlean::conv_pool::pooling_ffi(
      input, nullptr, 0, spatial, kernel, stride, padding, padding_high, dilation, mode, channels,
      torchlean::conv_pool::Pool::average, false);
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_avgpool_bwd(
    b_lean_obj_arg gradient, b_lean_obj_arg spatial, b_lean_obj_arg kernel,
    b_lean_obj_arg stride, b_lean_obj_arg padding, b_lean_obj_arg padding_high,
    b_lean_obj_arg dilation, uint32_t mode, uint32_t channels) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_avgpool_bwd, gradient, spatial, kernel, stride, padding,
                       padding_high, dilation, mode, channels);
  return torchlean::conv_pool::pooling_ffi(
      nullptr, gradient, 0, spatial, kernel, stride, padding, padding_high, dilation, mode,
      channels, torchlean::conv_pool::Pool::average, true);
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_smooth_maxpool_fwd(
    b_lean_obj_arg input, double beta, b_lean_obj_arg spatial, b_lean_obj_arg kernel,
    b_lean_obj_arg stride, b_lean_obj_arg padding, b_lean_obj_arg padding_high,
    b_lean_obj_arg dilation, uint32_t mode, uint32_t channels) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_smooth_maxpool_fwd, input, beta, spatial, kernel, stride,
                       padding, padding_high, dilation, mode, channels);
  return torchlean::conv_pool::pooling_ffi(
      input, nullptr, beta, spatial, kernel, stride, padding, padding_high, dilation, mode,
      channels, torchlean::conv_pool::Pool::smooth, false);
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_smooth_maxpool_bwd(
    b_lean_obj_arg input, b_lean_obj_arg gradient, double beta,
    b_lean_obj_arg spatial, b_lean_obj_arg kernel,
    b_lean_obj_arg stride, b_lean_obj_arg padding, b_lean_obj_arg padding_high,
    b_lean_obj_arg dilation, uint32_t mode, uint32_t channels) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_smooth_maxpool_bwd, input, gradient, beta, spatial, kernel,
                       stride, padding, padding_high, dilation, mode, channels);
  return torchlean::conv_pool::pooling_ffi(
      input, gradient, beta, spatial, kernel, stride, padding, padding_high, dilation, mode,
      channels, torchlean::conv_pool::Pool::smooth, true);
}
