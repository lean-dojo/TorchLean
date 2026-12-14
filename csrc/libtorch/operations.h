// Shared operation list for the LibTorch exports and builds without LibTorch.
// Intentionally included more than once, with the signature macros defined by the caller.

TORCHLEAN_UNARY_EXPORT(abs, aten<"abs">(x))
TORCHLEAN_UNARY_EXPORT(sqrt, aten<"sqrt">(x))
TORCHLEAN_UNARY_EXPORT(sqrt_clamp_negative, selected_sqrt(x))
TORCHLEAN_UNARY_EXPORT(exp, aten<"exp">(x))
TORCHLEAN_UNARY_EXPORT(expm1, aten<"expm1">(x))
TORCHLEAN_UNARY_EXPORT(sin, aten<"sin">(x))
TORCHLEAN_UNARY_EXPORT(cos, aten<"cos">(x))
TORCHLEAN_UNARY_EXPORT(sinh, aten<"sinh">(x))
TORCHLEAN_UNARY_EXPORT(cosh, aten<"cosh">(x))
TORCHLEAN_UNARY_EXPORT(log, aten<"log">(x))
TORCHLEAN_UNARY_EXPORT(log1p, aten<"log1p">(x))
TORCHLEAN_UNARY_EXPORT(inv, aten<"reciprocal">(x))
TORCHLEAN_UNARY_EXPORT(relu, selected_relu(x))
TORCHLEAN_UNARY_EXPORT(sigmoid, stable_sigmoid(x))
TORCHLEAN_UNARY_EXPORT(silu, staged_silu(x))
TORCHLEAN_UNARY_EXPORT(tanh, aten<"tanh">(x))
TORCHLEAN_UNARY_EXPORT(gelu, staged_gelu(x))
// aten::erf, the device's error function (CUDA's erff and erf, within two units in the last
// place of the rounded erf by CUDA's documentation), not FloatLib's correctly rounded one.
TORCHLEAN_UNARY_EXPORT(erf, aten<"erf">(x))

TORCHLEAN_BINARY_EXPORT(max, ieee_maximum(a, b))
TORCHLEAN_BINARY_EXPORT(min, ieee_minimum(a, b))
// Context.fmax and fmin at Float32 and Float: IEEE 754-2019 9.6 maximumNumber and minimumNumber,
// the number against a NaN, except that where both are NaNs the result is `a` unchanged, a
// signaling NaN included, since the quietNaN of those scalars is the identity. Not aten's fmax and
// fmin, which on CPU tensors return the first of two zeros.
TORCHLEAN_BINARY_EXPORT(fmax, where(aten<"isnan">(b), a,
                                    where(aten<"isnan">(a), b, ieee_maximum(a, b))))
TORCHLEAN_BINARY_EXPORT(fmin, where(aten<"isnan">(b), a,
                                    where(aten<"isnan">(a), b, ieee_minimum(a, b))))
TORCHLEAN_BINARY_EXPORT(div, aten<"div.Tensor">(a, b))
TORCHLEAN_UNARY_EXPORT(neg, aten<"neg">(x))
TORCHLEAN_BINARY_EXPORT(add, add(a, b))
TORCHLEAN_BINARY_EXPORT(sub, sub(a, b))
TORCHLEAN_BINARY_EXPORT(mul, aten<"mul.Tensor">(a, b))
// aten::pow of two tensors, the dtype's C `pow` at each pair of entries.
TORCHLEAN_BINARY_EXPORT(pow, aten<"pow.Tensor_Tensor">(a, b))
// Ordered comparisons as 1 or 0 in the operands' dtype: 0 where an operand is a NaN.
TORCHLEAN_BINARY_EXPORT(lt, aten<"to.dtype">(aten<"lt.Tensor">(a, b), a.scalar_type()))
TORCHLEAN_BINARY_EXPORT(le, aten<"to.dtype">(aten<"le.Tensor">(a, b), a.scalar_type()))
TORCHLEAN_BINARY_EXPORT(gt, aten<"to.dtype">(aten<"gt.Tensor">(a, b), a.scalar_type()))
TORCHLEAN_BINARY_EXPORT(ge, aten<"to.dtype">(aten<"ge.Tensor">(a, b), a.scalar_type()))
// IEEE 754 equality and its negation as 1 or 0 in the operands' dtype: a NaN equals nothing, and
// the two zeros are equal.
TORCHLEAN_BINARY_EXPORT(eq, aten<"to.dtype">(aten<"eq.Tensor">(a, b), a.scalar_type()))
TORCHLEAN_BINARY_EXPORT(ne, aten<"to.dtype">(aten<"ne.Tensor">(a, b), a.scalar_type()))
// The classifications of each entry as 1 or 0 in its dtype.
TORCHLEAN_UNARY_EXPORT(isnan, aten<"to.dtype">(aten<"isnan">(x), x.scalar_type()))
TORCHLEAN_UNARY_EXPORT(isinf, aten<"to.dtype">(aten<"isinf">(x), x.scalar_type()))
TORCHLEAN_UNARY_EXPORT(isfinite, aten<"to.dtype">(aten<"isfinite">(x), x.scalar_type()))
TORCHLEAN_BINARY_EXPORT(mask, where(aten<"ne.Tensor">(b, scalar_for(b, 0.0)), a,
                                                 scalar_for(a, 0.0)))
TORCHLEAN_TERNARY_EXPORT(select, where(aten<"ne.Tensor">(a, scalar_for(a, 0.0)), b, c))

TORCHLEAN_UNARY_SCALAR_EXPORT(scale, aten<"mul.Tensor">(x, scalar_for(x, scalar)))
TORCHLEAN_BINARY_SCALAR_EXPORT(axpy, axpy(a, b, scalar))
TORCHLEAN_BINARY_SCALAR_EXPORT(mean_update, mean_update(a, b, scalar))
// Preserve left association and use the same exp operation as the composed path.
TORCHLEAN_BINARY_SCALAR_EXPORT(scaled_prod_exp,
    aten<"exp">(aten<"mul.Tensor">(aten<"mul.Tensor">(a, scalar_for(a, scalar)), b)))
// Huber.term at each prediction and target, and the slope of Tensor.huberLossBackward at each
// difference, with the threshold rounded to the buffers' dtype.
TORCHLEAN_BINARY_SCALAR_EXPORT(huber_terms, huber_terms(a, b, scalar))
TORCHLEAN_UNARY_SCALAR_EXPORT(huber_slope, huber_slope(x, scalar))

// The zero factor of Activation.reluDeriv x * g gives -0 at a negative g and a NaN at a
// nonfinite one.
TORCHLEAN_VJP_EXPORT(relu,
    aten<"mul.Tensor">(where(aten<"gt.Tensor">(x, scalar_for(x, 0.0)),
                                          aten<"ones_like">(g), aten<"zeros_like">(g)), g))
TORCHLEAN_VJP_EXPORT(sigmoid, activation_backward(x, g, false))
TORCHLEAN_VJP_EXPORT(tanh, activation_backward(x, g, true))
TORCHLEAN_VJP_EXPORT(gelu, staged_gelu_backward(x, g))
TORCHLEAN_VJP_EXPORT(silu, staged_silu_backward(x, g))
// g / (2 |sqrt x|) in one division: +inf times g at either zero, a NaN below zero and at a NaN.
TORCHLEAN_VJP_EXPORT(sqrt, aten<"div.Tensor">(
    g, aten<"mul.Tensor">(aten<"abs">(aten<"sqrt">(x)), scalar_for(x, 2.0))))

TORCHLEAN_UNARY_EXPORT(reduce_sum, reduce_sum(x))
TORCHLEAN_UNARY_EXPORT(reduce_mean, reduce_mean(x))
