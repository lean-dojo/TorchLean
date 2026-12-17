// Exact recovery of guarded operations on the device (`exact.h`).
//
// Each recovered entry is the exact value of its expression over the rationals rounded once to the
// format, computed in two steps. The fast step, for formats narrower than binary64, evaluates the
// expression in binary64 interval arithmetic with directed rounding: the exact value lies in the
// interval, so where the interval excludes zero and both of its ends round to the same word, that
// word is the rounding of the exact value. Otherwise, and always for binary64, the exact step
// evaluates the expression in a fixed-point integer wide enough for every product of the format's
// values (`Exact`: two's complement in 32-bit limbs, its least bit the least product of the
// terms), and rounds it once with `TLBinary::round` of the bundled `torchlean_binary.cuh`
// (`binary.h`), the rounding of configured formats. The kernels are compiled once per source by the
// runtime compiler (`kernels.cpp`) and queued without waiting, so a replay region captures them.
#include "exact.h"
#include "unstable.h"

#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

namespace torchlean::exact {
namespace {

// Shared device code: the format's words as values, their rounding, exact accumulators and
// interval steps. The host defines TL_E, TL_F, TL_BIAS (the format's exponent width, fraction width
// and bias), TL_WORD (an unsigned integer type of its width) and TL_FAST (one when binary64
// intervals can decide the rounding, that is, for formats narrower than binary64).
constexpr char prelude[] = R"CUDA(
#include "torchlean_binary.cuh"

typedef TLBinary<TL_E, TL_F, TL_BIAS, 0> Format;
typedef TL_WORD Word;

// The exponent of the least subnormal bit of the format.
#define TL_EMIN (1 - (TL_BIAS) - (TL_F))

// A word as (-1)^negative * mantissa * 2^exponent, when it is finite.
struct Value {
  bool finite;
  bool negative;
  unsigned long long mantissa;
  int exponent;
};

template <int E, int F, int Bias>
__device__ inline Value decodeBits(unsigned long long bits) {
  Value v;
  const unsigned long long field = (bits >> F) & ((1ULL << E) - 1);
  const unsigned long long fraction = bits & ((1ULL << F) - 1);
  v.negative = (bits >> (E + F)) & 1;
  v.finite = field != (1ULL << E) - 1;
  v.mantissa = field ? (fraction | (1ULL << F)) : fraction;
  v.exponent = (field ? (int)field : 1) - Bias - F;
  return v;
}

__device__ inline Value decode(Word w) {
  return decodeBits<TL_E, TL_F, TL_BIAS>((unsigned long long)w);
}

__device__ inline Value decode64(unsigned long long w) { return decodeBits<11, 52, 1023>(w); }

// Whether a word is a zero of either sign.
__device__ inline bool isZero(Word w) {
  return ((unsigned long long)w & ((1ULL << (TL_E + TL_F)) - 1)) == 0;
}

// The word of +0.
__device__ inline Word positiveZero() { return (Word)0; }

// The value of a finite word, exact in binary64 for every format that binary64 contains.
__device__ inline double toDouble(const Value& v) {
  const double m = ldexp((double)v.mantissa, v.exponent);
  return v.negative ? -m : m;
}

// The value of a word of the format, exact in binary64, or a NaN or an infinity: binary32 and
// binary64 words are read as such.
__device__ inline double valueOf(Word w) {
  if (TL_OPMATH == 0) return (double)__uint_as_float((unsigned int)w);
  if (TL_OPMATH == 1) return __longlong_as_double((long long)w);
  const Value v = decode(w);
  if (v.finite) return toDouble(v);
  const unsigned long long fraction = (unsigned long long)w & ((1ULL << TL_F) - 1);
  return fraction ? __longlong_as_double(0x7ff8000000000000LL)
                  : (v.negative ? -__longlong_as_double(0x7ff0000000000000LL)
                                : __longlong_as_double(0x7ff0000000000000LL));
}

// The word nearest to (-1)^negative * m * 2^exponent, ties to even, for the nonnegative integer `m`
// of `count` limbs, least significant first. The bits below the 2F + 8 highest ones of `m` are
// folded into a sticky bit, so `TLBinary::round` sees at least two bits below every rounding
// position.
__noinline__ __device__ Word roundLimbs(bool negative, const unsigned int* m, int count,
                                       long long exponent) {
  int length = 0;
  for (int i = count - 1; i >= 0; --i)
    if (m[i]) { length = i * 32 + 32 - __clz(m[i]); break; }
  Format r;
  if (!length) {
    r = Format::zeroValue(negative);
  } else {
    const int keep = 2 * TL_F + 8;
    const int drop = length > keep ? length - keep : 0;
    typename Format::Integer kept;
    for (int i = 0; i < length - drop; ++i) {
      const int b = i + drop;
      kept.set(i, (m[b >> 5] >> (b & 31)) & 1U);
    }
    bool sticky = false;
    for (int i = 0; i < (drop >> 5); ++i) sticky = sticky || m[i] != 0;
    if (drop & 31) sticky = sticky || (m[drop >> 5] & ((1U << (drop & 31)) - 1U)) != 0;
    r = Format::round(negative, kept, exponent + drop, sticky);
  }
  unsigned long long w = 0;
  for (int i = 0; i < Format::bytes; ++i) w |= (unsigned long long)r.data[i] << (8 * i);
  return (Word)w;
}

// The word nearest to the finite binary64 `x`.
__device__ inline Word roundDouble(double x) {
  const Value v = decode64((unsigned long long)__double_as_longlong(x));
  const unsigned int m[2] = {(unsigned int)v.mantissa, (unsigned int)(v.mantissa >> 32)};
  return roundLimbs(v.negative, m, 2, v.exponent);
}

// The product of the mantissas `a`, `b` and, when `third`, `c`, as limbs, least significant first:
// at most 3 * 53 bits. Returns the number of limbs.
__device__ inline int productLimbs(unsigned long long a, unsigned long long b,
                                   unsigned long long c, bool third, unsigned int* out) {
  const unsigned long long lo = a * b, hi = __umul64hi(a, b);
  unsigned int x[4] = {(unsigned int)lo, (unsigned int)(lo >> 32), (unsigned int)hi,
                       (unsigned int)(hi >> 32)};
  if (!third) {
    for (int i = 0; i < 4; ++i) out[i] = x[i];
    return 4;
  }
  const unsigned long long c0 = c & 0xffffffffULL, c1 = c >> 32;
  for (int i = 0; i < 6; ++i) out[i] = 0;
  unsigned long long carry = 0;
  for (int i = 0; i < 4; ++i) {
    carry += (unsigned long long)x[i] * c0;
    out[i] = (unsigned int)carry;
    carry >>= 32;
  }
  out[4] = (unsigned int)carry;
  carry = 0;
  for (int i = 0; i < 5; ++i) {
    carry += (unsigned long long)(i < 4 ? x[i] : 0U) * c1 + out[i + 1];
    out[i + 1] = (unsigned int)carry;
    carry >>= 32;
  }
  return 6;
}

// An integer in two's complement over `Limbs` 32-bit limbs, least significant first. Callers size
// it so that every value it holds is below 2^(32 Limbs - 1) in magnitude.
template <int Limbs>
struct Exact {
  unsigned int w[Limbs];

  __device__ void clear() {
#pragma unroll 1
    for (int i = 0; i < Limbs; ++i) w[i] = 0;
  }
  __device__ bool zero() const {
#pragma unroll 1
    for (int i = 0; i < Limbs; ++i)
      if (w[i]) return false;
    return true;
  }
  __device__ bool negative() const { return (w[Limbs - 1] >> 31) != 0; }
  __noinline__ __device__ void negate() {
    unsigned long long carry = 1;
#pragma unroll 1
    for (int i = 0; i < Limbs; ++i) {
      carry += (unsigned long long)(unsigned int)~w[i];
      w[i] = (unsigned int)carry;
      carry >>= 32;
    }
  }
  // Add (-1)^negative * m * 2^position for the nonnegative `m` of `count` limbs, `position >= 0`.
  __noinline__ __device__ void add(const unsigned int* m, int count, long long position,
                                   bool negative) {
    const int word = (int)(position >> 5), bit = (int)(position & 31);
    int k = word;
    if (!negative) {
      unsigned long long carry = 0;
#pragma unroll 1
      for (int i = 0; i <= count && k < Limbs; ++i, ++k) {
        const unsigned int low = i < count ? m[i] : 0U, high = i > 0 ? m[i - 1] : 0U;
        const unsigned int s = bit ? (low << bit) | (high >> (32 - bit)) : low;
        carry += (unsigned long long)w[k] + s;
        w[k] = (unsigned int)carry;
        carry >>= 32;
      }
      for (; carry && k < Limbs; ++k) {
        carry += w[k];
        w[k] = (unsigned int)carry;
        carry >>= 32;
      }
    } else {
      unsigned long long borrow = 0;
#pragma unroll 1
      for (int i = 0; i <= count && k < Limbs; ++i, ++k) {
        const unsigned int low = i < count ? m[i] : 0U, high = i > 0 ? m[i - 1] : 0U;
        const unsigned int s = bit ? (low << bit) | (high >> (32 - bit)) : low;
        const unsigned long long y = (unsigned long long)s + borrow;
        borrow = (unsigned long long)w[k] < y;
        w[k] = (unsigned int)((unsigned long long)w[k] - y);
      }
      for (; borrow && k < Limbs; ++k) {
        borrow = w[k] == 0;
        w[k] -= 1U;
      }
    }
  }
  // Add (-1)^negative * x * 2^position, `position >= 0`.
  template <int Other>
  __device__ void addShifted(Exact<Other> x, long long position, bool negative) {
    if (x.negative()) {
      x.negate();
      negative = !negative;
    }
    add(x.w, Other, position, negative);
  }
  // Times the unsigned `f`, modulo 2^(32 Limbs).
  __noinline__ __device__ void times(unsigned long long f) {
    const unsigned long long f0 = f & 0xffffffffULL, f1 = f >> 32;
    unsigned int r[Limbs];
    unsigned long long carry = 0;
#pragma unroll 1
    for (int i = 0; i < Limbs; ++i) {
      carry += (unsigned long long)w[i] * f0;
      r[i] = (unsigned int)carry;
      carry >>= 32;
    }
    if (f1) {
      carry = 0;
#pragma unroll 1
      for (int i = 1; i < Limbs; ++i) {
        carry += (unsigned long long)w[i - 1] * f1 + r[i];
        r[i] = (unsigned int)carry;
        carry >>= 32;
      }
    }
#pragma unroll 1
    for (int i = 0; i < Limbs; ++i) w[i] = r[i];
  }
  // Add the product of the finite values `a`, `b` and, when `third`, `c`, whose exponents are at
  // least TL_EMIN, in units of 2^(terms * TL_EMIN).
  __device__ void addProduct(const Value& a, const Value& b, const Value& c, bool third,
                             int terms) {
    if (!a.mantissa || !b.mantissa || (third && !c.mantissa)) return;
    unsigned int m[6];
    const int count = productLimbs(a.mantissa, b.mantissa, c.mantissa, third, m);
    const long long position = (long long)a.exponent + b.exponent + (third ? c.exponent : 0) -
                               (long long)terms * TL_EMIN;
    add(m, count, position, a.negative != b.negative != (third && c.negative));
  }
  // The word nearest to this value times (-1)^negative * 2^exponent; `+0` for zero.
  __device__ Word round(long long exponent, bool negative) const {
    Exact<Limbs> magnitude = *this;
    if (magnitude.negative()) {
      magnitude.negate();
      negative = !negative;
    }
    return roundLimbs(negative, magnitude.w, Limbs, exponent);
  }
};

// The result of an exact value `x` times (-1)^negative * 2^exponent against the ordinary word:
// where `x` is zero, the ordinary word if it is a zero and +0 otherwise; elsewhere its rounding.
template <int Limbs>
__device__ inline Word settle(const Exact<Limbs>& x, long long exponent, bool negative,
                              Word ordinary) {
  if (x.zero()) return isZero(ordinary) ? ordinary : positiveZero();
  return x.round(exponent, negative);
}

// Interval arithmetic in binary64 with directed rounding.
struct Interval {
  double lo, hi;
};

__device__ inline Interval point(double x) { return {x, x}; }

__device__ inline Interval add(Interval a, Interval b) {
  return {__dadd_rd(a.lo, b.lo), __dadd_ru(a.hi, b.hi)};
}

__device__ inline Interval sub(Interval a, Interval b) {
  return {__dsub_rd(a.lo, b.hi), __dsub_ru(a.hi, b.lo)};
}

// `a` times the point `x`.
__device__ inline Interval scale(Interval a, double x) {
  if (x >= 0.0) return {__dmul_rd(a.lo, x), __dmul_ru(a.hi, x)};
  return {__dmul_rd(a.hi, x), __dmul_ru(a.lo, x)};
}

__device__ inline Interval product(double a, double b) {
  return {__dmul_rd(a, b), __dmul_ru(a, b)};
}

// Whether the interval decides the word: it excludes zero, both ends are finite and they round to
// the same word, written to `out`.
__device__ inline bool decided(Interval x, Word& out) {
  if (!(x.lo > 0.0 || x.hi < 0.0) || !isfinite(x.lo) || !isfinite(x.hi)) return false;
  const Word lo = roundDouble(x.lo), hi = roundDouble(x.hi);
  if (lo != hi) return false;
  out = lo;
  return true;
}
)CUDA";

// The contraction kernel (`exact::contraction`): `blocks` blocks of threads for each matrix of the
// batch, whose threads step through its entries. A matrix that is not flagged has its entries
// copied, or nothing done when the kernel works in place (`out == ordinary`), so those blocks end at
// once. TL_TERMS is the number of format factors of a term (2, or 3 with `extra`) and TL_LIMBS the
// accumulator's limbs.
constexpr char contraction_kernel[] = R"CUDA(
// The recovered word of entry `(g, i, j)` against its ordinary word `previous`.
__device__ Word recoveredEntry(
    const Word* left, unsigned long long leftBatch, unsigned long long leftRow,
    unsigned long long leftInner, const Word* extra, const Word* right,
    unsigned long long rightBatch, unsigned long long rightInner, unsigned long long rightColumn,
    const Word* factor, unsigned long long factorBatch, unsigned long long factorRow,
    unsigned long long factorColumn, unsigned long long scaleBits, unsigned long long g,
    unsigned long long i, unsigned long long j, unsigned long long inner, Word previous) {
  const Value c = factor ? decode(factor[g * factorBatch + i * factorRow + j * factorColumn])
                         : decode64(scaleBits);
  if (!c.finite) return previous;
  const Word* a = left + g * leftBatch + i * leftRow;
  const Word* x = TL_TERMS == 3 ? extra + g * leftBatch + i * leftRow : nullptr;
  const Word* b = right + g * rightBatch + j * rightColumn;
  const Value one = {true, false, 1, 0};
  for (unsigned long long k = 0; k < inner; ++k) {
    if (!decode(a[k * leftInner]).finite || !decode(b[k * rightInner]).finite ||
        (TL_TERMS == 3 && !decode(x[k * leftInner]).finite))
      return previous;
  }
#if TL_FAST
  {
    Interval sum = point(0.0);
    for (unsigned long long k = 0; k < inner; ++k) {
      Interval term = product(valueOf(a[k * leftInner]),
                              valueOf(b[k * rightInner]));
      if (TL_TERMS == 3) term = scale(term, valueOf(x[k * leftInner]));
      sum = add(sum, term);
    }
    const double f = factor ? toDouble(c) : __longlong_as_double((long long)scaleBits);
    Word word;
    if (decided(scale(sum, f), word)) return word;
  }
#endif
  Exact<TL_LIMBS> sum;
  sum.clear();
  for (unsigned long long k = 0; k < inner; ++k)
    sum.addProduct(decode(a[k * leftInner]), decode(b[k * rightInner]),
                   TL_TERMS == 3 ? decode(x[k * leftInner]) : one, TL_TERMS == 3, TL_TERMS);
  sum.times(c.mantissa);
  return settle(sum, (long long)TL_TERMS * TL_EMIN + c.exponent, c.negative, previous);
}

extern "C" __global__ void torchlean_kernel(
    const Word* left, unsigned long long leftBatch, unsigned long long leftRow,
    unsigned long long leftInner, const Word* extra, const Word* right,
    unsigned long long rightBatch, unsigned long long rightInner, unsigned long long rightColumn,
    const Word* factor, unsigned long long factorBatch, unsigned long long factorRow,
    unsigned long long factorColumn, unsigned long long scaleBits, const unsigned char* flags,
    const Word* ordinary, Word* out, unsigned long long batch, unsigned long long rows,
    unsigned long long inner, unsigned long long columns, unsigned long long blocks) {
  const unsigned long long g = blockIdx.x / blocks;
  if (g >= batch) return;
  const bool flagged = flags[g];
  // In place (`out == ordinary`) a matrix that is not flagged is left as it is.
  if (!flagged && out == ordinary) return;
  const unsigned long long size = rows * columns;
  for (unsigned long long local = (blockIdx.x % blocks) * blockDim.x + threadIdx.x; local < size;
       local += blocks * blockDim.x) {
    const unsigned long long index = g * size + local;
    out[index] = flagged
        ? recoveredEntry(left, leftBatch, leftRow, leftInner, extra, right, rightBatch,
                         rightInner, rightColumn, factor, factorBatch, factorRow, factorColumn,
                         scaleBits, g, local / columns, local % columns, inner, ordinary[index])
        : ordinary[index];
  }
}
)CUDA";

// The softmax pullback kernel (`exact::softmax`), `blocks` blocks of threads for each matrix of the
// batch, one thread for each row of a flagged matrix, in place: the blocks of a matrix that is not
// flagged end at once. TL_LIMBS3 holds the three-factor sums `c_l` and their differences,
// TL_LIMBST the weighted sum `T` and the results. The exact `c_q` and `T` of a row are computed
// once, at its first entry the fast step leaves open. A null `multiplier` is the multiplier one:
// every factor is the word of one, which is finite. Each entry of the row reads its ordinary word
// before it writes it.
constexpr char softmax_kernel[] = R"CUDA(
extern "C" __global__ void torchlean_kernel(
    const Word* weights, const Word* gradient, const Word* value, const Word* multiplier,
    const unsigned char* flags, Word* out, unsigned long long batch, unsigned long long rows,
    unsigned long long keys, unsigned long long width, unsigned long long blocks) {
  const unsigned long long g = blockIdx.x / blocks;
  if (g >= batch || !flags[g]) return;
  for (unsigned long long row = (blockIdx.x % blocks) * blockDim.x + threadIdx.x; row < rows;
       row += blocks * blockDim.x) {
  const unsigned long long index = g * rows + row;
  const Word* p = weights + index * keys;
  const Word* m = multiplier ? multiplier + index * keys : nullptr;
  // One is the word of a zero sign, the biased exponent TL_BIAS and no fraction bit.
  const Word one = (Word)((unsigned long long)TL_BIAS << TL_F);
  const Word* gr = gradient + index * width;
  const Word* v = value + g * keys * width;
  Word* o = out + index * keys;
  bool keep = false;
  for (unsigned long long l = 0; !keep && l < keys; ++l)
    keep = !decode(p[l]).finite || (m && !decode(m[l]).finite);
  for (unsigned long long k = 0; !keep && k < width; ++k) keep = !decode(gr[k]).finite;
  for (unsigned long long e = 0; !keep && e < keys * width; ++e) keep = !decode(v[e]).finite;
  if (keep || keys == 0) continue;
  // The pivot: the left fold from index 0 that moves to a strictly larger weight.
  unsigned long long pivot = 0;
  for (unsigned long long l = 1; l < keys; ++l)
    if (valueOf(p[l]) > valueOf(p[pivot])) pivot = l;
#if TL_FAST
  // c_l as an interval.
  auto coefficient = [&](unsigned long long l) {
    Interval sum = point(0.0);
    for (unsigned long long k = 0; k < width; ++k)
      sum = add(sum, product(valueOf(gr[k]), valueOf(v[l * width + k])));
    return m ? scale(sum, valueOf(m[l])) : sum;
  };
  const Interval approximateOrigin = coefficient(pivot);
  Interval approximateTotal = point(0.0);
  for (unsigned long long l = 0; l < keys; ++l)
    approximateTotal = add(approximateTotal,
        scale(sub(coefficient(l), approximateOrigin), valueOf(p[l])));
#endif
  // c_l exactly, in units of 2^(3 TL_EMIN).
  auto exactCoefficient = [&](unsigned long long l, Exact<TL_LIMBS3>& sum) {
    sum.clear();
    const Value factor = decode(m ? m[l] : one);
    for (unsigned long long k = 0; k < width; ++k)
      sum.addProduct(decode(gr[k]), decode(v[l * width + k]), factor, true, 3);
  };
  bool exactReady = false;
  Exact<TL_LIMBS3> origin, c;
  Exact<TL_LIMBST> total;
  for (unsigned long long j = 0; j < keys; ++j) {
    const Value weight = decode(p[j]);
    const Word previous = o[j];
#if TL_FAST
    Word word;
    if (decided(scale(sub(sub(coefficient(j), approximateOrigin), approximateTotal),
                      toDouble(weight)), word)) {
      o[j] = word;
      continue;
    }
#endif
    if (!exactReady) {
      // T in units of 2^(4 TL_EMIN).
      exactCoefficient(pivot, origin);
      total.clear();
      for (unsigned long long l = 0; l < keys; ++l) {
        const Value w = decode(p[l]);
        if (!w.mantissa) continue;
        exactCoefficient(l, c);
        Exact<TL_LIMBS3 + 2> difference;
        difference.clear();
        difference.addShifted(c, 0, false);
        difference.addShifted(origin, 0, true);
        difference.times(w.mantissa);
        total.addShifted(difference, (long long)w.exponent - TL_EMIN, w.negative);
      }
      exactReady = true;
    }
    exactCoefficient(j, c);
    Exact<TL_LIMBST> x;
    x.clear();
    x.addShifted(c, -(long long)TL_EMIN, false);
    x.addShifted(origin, -(long long)TL_EMIN, true);
    x.addShifted(total, 0, true);
    x.times(weight.mantissa);
    o[j] = settle(x, 4LL * TL_EMIN + weight.exponent, weight.negative, previous);
  }
  }
}
)CUDA";

// Shared device code of the pointwise kernels (`quotient`, `tangent`, `divisor`): integer products
// of the format's values and the rounding of an exact quotient. The host defines TL_MLIMBS, limbs
// for a product of the mantissas of the most factors a kernel multiplies, and TL_WIDE, bits for a
// quotient of the highest bits of a numerator by a product of the mantissas of its divisors.
constexpr char ratio_prelude[] = R"CUDA(
// The product of the mantissas of `count` values, as an integer of TL_MLIMBS limbs.
__device__ inline Exact<TL_MLIMBS> mantissas(const Value* v, int count) {
  Exact<TL_MLIMBS> m;
  m.clear();
  m.w[0] = 1U;
  for (int i = 0; i < count; ++i) m.times(v[i].mantissa);
  return m;
}

// Add (-1)^negative * 2^shift * the product of the `count` finite values `v` to `sum`, a
// fixed-point integer whose least bit is 2^(degree * TL_EMIN), for `count <= degree` and
// `shift >= 0`.
template <int Limbs>
__device__ inline void addMonomial(Exact<Limbs>& sum, int degree, const Value* v, int count,
                                   int shift, bool negative) {
  long long position = shift - (long long)degree * TL_EMIN;
  for (int i = 0; i < count; ++i) {
    if (!v[i].mantissa) return;
    position += v[i].exponent;
    negative = negative != v[i].negative;
  }
  const Exact<TL_MLIMBS> m = mantissas(v, count);
  sum.add(m.w, TL_MLIMBS, position, negative);
}

// The word nearest to (-1)^negative * n * 2^exponent / (d_1 ... d_k), ties to even, for the
// nonnegative integer `n` of `count` limbs and the `k` finite nonzero values `d`; where `n` is
// zero, the ordinary word if it is a zero and +0 otherwise (`settle`'s rule).
__noinline__ __device__ Word ratio(bool negative, const unsigned int* n, int count,
                                   long long exponent, const Value* d, int k, Word ordinary) {
  int length = 0;
  for (int i = count - 1; i >= 0; --i)
    if (n[i]) { length = i * 32 + 32 - __clz(n[i]); break; }
  if (!length) return isZero(ordinary) ? ordinary : positiveZero();
  typedef TLInteger<TL_WIDE> Wide;
  const Exact<TL_MLIMBS> m = mantissas(d, k);
  Wide divisor;
  for (int i = 0; i < TL_MLIMBS && i < Wide::limbs; ++i) divisor.words[i] = m.w[i];
  for (int i = 0; i < k; ++i) {
    exponent -= d[i].exponent;
    negative = negative != d[i].negative;
  }
  // The highest `keep` bits of `n`; the bits below them only decide whether the quotient is exact.
  const int keep = divisor.length() + TL_F + 6;
  const int drop = length > keep ? length - keep : 0;
  Wide numerator;
  for (int i = 0; i < length - drop; ++i) {
    const int b = i + drop;
    numerator.set(i, (n[b >> 5] >> (b & 31)) & 1U);
  }
  bool sticky = false;
  for (int i = 0; i < (drop >> 5); ++i) sticky = sticky || n[i] != 0;
  if (drop & 31) sticky = sticky || (n[drop >> 5] & ((1U << (drop & 31)) - 1U)) != 0;
  // At least TL_F + 4 quotient bits, as `TLBinary` divides. Where bits were dropped the numerator
  // already has them and `shift` is zero, so the exact quotient lies in [q, q + 1) and is q only
  // where the remainder and the dropped bits are zero.
  const int extra = TL_F + 4 + divisor.length() - numerator.length() + 1;
  const int shift = extra > 0 ? extra : 0;
  Wide remainder;
  const Wide q = numerator.shift(shift).quotient(divisor, remainder);
  unsigned int limbs[Wide::limbs];
  for (int i = 0; i < Wide::limbs; ++i) limbs[i] = q.words[i];
  // A nonzero rest lies below the quotient's least bit: it is folded into one more bit.
  Exact<Wide::limbs + 1> value;
  value.clear();
  value.add(limbs, Wide::limbs, 1, false);
  if (sticky || remainder.length()) {
    const unsigned int one[1] = {1U};
    value.add(one, 1, 0, false);
  }
  return value.round(exponent + drop - shift - 1, negative);
}
)CUDA";

// The exact recovery of `a b / c` at one entry, shared by the quotient and the fused `mulDiv`
// kernels: `previous` where an operand is not finite or `c` is zero, the zero rule where `a` or `b`
// is zero, and otherwise the exact quotient rounded once (by binary64 intervals where they decide
// it, for the formats narrower than binary64, else in limbs).
constexpr char quotient_recovery[] = R"CUDA(
__device__ inline Word recoverQuotient(Word aw, Word bw, Word cw, Word previous) {
  const Value x = decode(aw), y = decode(bw), z = decode(cw);
  if (!x.finite || !y.finite || !z.finite || !z.mantissa) return previous;
  if (!x.mantissa || !y.mantissa) return isZero(previous) ? previous : positiveZero();
  const bool negative = x.negative != y.negative;
#if TL_FAST
  {
    // The product of two values of a format narrower than binary64 is exact in binary64.
    const double numerator = toDouble(x) * toDouble(y), denominator = toDouble(z);
    const Interval q = {__ddiv_rd(numerator, denominator), __ddiv_ru(numerator, denominator)};
    Word word;
    if (decided(q, word)) return word;
  }
#endif
  unsigned int m[4];
  productLimbs(x.mantissa, y.mantissa, 0, false, m);
  return ratio(negative, m, 4, (long long)x.exponent + y.exponent, &z, 1, previous);
}
)CUDA";

// The quotient kernel (`exact::quotient`), one thread per entry.
constexpr char quotient_kernel[] = R"CUDA(
extern "C" __global__ void torchlean_kernel(
    const Word* a, const Word* b, const Word* c, const unsigned char* flags, const Word* ordinary,
    Word* out, unsigned long long n) {
  const unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= n) return;
  const Word previous = ordinary[index];
  out[index] = flags[index] ? recoverQuotient(a[index], b[index], c[index], previous) : previous;
}
)CUDA";

// The fused `mulDiv` kernel (`exact::mul_div`), one thread per entry, binary32 and binary64:
// `Numeric.mulDiv a b c`, the product `x * y` of the factors `(a / c, b)` where both `|c| > 1` and
// `|a| > |b|` hold or neither does and `(a, b / c)` elsewhere (a comparison with a NaN false), in
// ATen's arithmetic (`over`, `times`), and at an entry where `a`, `b` and `c` are finite, `c` is
// nonzero and the range flag of the quotient or of the product is raised, the exact `a b / c`
// rounded once (`recoverQuotient`). It is the composite of ATen operations in `torchlean.cpp`'s
// `mul_div` followed by `quotient_kernel`, in one launch.
constexpr char mul_div_kernel[] = R"CUDA(
extern "C" __global__ void torchlean_kernel(
    const Word* a, const Word* b, const Word* c, Word* out, unsigned long long n) {
  const unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= n) return;
  const double va = valueOf(a[index]), vb = valueOf(b[index]), vc = valueOf(c[index]);
  const bool first = (fabs(vc) > 1.0) == (fabs(va) > fabs(vb));
  const double numerator = first ? va : vb;
  const double q = over(numerator, vc);
  const double fx = first ? q : va, fy = first ? vb : q;
  const double p = times(fx, fy);
  const Word previous = wordOf(p);
  const bool defined = isfinite(va) && isfinite(vb) && isfinite(vc) && vc != 0.0;
  out[index] = defined && (quotientFlag(numerator, q) || productFlag(fx, fy, p))
                   ? recoverQuotient(a[index], b[index], c[index], previous)
                   : previous;
}
)CUDA";

// The tangent kernel (`exact::tangent`), one thread per entry: `Context.mulDivTangent` at the
// inputs `a, b, c, da, db, dc` from its terms `t1 = mulDiv da b c`, `t2 = mulDiv a db c` and
// `t3 = mulDivSquare dc a b c`.
constexpr char tangent_kernel[] = R"CUDA(
extern "C" __global__ void torchlean_kernel(
    const Word* a, const Word* b, const Word* c, const Word* da, const Word* db, const Word* dc,
    const Word* t1, const Word* t2, const Word* t3, Word* out, unsigned long long n) {
  const unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const double x1 = valueOf(t1[i]), x2 = valueOf(t2[i]), x3 = valueOf(t3[i]);
  const double sum = plus(x1, x2), tangent = minus(sum, x3);
  const Word ordinary = wordOf(tangent);
  const double va = valueOf(a[i]), vb = valueOf(b[i]), vda = valueOf(da[i]),
               vdb = valueOf(db[i]), vdc = valueOf(dc[i]);
  const bool flagged = sumFlag(x1) || sumFlag(x2) || sumFlag(x3) ||
                       (x1 == 0.0 && vda != 0.0 && vb != 0.0) ||
                       (x2 == 0.0 && va != 0.0 && vdb != 0.0) ||
                       (x3 == 0.0 && vdc != 0.0 && va != 0.0 && vb != 0.0) || sumFlag(sum) ||
                       sumFlag(tangent);
  if (!flagged) { out[i] = ordinary; return; }
  const Value v[6] = {decode(a[i]), decode(b[i]), decode(c[i]),
                      decode(da[i]), decode(db[i]), decode(dc[i])};
  for (int k = 0; k < 6; ++k)
    if (!v[k].finite) { out[i] = ordinary; return; }
  if (!v[2].mantissa) { out[i] = ordinary; return; }
  // ((da b + a db) c - a b dc) / c^2.
  Exact<TL_LIMBS> sumExact;
  sumExact.clear();
  const Value first[3] = {v[3], v[1], v[2]}, second[3] = {v[0], v[4], v[2]},
              third[3] = {v[0], v[1], v[5]};
  addMonomial(sumExact, 3, first, 3, 0, false);
  addMonomial(sumExact, 3, second, 3, 0, false);
  addMonomial(sumExact, 3, third, 3, 0, true);
  bool negative = false;
  if (sumExact.negative()) { sumExact.negate(); negative = true; }
  const Value divisor[2] = {v[2], v[2]};
  out[i] = ratio(negative, sumExact.w, TL_LIMBS, 3LL * TL_EMIN, divisor, 2, ordinary);
}
)CUDA";

// The divisor pullback kernel (`exact::divisor`), one thread per entry:
// `Context.mulDivTangentBackwardDivisor g a b c da db dc`, the checked
// `g ((dc + dc) (a b) / c - (da b + a db)) / c / c` and, where a step raised a range flag, its
// exact value `(2 g dc a b - g da b c - g a db c) / c^3` rounded once.
constexpr char divisor_kernel[] = R"CUDA(
extern "C" __global__ void torchlean_kernel(
    const Word* g, const Word* a, const Word* b, const Word* c, const Word* da, const Word* db,
    const Word* dc, Word* out, unsigned long long n) {
  const unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const double vg = valueOf(g[i]), va = valueOf(a[i]), vb = valueOf(b[i]), vc = valueOf(c[i]),
               vda = valueOf(da[i]), vdb = valueOf(db[i]), vdc = valueOf(dc[i]);
  const double s1 = plus(vdc, vdc), s2 = times(va, vb), s3 = times(s1, s2), s4 = over(s3, vc);
  const double s5 = times(vda, vb), s6 = times(va, vdb), s7 = plus(s5, s6), s8 = minus(s4, s7);
  const double s9 = times(vg, s8), s10 = over(s9, vc), s11 = over(s10, vc);
  const bool flagged = sumFlag(s1) || productFlag(va, vb, s2) || productFlag(s1, s2, s3) ||
                       quotientFlag(s3, s4) || productFlag(vda, vb, s5) ||
                       productFlag(va, vdb, s6) || sumFlag(s7) || sumFlag(s8) ||
                       productFlag(vg, s8, s9) || quotientFlag(s9, s10) || quotientFlag(s10, s11);
  const Word ordinary = wordOf(s11);
  if (!flagged) { out[i] = ordinary; return; }
  const Value v[7] = {decode(g[i]), decode(a[i]), decode(b[i]), decode(c[i]),
                      decode(da[i]), decode(db[i]), decode(dc[i])};
  for (int k = 0; k < 7; ++k)
    if (!v[k].finite) { out[i] = ordinary; return; }
  if (!v[3].mantissa) { out[i] = ordinary; return; }
  Exact<TL_LIMBS> sumExact;
  sumExact.clear();
  const Value first[4] = {v[0], v[6], v[1], v[2]}, second[4] = {v[0], v[4], v[2], v[3]},
              third[4] = {v[0], v[1], v[5], v[3]};
  addMonomial(sumExact, 4, first, 4, 1, false);
  addMonomial(sumExact, 4, second, 4, 0, true);
  addMonomial(sumExact, 4, third, 4, 0, true);
  bool negative = false;
  if (sumExact.negative()) { sumExact.negate(); negative = true; }
  const Value divisor[3] = {v[3], v[3], v[3]};
  out[i] = ratio(negative, sumExact.w, TL_LIMBS, 4LL * TL_EMIN, divisor, 3, ordinary);
}
)CUDA";

// Shared device code of the flag and pointwise kernels: ATen's arithmetic on the format's values,
// as ATen's operations and guards of the same computation compute it, and the range flags of
// `QuotientArithmetic.native`. TL_OPMATH is 0 for binary32, 1 for binary64 and 2 for the
// sixteen-bit formats, whose ATen kernels compute in binary32 and round the result to the format.
constexpr char flag_prelude[] = R"CUDA(
// The least normal and the largest finite value of the format.
__device__ inline double leastNormal() { return ldexp(1.0, 1 - TL_BIAS); }
__device__ inline double largestFinite() {
  return ldexp(2.0 - ldexp(1.0, -TL_F), (1 << TL_E) - 2 - TL_BIAS);
}

// The word of a sixteen-bit format nearest to the binary32 `r`, as ATen's `BFloat16` and `Half`
// conversions round a binary32 result: the device's `cvt.rn` where c10 uses it (bfloat16 on CUDA
// devices of compute capability 8.0 and later, binary16 on every CUDA device), whose NaN is
// `0x7fff`, and elsewhere c10's software rounding, round to nearest even of the bits with the NaN
// `0x7fc0` (bfloat16) or the sign and `0x7e00` (binary16).
__device__ inline unsigned short sixteenOf(float r) {
  unsigned short h = 0;
#if TL_F == 7
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(r));
#else
  const unsigned int u = __float_as_uint(r);
  h = isnan(r) ? (unsigned short)0x7fc0 : (unsigned short)((u + ((u >> 16) & 1U) + 0x7fffU) >> 16);
#endif
#else
#if defined(__CUDA_ARCH__)
  asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(r));
#else
  // fp16_ieee_from_fp32_value of the FP16 library, which c10's software path uses.
  float base = (fabsf(r) * 0x1.0p+112f) * 0x1.0p-110f;
  const unsigned int w = __float_as_uint(r), shifted = w + w, sign = w & 0x80000000U;
  unsigned int bias = shifted & 0xff000000U;
  if (bias < 0x71000000U) bias = 0x71000000U;
  base = __uint_as_float((bias >> 1) + 0x07800000U) + base;
  const unsigned int bits = __float_as_uint(base);
  const unsigned int nonsign = ((bits >> 13) & 0x7c00U) + (bits & 0x0fffU);
  h = (unsigned short)((sign >> 16) | (shifted > 0xff000000U ? 0x7e00U : nonsign));
#endif
#endif
  return h;
}

// ATen's sum, difference, product and quotient of two values of the format, or of a value of the
// format and a scalar operand (binary32 beside the formats narrower than binary64, as ATen reads a
// Scalar there): in binary64, in binary32, or in binary32 rounded once more to a sixteen-bit
// format.
__device__ inline double inFormat(float r) {
  if (TL_OPMATH == 0 || !isfinite(r)) return (double)r;
  return valueOf((Word)sixteenOf(r));
}
__device__ inline double plus(double x, double y) {
  return TL_OPMATH == 1 ? __dadd_rn(x, y) : inFormat(__fadd_rn((float)x, (float)y));
}
__device__ inline double minus(double x, double y) {
  return TL_OPMATH == 1 ? __dsub_rn(x, y) : inFormat(__fsub_rn((float)x, (float)y));
}
__device__ inline double times(double x, double y) {
  return TL_OPMATH == 1 ? __dmul_rn(x, y) : inFormat(__fmul_rn((float)x, (float)y));
}
__device__ inline double over(double x, double y) {
  return TL_OPMATH == 1 ? __ddiv_rn(x, y) : inFormat(__fdiv_rn((float)x, (float)y));
}

// The word of a value of the format, a NaN as the format's quiet NaN of its sign.
__device__ inline Word wordOf(double v) {
  if (TL_OPMATH == 0) return (Word)__float_as_uint((float)v);
  if (TL_OPMATH == 1) return (Word)__double_as_longlong(v);
  const unsigned long long sign = (unsigned long long)signbit(v) << (TL_E + TL_F);
  const unsigned long long ones = ((1ULL << TL_E) - 1) << TL_F;
  if (isnan(v)) return (Word)(sign | ones | (1ULL << (TL_F - 1)));
  if (isinf(v)) return (Word)(sign | ones);
  return roundDouble(v);
}

// `QuotientArithmetic.native`'s range flags of a sum or difference `z`, of a product `z = x * y`
// and of a quotient `z = x / y`: below the least normal value in magnitude while the result (sum),
// both factors (product) or the dividend (quotient) is nonzero, or not finite.
__device__ inline bool sumFlag(double z) {
  return fabs(z) < leastNormal() ? z != 0.0 : !isfinite(z);
}
__device__ inline bool productFlag(double x, double y, double z) {
  return fabs(z) < leastNormal() ? x != 0.0 && y != 0.0 : !isfinite(z);
}
__device__ inline bool quotientFlag(double x, double z) {
  return fabs(z) < leastNormal() ? x != 0.0 : !isfinite(z);
}
)CUDA";

// The range flags of the scaled products (`flags`), in three kernels over every product of the
// batch, with the operands, the unscaled product and the result read in place. `slots` holds six
// words for each product, zero at the start: the complement of the bits of the left operand's
// least nonzero finite magnitude, the bits of its largest finite magnitude, the same two of the
// right operand, whether an operand entry is not finite and whether a check found a lost range. A
// magnitude is a nonnegative binary64, whose bits order as its values do, so `atomicMax` of the
// words takes the largest magnitude and, of the complements, the least. `rows` and `columns` hold a
// byte for each row of the left operand and each column of the right one, zero at the start and
// set where that row or column has a nonzero finite entry. Each check of `scaled_product`
// (`matmul.cpp` states them) reads only its own product's entries, so the flags do not depend on
// the order in which the blocks run.
//
// The operand kernel: one block of 256 threads for each tile of 256 storage rows and 32 storage
// columns of an operand matrix, operand `a`'s tiles first, so that a warp reads consecutive
// entries. Each operand is `batch` contiguous `[rows, columns]` matrices in storage. Its marks go
// to `rowMarks` (a byte per storage row) and `columnMarks` (a byte per storage column), each where
// given: the rows of `a` of a product or the columns of `b`, whichever storage axis they are. Its
// magnitudes, nonfinite entries and lost ranges go to the slots of one or two products (`first`
// and `second`, each a product's slots and the operand's place there, 0 for `a` and 2 for `b`), so
// one pass serves an operand that two products share. With `split` a nonzero finite entry whose
// product with its operand's scale is below the least normal magnitude is a lost range.
constexpr char range_operands_kernel[] = R"CUDA(
struct Operand {
  const Word* x;
  unsigned long long rows, columns;
  unsigned char* rowMarks;
  unsigned char* columnMarks;
  unsigned long long* first;
  unsigned long long firstPlace;
  unsigned long long* second;
  unsigned long long secondPlace;
  unsigned long long scaleBits;
};

extern "C" __global__ void torchlean_kernel(
    const Word* aX, unsigned long long aRows, unsigned long long aColumns,
    unsigned char* aRowMarks, unsigned char* aColumnMarks, unsigned long long* aFirst,
    unsigned long long aFirstPlace, unsigned long long* aSecond, unsigned long long aSecondPlace,
    unsigned long long aScaleBits, const Word* bX, unsigned long long bRows,
    unsigned long long bColumns, unsigned char* bRowMarks, unsigned char* bColumnMarks,
    unsigned long long* bFirst, unsigned long long bFirstPlace, unsigned long long* bSecond,
    unsigned long long bSecondPlace, unsigned long long bScaleBits, unsigned long long split,
    unsigned long long batch, Word* aScaled) {
  __shared__ double least[256], most[256];
  __shared__ unsigned char tracked[256];
  const double infinity = __longlong_as_double(0x7ff0000000000000LL);
  const unsigned long long aTiles = ((aRows + 255) / 256) * ((aColumns + 31) / 32);
  const unsigned long long bTiles = ((bRows + 255) / 256) * ((bColumns + 31) / 32);
  unsigned long long block = blockIdx.x;
  const bool left = block < batch * aTiles;
  if (!left) block -= batch * aTiles;
  const Operand o = left
      ? Operand{aX, aRows, aColumns, aRowMarks, aColumnMarks, aFirst, aFirstPlace, aSecond,
                aSecondPlace, aScaleBits}
      : Operand{bX, bRows, bColumns, bRowMarks, bColumnMarks, bFirst, bFirstPlace, bSecond,
                bSecondPlace, bScaleBits};
  const unsigned long long tiles = left ? aTiles : bTiles;
  if (tiles == 0 || block >= batch * tiles) return;
  const unsigned long long R = o.rows, C = o.columns;
  const double scale = __longlong_as_double((long long)o.scaleBits);
  const unsigned long long g = block / tiles, tile = block % tiles, across = (C + 31) / 32;
  const unsigned long long r0 = tile / across * 256, c = tile % across * 32 + (threadIdx.x & 31);
  tracked[threadIdx.x] = 0;
  __syncthreads();
  const double tiny = leastNormal();
  double low = infinity, high = 0.0;
  bool nonfinite = false, lost = false, any = false;
  // The thread's 32 entries, rows `ty + 8 k` of the tile, read 8 at a time before they are used.
  const Word* matrix = o.x + g * R * C;
  Word* scaledMatrix = left && aScaled ? aScaled + g * R * C : nullptr;
  const unsigned int ty = threadIdx.x >> 5;
  for (unsigned int part = 0; part < 4; ++part) {
    Word words[8];
#pragma unroll
    for (unsigned int k = 0; k < 8; ++k) {
      const unsigned long long r = r0 + ty + 8 * (8 * part + k);
      words[k] = c < C && r < R ? matrix[r * C + c] : positiveZero();
    }
    // The scaled copy, ATen's product of each entry and the scale as a scalar of the format's
    // arithmetic (binary64 for binary64, binary32 otherwise).
    if (scaledMatrix) {
#pragma unroll
      for (unsigned int k = 0; k < 8; ++k) {
        const unsigned long long r = r0 + ty + 8 * (8 * part + k);
        if (c < C && r < R) scaledMatrix[r * C + c] = wordTimesScalar(words[k], scale);
      }
    }
#pragma unroll
    for (unsigned int k = 0; k < 8; ++k) {
      const double v = valueOf(words[k]);
      if (!isfinite(v)) { nonfinite = true; continue; }
      const double magnitude = fabs(v);
      if (magnitude != 0.0) {
        low = fmin(low, magnitude);
        any = true;
        tracked[ty + 8 * (8 * part + k)] = 1;
        if (split && fabs(times(v, scale)) < tiny) lost = true;
      }
      high = fmax(high, magnitude);
    }
  }
  least[threadIdx.x] = low;
  most[threadIdx.x] = high;
  nonfinite = __syncthreads_or(nonfinite);
  lost = __syncthreads_or(lost);
  if (o.columnMarks && any) o.columnMarks[g * C + c] = 1;
  if (o.rowMarks && tracked[threadIdx.x]) o.rowMarks[g * R + r0 + threadIdx.x] = 1;
  for (unsigned int s = 128; s > 0; s >>= 1) {
    if (threadIdx.x < s) {
      least[threadIdx.x] = fmin(least[threadIdx.x], least[threadIdx.x + s]);
      most[threadIdx.x] = fmax(most[threadIdx.x], most[threadIdx.x + s]);
    }
    __syncthreads();
  }
  if (threadIdx.x != 0) return;
  for (unsigned int d = 0; d < 2; ++d) {
    unsigned long long* product = d == 0 ? o.first : o.second;
    if (!product) continue;
    unsigned long long* slot = product + 6 * g;
    const unsigned long long place = d == 0 ? o.firstPlace : o.secondPlace;
    if (least[0] < infinity)
      atomicMax(slot + place, ~(unsigned long long)__double_as_longlong(least[0]));
    if (most[0] > 0.0) atomicMax(slot + place + 1, (unsigned long long)__double_as_longlong(most[0]));
    if (nonfinite) atomicMax(slot + 4, 1ULL);
    if (lost) atomicMax(slot + 5, 1ULL);
  }
}
)CUDA";

// The result kernel: one block of 256 threads for each tile of 256 rows and 32 columns of the
// product `value` (`[batch, m, p]`, contiguous) and, when given, of the unscaled product `whole`
// of the same layout: an entry that is not finite, or below the least normal magnitude (zero
// included) while its row of `a` and its column of `b` both have a nonzero finite entry, is a lost
// range.
constexpr char range_results_kernel[] = R"CUDA(
extern "C" __global__ void torchlean_kernel(
    const Word* value, const Word* whole, const unsigned char* rows,
    const unsigned char* columns, unsigned long long* slots, unsigned long long batch,
    unsigned long long m, unsigned long long p) {
  const unsigned long long tiles = ((m + 255) / 256) * ((p + 31) / 32);
  if (tiles == 0 || blockIdx.x >= batch * tiles) return;
  const unsigned long long g = blockIdx.x / tiles, tile = blockIdx.x % tiles;
  const unsigned long long across = (p + 31) / 32;
  const unsigned long long i0 = tile / across * 256, j = tile % across * 32 + (threadIdx.x & 31);
  const double tiny = leastNormal();
  bool lost = false;
  const bool column = j < p && columns[g * p + j] != 0;
  // The thread's 32 entries, rows `ty + 8 k` of the tile, read 8 at a time before they are used.
  const unsigned int ty = threadIdx.x >> 5;
  for (unsigned int part = 0; j < p && part < 4; ++part) {
    Word values[8], wholes[8];
#pragma unroll
    for (unsigned int k = 0; k < 8; ++k) {
      const unsigned long long i = i0 + ty + 8 * (8 * part + k), index = (g * m + i) * p + j;
      values[k] = i < m ? value[index] : positiveZero();
      wholes[k] = i < m && whole ? whole[index] : positiveZero();
    }
#pragma unroll
    for (unsigned int k = 0; k < 8; ++k) {
      const unsigned long long i = i0 + ty + 8 * (8 * part + k);
      if (i >= m) continue;
      const double v = valueOf(values[k]), w = valueOf(wholes[k]);
      const bool small = fabs(v) < tiny || (whole && fabs(w) < tiny);
      if (!isfinite(v) || (whole && !isfinite(w)) || (small && column && rows[g * m + i]))
        lost = true;
    }
  }
  lost = __syncthreads_or(lost);
  if (threadIdx.x == 0 && lost) atomicMax(slots + 6 * g + 5, 1ULL);
}
)CUDA";

// The finish kernel: one thread per product, its flag as a byte and as the format's zero or one:
// a lost range, or a product of the least nonzero magnitudes below the least normal magnitude or of
// the largest magnitudes above the largest finite value, and no operand entry that is not finite.
constexpr char range_finish_kernel[] = R"CUDA(
extern "C" __global__ void torchlean_kernel(
    const unsigned long long* slots, unsigned char* flags, Word* words, unsigned long long batch,
    unsigned long long m, unsigned long long n, unsigned long long p) {
  const unsigned long long g = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (g >= batch) return;
  const unsigned long long* slot = slots + 6 * g;
  const double infinity = __longlong_as_double(0x7ff0000000000000LL);
  const double leastA = slot[0] ? __longlong_as_double((long long)~slot[0]) : infinity;
  const double mostA = __longlong_as_double((long long)slot[1]);
  const double leastB = slot[2] ? __longlong_as_double((long long)~slot[2]) : infinity;
  const double mostB = __longlong_as_double((long long)slot[3]);
  bool risky = slot[5] != 0;
  if (m * n != 0 && n * p != 0) {
    risky = risky || times(leastA, leastB) < leastNormal() ||
            times(mostA, mostB) > largestFinite();
  }
  const bool flag = risky && slot[4] == 0;
  flags[g] = flag;
  // One is the word of a zero sign, the biased exponent TL_BIAS and no fraction bit.
  words[g] = flag ? (Word)((unsigned long long)TL_BIAS << TL_F) : positiveZero();
}
)CUDA";

// Shared device code of the normalization kernels (`rescaled`, `halved`): the exact quotient of a
// value by a count rounded once to the format (`Algebraic.divNat`, `torchlean_cuda_buffer_div_count`)
// and the format's square root (ATen's `sqrt`), each from binary64, which holds every value of the
// narrower formats and rounds a quotient or root of them to the nearest binary64 first; rounding
// that to a format of `P <= 24` bits is the single rounding, since 53 >= 2 P + 2.
constexpr char normalization_prelude[] = R"CUDA(
// The finite or infinite `v` rounded once to the format; a NaN stays a NaN.
__device__ inline double rounded(double v) {
  if (TL_OPMATH == 1 || isnan(v)) return v;
  if (TL_OPMATH == 0) return (double)__double2float_rn(v);
  return isfinite(v) ? valueOf(roundDouble(v)) : v;
}
__device__ inline double divNat(double v, unsigned long long n) {
  return rounded(__ddiv_rn(v, (double)n));
}
__device__ inline double root(double v) { return rounded(__dsqrt_rn(v)); }
// `Context.orFinite`'s choice between an ordinary word and a computed value: the word where it is
// finite, else the value where that is finite, else the word.
__device__ inline Word orFinite(Word ordinary, double v) {
  return isfinite(valueOf(ordinary)) || !isfinite(v) ? ordinary : wordOf(v);
}
)CUDA";

// The rescaled rows of batch normalization (`rescaled`), one block per channel row of the
// `(outer, rows, inner)` view, row `r` being its `cols = outer * inner` entries at `r` in the order
// of `(outer, inner)`: a row whose `flag` is NaN (a centered entry is not finite) gets the steps of
// `Normalization.normalizedRows` on `x / p` for its entries of `xHat` and its `invStd` that are not
// finite, every row sum a left fold in the format's arithmetic (the specification's `.leftFold`
// order), computed by the block's first thread; the other rows are copied. `root` holds each row's
// `sqrt |epsilon|` in the format and `negative` the sign of epsilon.
constexpr char rescaled_kernel[] = R"CUDA(
extern "C" __global__ void torchlean_kernel(
    const Word* x, const Word* flag, const Word* xHat, const Word* invStd,
    const Word* rootOfEpsilon, Word* xHatOut, Word* invStdOut, unsigned long long rows,
    unsigned long long outer, unsigned long long inner, unsigned long long p,
    unsigned long long negative) {
  __shared__ double row[3];
  const unsigned long long r = blockIdx.x, t = threadIdx.x, step = blockDim.x;
  if (r >= rows) return;
  const unsigned long long cols = outer * inner;
  // The storage position of entry `e` of row `r`.
  #define at(e) (((e) / inner * rows + r) * inner + (e) % inner)
  if (!isnan(valueOf(flag[r]))) {
    for (unsigned long long e = t; e < cols; e += step) xHatOut[at(e)] = xHat[at(e)];
    if (t == 0) invStdOut[r] = invStd[r];
    return;
  }
  if (t == 0) {
    double sum = 0.0;
    for (unsigned long long e = 0; e < cols; ++e) sum = plus(sum, divNat(valueOf(x[at(e)]), p));
    const double mean = divNat(sum, cols);
    // The largest magnitude skips a NaN (`reduceMaxByRow`); `maximum` keeps a NaN `r`.
    const double r0 = divNat(valueOf(rootOfEpsilon[r]), p);
    double largest = -__longlong_as_double(0x7ff0000000000000LL);
    for (unsigned long long e = 0; e < cols; ++e) {
      const double c = minus(divNat(valueOf(x[at(e)]), p), mean);
      if (!isnan(c)) largest = fmax(largest, fabs(c));
    }
    const double scale = isnan(r0) ? r0 : fmax(largest, r0);
    double squares = 0.0;
    for (unsigned long long e = 0; e < cols; ++e) {
      const double q = over(minus(divNat(valueOf(x[at(e)]), p), mean), scale);
      squares = plus(squares, times(q, q));
    }
    const double ratio = over(r0, scale);
    const double square = times(ratio, ratio);
    const double deviation = root(plus(divNat(squares, cols), negative ? -square : square));
    const double inverse = over(1.0, deviation);
    const double first = divNat(over(inverse, scale), p);
    const double fallback = over(divNat(inverse, p), scale);
    invStdOut[r] = orFinite(invStd[r], isfinite(first) ? first : fallback);
    row[0] = mean; row[1] = scale; row[2] = deviation;
  }
  __syncthreads();
  for (unsigned long long e = t; e < cols; e += step) {
    const double c = minus(divNat(valueOf(x[at(e)]), p), row[0]);
    xHatOut[at(e)] = orFinite(xHat[at(e)], over(over(c, row[1]), row[2]));
  }
  #undef at
}
)CUDA";

// The halved quotient of batch normalization with running statistics (`halved`), one thread per
// entry: an entry of `xHat` that is not finite becomes `(x / 2 - mean / 2) / (denominator / 2)`,
// each halving the exact quotient rounded once, where that is finite.
constexpr char halved_kernel[] = R"CUDA(
extern "C" __global__ void torchlean_kernel(
    const Word* xHat, const Word* x, const Word* mean, const Word* denominator, Word* out,
    unsigned long long n) {
  const unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const Word ordinary = xHat[i];
  if (isfinite(valueOf(ordinary))) { out[i] = ordinary; return; }
  const double difference = minus(divNat(valueOf(x[i]), 2), divNat(valueOf(mean[i]), 2));
  out[i] = orFinite(ordinary, over(difference, divNat(valueOf(denominator[i]), 2)));
}
)CUDA";

// The rescaled retry of the statistics of rows (`moments`), one thread per row of the row-major
// `[rows, cols]` input: where the plain mean or the plain two-pass variance of a row is not finite
// and the largest magnitude `c` of the row is finite (a NaN entry propagates, as `Op.reduce .max`
// of `Op.abs`), it becomes the value of the row scaled by `c`: with `y = x / c`, the mean
// `mean y * c` and the variance `mean ((y - mean y) ^ 2) * c * c`, each mean a left fold from `+0`
// divided once by the count and every other step one operation of the format as ATen computes it.
// Every other value is copied, so a row whose plain values are finite costs a copy.
constexpr char moments_kernel[] = R"CUDA(
extern "C" __global__ void torchlean_kernel(
    const Word* x, const Word* mean, const Word* variance, Word* meanOut, Word* varianceOut,
    unsigned long long rows, unsigned long long cols) {
  const unsigned long long r = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows) return;
  const Word plainMean = mean[r], plainVariance = variance[r];
  meanOut[r] = plainMean;
  varianceOut[r] = plainVariance;
  const bool meanFinite = isfinite(valueOf(plainMean));
  const bool varianceFinite = isfinite(valueOf(plainVariance));
  if ((meanFinite && varianceFinite) || cols == 0) return;
  const Word* row = x + r * cols;
  double largest = 0.0;
  for (unsigned long long e = 0; e < cols; ++e) {
    const double a = fabs(valueOf(row[e]));
    if (isnan(a)) { largest = a; break; }
    largest = fmax(largest, a);
  }
  if (!isfinite(largest)) return;
  double sum = 0.0;
  for (unsigned long long e = 0; e < cols; ++e) sum = plus(sum, over(valueOf(row[e]), largest));
  const double meanScaled = divNat(sum, cols);
  double squares = 0.0;
  for (unsigned long long e = 0; e < cols; ++e) {
    const double q = minus(over(valueOf(row[e]), largest), meanScaled);
    squares = plus(squares, times(q, q));
  }
  const double varianceScaled = divNat(squares, cols);
  if (!meanFinite) meanOut[r] = wordOf(times(meanScaled, largest));
  if (!varianceFinite) varianceOut[r] = wordOf(times(times(varianceScaled, largest), largest));
}
)CUDA";

// Shared device code of the row kernels (`active`, `values`, `maskedSoftmax`, `ordered`): ATen's
// arithmetic of the format on its words, a sum, difference or product of two words computed in
// binary64 for binary64 and in binary32 otherwise, with no fused multiply-add, and stored in the
// format as ATen stores a binary32 result (`sixteenOf`); words that are only selected are copied.
// TL_CHUNK is the number of entries of a row that a group of 32 threads stages in shared memory at
// a time for a fold in order.
constexpr char word_prelude[] = R"CUDA(
#define TL_CHUNK 256

__device__ inline float floatOf(Word w) {
#if TL_OPMATH == 0
  return __uint_as_float((unsigned int)w);
#elif TL_F == 7
  return __uint_as_float((unsigned int)w << 16);
#else
  return (float)valueOf(w);
#endif
}

#if TL_OPMATH == 1
__device__ inline double doubleOf(Word w) { return __longlong_as_double((long long)w); }
__device__ inline Word wordOf64(double r) { return (Word)__double_as_longlong(r); }
__device__ inline Word wordPlus(Word x, Word y) { return wordOf64(__dadd_rn(doubleOf(x), doubleOf(y))); }
__device__ inline Word wordMinus(Word x, Word y) { return wordOf64(__dsub_rn(doubleOf(x), doubleOf(y))); }
__device__ inline Word wordTimes(Word x, Word y) { return wordOf64(__dmul_rn(doubleOf(x), doubleOf(y))); }
#else
__device__ inline Word wordOf32(float r) {
  return TL_OPMATH == 0 ? (Word)__float_as_uint(r) : (Word)sixteenOf(r);
}
__device__ inline Word wordPlus(Word x, Word y) { return wordOf32(__fadd_rn(floatOf(x), floatOf(y))); }
__device__ inline Word wordMinus(Word x, Word y) { return wordOf32(__fsub_rn(floatOf(x), floatOf(y))); }
__device__ inline Word wordTimes(Word x, Word y) { return wordOf32(__fmul_rn(floatOf(x), floatOf(y))); }
#endif

// ATen's product of a word and a scalar operand `x`: in binary64 for binary64, else in binary32
// with `x` read as a binary32 scalar, stored in the format.
#if TL_OPMATH == 1
__device__ inline Word wordTimesScalar(Word w, double x) { return wordOf64(__dmul_rn(doubleOf(w), x)); }
#else
__device__ inline Word wordTimesScalar(Word w, double x) {
  return wordOf32(__fmul_rn(floatOf(w), (float)x));
}
#endif

// The word of -inf.
__device__ inline Word negativeInfinity() {
  return (Word)((1ULL << (TL_E + TL_F)) | (((1ULL << TL_E) - 1) << TL_F));
}

// `acc` folded in order with the `n` words of a staged chunk, eight words read ahead of their sums.
__device__ inline Word foldChunk(Word acc, const Word* chunk, unsigned int n) {
  unsigned int u = 0;
  for (; u + 8 <= n; u += 8) {
    Word w[8];
#pragma unroll
    for (unsigned int k = 0; k < 8; ++k) w[k] = chunk[u + k];
#pragma unroll
    for (unsigned int k = 0; k < 8; ++k) acc = wordPlus(acc, w[k]);
  }
  for (; u < n; ++u) acc = wordPlus(acc, chunk[u]);
  return acc;
}

// The fold in order `((+0 + x_0) + x_1) + ...` of the `count` words at `x`, by the 32 threads of a
// group (`lane` among them) through their shared chunk of TL_CHUNK words: the lanes stage a chunk,
// each reading 8 words, and read the next one while lane 0 folds it. Every thread of the block
// calls it with the same `count`, and `live` says whether the group has a row. Lane 0 returns the
// sum.
__device__ inline Word foldInOrder(const Word* x, unsigned long long count, bool live,
                                   unsigned int lane, Word* chunk) {
  Word acc = positiveZero(), next[8];
#pragma unroll
  for (unsigned int k = 0; k < 8; ++k)
    next[k] = live && lane + 32 * k < count ? x[lane + 32 * k] : positiveZero();
  for (unsigned long long start = 0; start < count; start += TL_CHUNK) {
    const unsigned long long n = count - start < TL_CHUNK ? count - start : TL_CHUNK;
#pragma unroll
    for (unsigned int k = 0; k < 8; ++k) chunk[lane + 32 * k] = next[k];
#pragma unroll
    for (unsigned int k = 0; k < 8; ++k) {
      const unsigned long long at = start + TL_CHUNK + lane + 32 * k;
      next[k] = live && at < count ? x[at] : positiveZero();
    }
    __syncthreads();
    if (live && lane == 0) acc = foldChunk(acc, chunk, (unsigned int)n);
    __syncthreads();
  }
  return acc;
}
)CUDA";

// The active rows of attention's weights (`exact::active`), one group of 32 threads per row of the
// `[count, keys]` weights, 8 groups to a block: the row's fold in order from `+0` in the format,
// as `torchlean_cuda_buffer_reduce_sum_axis` folds with deterministic algorithms, written to
// `sums`, and the row of the `[count, width]` gradient where that sum is nonzero (a NaN included)
// and `+0` elsewhere, as `Buffer.mask` selects.
constexpr char active_kernel[] = R"CUDA(
extern "C" __global__ void torchlean_kernel(
    const Word* weights, const Word* gradient, Word* sums, Word* masked,
    unsigned long long count, unsigned long long keys, unsigned long long width) {
  __shared__ Word chunk[8][TL_CHUNK];
  __shared__ Word total[8];
  const unsigned int group = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const unsigned long long q = (unsigned long long)blockIdx.x * 8 + group;
  const bool live = q < count;
  const Word sum = foldInOrder(weights + (live ? q * keys : 0), keys, live, lane, chunk[group]);
  if (lane == 0) total[group] = sum;
  __syncthreads();
  if (!live) return;
  if (lane == 0) sums[q] = total[group];
  const bool active = !isZero(total[group]);
  for (unsigned long long j = lane; j < width; j += 32)
    masked[q * width + j] = active ? gradient[q * width + j] : positiveZero();
}
)CUDA";

// The pullback of attention's normalized product (`attention_values_finish`), one group of
// TL_GROUP threads per row `q` of the `[batch, rows, keys]` scores, TL_ROWS rows to a block, which
// holds a row's weights and weighted cotangents in shared memory when it has at most TL_CACHE keys
// and reads them again from the device's memory for each step otherwise, with the steps of
// `Buffer.attentionValuesBackward` before its recovery, each step ATen's arithmetic of the format
// on words (`word_prelude`): `dp'` is `dp` where the row's sum in `active` is nonzero and `+0`
// elsewhere, the weighted cotangent `w` is `dp'` where the weight is nonzero and `+0` elsewhere,
// times the multiplier when there is one, and the score cotangent is the centered softmax
// pullback of `Buffer.softmaxByRowBackward`: the anchor `a = +0 + w_pivot` at the pivot, the first
// index of the row's largest weight under ATen's `argmax` (the first NaN, else the first largest,
// `-0` equal to `+0`), the dot `d = Σ_l (w_l - a) p_l`, and `ds_l = p_l ((w_l - a) - d)`; the
// multiplier cotangent is `dp' p`. `mode` 0 folds the dot in order from `+0`, as the reduction does
// with deterministic algorithms; `mode` 1 writes the terms `(w_l - a) p_l` to `dy` and the anchor
// to `anchors`, for ATen's sum of each row; `mode` 2 reads them back from `anchors` and `dots`. In
// modes 0 and 2 the kernel records for each matrix in `slots` whether it asks for recovery and
// whether it is unusable, as `Buffer.attentionValuesBackward` decides: a weight or multiplier that
// is not finite, or a gradient entry, is unusable; a factor `weight * multiplier` (the weight
// itself without a multiplier) that is not finite or below the least normal magnitude with both
// factors nonzero, or a score or multiplier cotangent that is not finite, asks. The `valueBlocks`
// blocks of each matrix after the row blocks mark a matrix whose value has an entry that is not
// finite as unusable, and one whose value cotangent `dv` has one as asking.
constexpr char values_kernel[] = R"CUDA(
// Rows of a block (TL_ROWS), threads of a row's group (TL_GROUP) and the keys a group holds in
// shared memory (TL_CACHE): 32 KB of weights and weighted cotangents a block in every format.
#if TL_OPMATH == 1
#define TL_GROUP 128
#define TL_CACHE 1024
#elif TL_OPMATH == 2
#define TL_GROUP 64
#define TL_CACHE 2048
#else
#define TL_GROUP 64
#define TL_CACHE 1024
#endif
#define TL_ROWS (256 / TL_GROUP)

// Whether `(v, i)` comes before `(w, j)` in ATen's `argmax` order.
__device__ inline bool before(double v, unsigned long long i, double w, unsigned long long j) {
  if (isnan(v)) return isnan(w) ? i < j : true;
  if (isnan(w)) return false;
  return v == w ? i < j : v > w;
}

extern "C" __global__ void __launch_bounds__(256, 4) torchlean_kernel(
    const Word* weights, const Word* dp, const Word* multiplier, const Word* active,
    const Word* gradient, const Word* value, const Word* dv, Word* ds, Word* dm, Word* dy,
    Word* anchors, const Word* dots, unsigned long long* slots, unsigned long long mode,
    unsigned long long batch, unsigned long long rows, unsigned long long keys,
    unsigned long long width, unsigned long long rowBlocks, unsigned long long valueBlocks) {
  __shared__ Word cachedWeights[TL_ROWS][TL_CACHE], cachedUp[TL_ROWS][TL_CACHE];
  __shared__ Word chunk[TL_ROWS][256];
  __shared__ Word bestWeight[TL_ROWS][TL_GROUP];
  __shared__ unsigned int bestIndex[TL_ROWS][TL_GROUP];
  __shared__ Word anchorOf[TL_ROWS], dotOf[TL_ROWS];
  __shared__ int asked[TL_ROWS], unusableOf[TL_ROWS];
  const double tiny = leastNormal();
  if (blockIdx.x >= rowBlocks) {
    if (mode == 1) return;
    const unsigned long long block = blockIdx.x - rowBlocks;
    const unsigned long long g = block / valueBlocks, part = block % valueBlocks;
    if (g >= batch) return;
    const unsigned long long size = keys * width;
    bool unusable = false, ask = false;
    for (unsigned long long e = part * blockDim.x + threadIdx.x; e < size;
         e += valueBlocks * blockDim.x) {
      if (!isfinite(valueOf(value[g * size + e]))) unusable = true;
      if (!isfinite(valueOf(dv[g * size + e]))) ask = true;
    }
    unusable = __syncthreads_or(unusable);
    ask = __syncthreads_or(ask);
    if (threadIdx.x == 0 && ask) atomicMax(slots + 2 * g, 1ULL);
    if (threadIdx.x == 0 && unusable) atomicMax(slots + 2 * g + 1, 1ULL);
    return;
  }
  const unsigned int group = threadIdx.x / TL_GROUP, lane = threadIdx.x % TL_GROUP;
  const unsigned long long q = (unsigned long long)blockIdx.x * TL_ROWS + group;
  const bool live = q < batch * rows;
  // With the row in shared memory every global entry is read once.
  const bool cached = keys <= TL_CACHE;
  const unsigned long long base = live ? q * keys : 0;
  const Word* p = weights + base;
  const bool act = live && !isZero(active[q]);
  auto dpAt = [&](unsigned long long l) { return act ? dp[base + l] : positiveZero(); };
  // The weighted cotangent from the words of the weight, `dp` and the multiplier, which are read
  // together, whatever the weight.
  auto weighted = [&](Word w, Word d, Word m) {
    const Word allowed = isZero(w) || !act ? positiveZero() : d;
    return multiplier ? wordTimes(allowed, m) : allowed;
  };
  auto weightedAt = [&](unsigned long long l) {
    return weighted(p[l], dp[base + l], multiplier ? multiplier[base + l] : positiveZero());
  };
  auto weightAt = [&](unsigned long long l) { return cached ? cachedWeights[group][l] : p[l]; };
  if (lane == 0) { asked[group] = 0; unusableOf[group] = 0; }
  // The row's weights and weighted cotangents, 8 entries of a lane read before they are stored.
  for (unsigned long long l0 = lane; cached && live && l0 < keys; l0 += 8 * TL_GROUP) {
    Word w[8], d[8], m[8];
#pragma unroll
    for (unsigned int k = 0; k < 8; ++k) {
      const unsigned long long l = l0 + k * TL_GROUP;
      const bool inside = l < keys;
      w[k] = inside ? p[l] : positiveZero();
      d[k] = inside ? dp[base + l] : positiveZero();
      m[k] = inside && multiplier ? multiplier[base + l] : positiveZero();
    }
#pragma unroll
    for (unsigned int k = 0; k < 8; ++k) {
      const unsigned long long l = l0 + k * TL_GROUP;
      if (l >= keys) continue;
      cachedWeights[group][l] = w[k];
      cachedUp[group][l] = weighted(w[k], d[k], m[k]);
    }
  }
  if (mode == 2) {
    if (live && lane == 0) { anchorOf[group] = anchors[q]; dotOf[group] = dots[q]; }
  } else {
    __syncthreads();
    // The pivot: each lane's first entry in ATen's order among its own, then a tree over the
    // group's lanes; the order is total (ties by index), so the tree gives the first entry.
    Word best = positiveZero();
    unsigned int at = ~0U;
    if (live)
      for (unsigned long long l = lane; l < keys; l += TL_GROUP) {
        const Word w = weightAt(l);
        if (at == ~0U || before(valueOf(w), l, valueOf(best), at)) { best = w; at = (unsigned int)l; }
      }
    bestWeight[group][lane] = best;
    bestIndex[group][lane] = at;
    for (unsigned int half = TL_GROUP / 2; half > 0; half >>= 1) {
      __syncthreads();
      if (lane < half) {
        const unsigned int j = bestIndex[group][lane + half];
        const unsigned int i = bestIndex[group][lane];
        if (j != ~0U && (i == ~0U || before(valueOf(bestWeight[group][lane + half]), j,
                                             valueOf(bestWeight[group][lane]), i))) {
          bestWeight[group][lane] = bestWeight[group][lane + half];
          bestIndex[group][lane] = j;
        }
      }
    }
    __syncthreads();
    if (live && lane == 0) {
      const unsigned int i = bestIndex[group][0];
      anchorOf[group] = i == ~0U ? positiveZero()
          : wordPlus(positiveZero(), cached ? cachedUp[group][i] : weightedAt(i));
    }
  }
  __syncthreads();
  const Word anchor = anchorOf[group];
  // The upstream values `w - anchor`, in place of the cached weighted cotangents.
  if (cached && live)
    for (unsigned long long l = lane; l < keys; l += TL_GROUP)
      cachedUp[group][l] = wordMinus(cachedUp[group][l], anchor);
  __syncthreads();
  auto upAt = [&](unsigned long long l) {
    return cached ? cachedUp[group][l] : wordMinus(weightedAt(l), anchor);
  };
  if (mode == 1) {
    if (!live) return;
    for (unsigned long long l = lane; l < keys; l += TL_GROUP)
      dy[base + l] = wordTimes(upAt(l), weightAt(l));
    if (lane == 0) anchors[q] = anchor;
    return;
  }
  if (mode == 0) {
    // The dot, folded in order through the group's chunk.
    Word acc = positiveZero();
    for (unsigned long long start = 0; start < keys; start += 256) {
      const unsigned long long n = keys - start < 256 ? keys - start : 256;
      if (live)
        for (unsigned long long u = lane; u < n; u += TL_GROUP)
          chunk[group][u] = wordTimes(upAt(start + u), weightAt(start + u));
      __syncthreads();
      if (live && lane == 0) acc = foldChunk(acc, chunk[group], (unsigned int)n);
      __syncthreads();
    }
    if (lane == 0) dotOf[group] = acc;
    __syncthreads();
  }
  const Word dot = dotOf[group];
  bool ask = false, unusable = false;
  for (unsigned long long l0 = lane; live && l0 < keys; l0 += 8 * TL_GROUP) {
    // 8 entries of the lane, every word read before it is used.
    Word w[8], u[8], d[8], m[8];
#pragma unroll
    for (unsigned int k = 0; k < 8; ++k) {
      const unsigned long long l = l0 + k * TL_GROUP;
      const bool inside = l < keys;
      w[k] = inside ? weightAt(l) : positiveZero();
      u[k] = inside && cached ? cachedUp[group][l] : positiveZero();
      d[k] = inside && dm ? dpAt(l) : positiveZero();
      m[k] = inside && multiplier ? multiplier[base + l] : positiveZero();
    }
#pragma unroll
    for (unsigned int k = 0; k < 8; ++k) {
      const unsigned long long l = l0 + k * TL_GROUP;
      if (l >= keys) continue;
      const Word up = cached ? u[k] : upAt(l);
      const Word s = wordTimes(w[k], wordMinus(up, dot));
      ds[base + l] = s;
      Word product = positiveZero();
      if (dm) {
        product = wordTimes(d[k], w[k]);
        dm[base + l] = product;
      }
      const double x = valueOf(w[k]), y = multiplier ? valueOf(m[k]) : 1.0;
      if (!isfinite(x) || !isfinite(y)) {
        unusable = true;
      } else if (x != 0.0 && y != 0.0) {
        const double r = multiplier ? valueOf(wordTimes(w[k], m[k])) : x;
        if (!isfinite(r) || fabs(r) < tiny) ask = true;
      }
      if (!isfinite(valueOf(s)) || (dm && !isfinite(valueOf(product)))) ask = true;
    }
  }
  for (unsigned long long j = lane; live && j < width; j += TL_GROUP)
    if (!isfinite(valueOf(gradient[q * width + j]))) unusable = true;
  if (ask) asked[group] = 1;
  if (unusable) unusableOf[group] = 1;
  __syncthreads();
  if (live && lane == 0) {
    const unsigned long long g = q / rows;
    if (asked[group]) atomicMax(slots + 2 * g, 1ULL);
    if (unusableOf[group]) atomicMax(slots + 2 * g + 1, 1ULL);
  }
}
)CUDA";

// Which matrices of attention's values pullback ask for recovery (`attention_values_finish`), one
// thread per matrix: a matrix asks when its slot says so or its product's range flag is set, and
// none that is unusable does.
constexpr char asks_kernel[] = R"CUDA(
extern "C" __global__ void torchlean_kernel(
    const unsigned long long* slots, const Word* range, unsigned char* asks,
    unsigned long long batch) {
  const unsigned long long g = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (g >= batch) return;
  asks[g] = (slots[2 * g] != 0 || valueOf(range[g]) != 0.0) && slots[2 * g + 1] == 0;
}
)CUDA";

// The hard-masked softmax's word steps (`torchlean_cuda_buffer_hard_masked_softmax_by_row`), one
// group of 32 threads per row of the `[rows, cols]` scores, 8 groups to a block, row `q` reading
// row `q % period` of the `[period, cols]` mask, whose nonzero entries (a NaN included) are
// allowed: `mode` 0 writes the input of ATen's softmax, the score where allowed and `-inf`
// elsewhere, and `+0` on a row the mask allows nowhere; `mode` 1 writes `+0` in place at every
// blocked entry and on every such row.
constexpr char masked_kernel[] = R"CUDA(
extern "C" __global__ void torchlean_kernel(
    const Word* scores, const Word* mask, Word* out, unsigned long long mode,
    unsigned long long rows, unsigned long long cols, unsigned long long period) {
  __shared__ int allowed[8];
  const unsigned int group = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const unsigned long long q = (unsigned long long)blockIdx.x * 8 + group;
  const bool live = q < rows;
  const Word* m = mask + (live ? q % period : 0) * cols;
  if (lane == 0) allowed[group] = 0;
  __syncthreads();
  bool any = false;
  for (unsigned long long c0 = lane; live && c0 < cols; c0 += 256) {
    Word words[8];
#pragma unroll
    for (unsigned int k = 0; k < 8; ++k) words[k] = c0 + 32 * k < cols ? m[c0 + 32 * k] : 0;
#pragma unroll
    for (unsigned int k = 0; k < 8; ++k) if (!isZero(words[k])) any = true;
  }
  if (any) allowed[group] = 1;
  __syncthreads();
  if (!live) return;
  const bool empty = allowed[group] == 0;
  Word* o = out + q * cols;
  const Word* x = scores + q * cols;
  // Eight entries of the lane at a time, read before they are written.
  for (unsigned long long c0 = lane; c0 < cols; c0 += 256) {
    Word masks[8], words[8];
#pragma unroll
    for (unsigned int k = 0; k < 8; ++k) {
      const unsigned long long c = c0 + 32 * k;
      masks[k] = c < cols ? m[c] : 0;
      words[k] = mode == 0 && c < cols ? x[c] : positiveZero();
    }
#pragma unroll
    for (unsigned int k = 0; k < 8; ++k) {
      const unsigned long long c = c0 + 32 * k;
      if (c >= cols) continue;
      if (mode == 0) o[c] = empty ? positiveZero() : (isZero(masks[k]) ? negativeInfinity() : words[k]);
      else if (empty || isZero(masks[k])) o[c] = positiveZero();
    }
  }
}
)CUDA";

// The sums of a `[outer, extent, inner]` view along its middle axis (`exact::ordered`), each the
// fold in order from `+0` in the format's arithmetic: with `inner` one, a group of 32 threads per
// sum, 8 groups to a block; otherwise a block per 8 sums of one `outer` index, whose threads stage
// tiles of 256 positions of the 8 columns in shared memory, a thread per sum folding each tile.
constexpr char ordered_kernel[] = R"CUDA(
extern "C" __global__ void torchlean_kernel(
    const Word* x, Word* out, unsigned long long outer, unsigned long long extent,
    unsigned long long inner) {
  if (inner == 1) {
    __shared__ Word chunk[8][TL_CHUNK];
    const unsigned int group = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const unsigned long long o = (unsigned long long)blockIdx.x * 8 + group;
    const bool live = o < outer;
    const Word sum = foldInOrder(x + (live ? o * extent : 0), extent, live, lane, chunk[group]);
    if (live && lane == 0) out[o] = sum;
    return;
  }
  __shared__ Word tile[256][8];
  const unsigned long long across = (inner + 7) / 8;
  const unsigned long long o = blockIdx.x / across;
  if (o >= outer) return;
  const unsigned int column = threadIdx.x & 7, row = threadIdx.x >> 3;
  const unsigned long long c = blockIdx.x % across * 8 + column;
  const Word* base = x + o * extent * inner + c;
  Word acc = positiveZero(), next[8];
#pragma unroll
  for (unsigned int k = 0; k < 8; ++k)
    next[k] = c < inner && row + 32 * k < extent ? base[(row + 32 * k) * inner] : positiveZero();
  for (unsigned long long start = 0; start < extent; start += 256) {
    const unsigned long long n = extent - start < 256 ? extent - start : 256;
#pragma unroll
    for (unsigned int k = 0; k < 8; ++k) tile[row + 32 * k][column] = next[k];
#pragma unroll
    for (unsigned int k = 0; k < 8; ++k) {
      const unsigned long long r = start + 256 + row + 32 * k;
      next[k] = c < inner && r < extent ? base[r * inner] : positiveZero();
    }
    __syncthreads();
    if (row == 0 && c < inner) {
      unsigned int u = 0;
      for (; u + 8 <= n; u += 8) {
        Word w[8];
#pragma unroll
        for (unsigned int k = 0; k < 8; ++k) w[k] = tile[u + k][column];
#pragma unroll
        for (unsigned int k = 0; k < 8; ++k) acc = wordPlus(acc, w[k]);
      }
      for (; u < n; ++u) acc = wordPlus(acc, tile[u][column]);
    }
    __syncthreads();
  }
  if (row == 0 && c < inner) out[o * inner + c] = acc;
}
)CUDA";

// One pass of the deterministic flat sum (`exact::tree_pass`): lane `j` of block `b` folds from
// `+0` the entries `256 b + j`, `256 b + j + stride`, ... below `count`, `stride` being the pass's
// lanes, and the block adds its lanes in pairs `(i, i + w)` for `w` = 128, 64, ..., 1 and writes lane
// 0's sum to `out[b]`.
constexpr char tree_kernel[] = R"CUDA(
extern "C" __global__ void torchlean_kernel(
    const Word* x, Word* out, unsigned long long count, unsigned long long stride) {
  __shared__ Word lanes[256];
  Word acc = positiveZero();
  for (unsigned long long i = (unsigned long long)blockIdx.x * 256 + threadIdx.x; i < count;
       i += stride)
    acc = wordPlus(acc, x[i]);
  lanes[threadIdx.x] = acc;
  __syncthreads();
  for (unsigned int w = 128; w != 0; w >>= 1) {
    if (threadIdx.x < w) lanes[threadIdx.x] = wordPlus(lanes[threadIdx.x], lanes[threadIdx.x + w]);
    __syncthreads();
  }
  if (threadIdx.x == 0) out[blockIdx.x] = lanes[0];
}
)CUDA";

// The ordered sums of segments of rows (`exact::segments`) of the `[rows, columns]` matrix `data`:
// thread `index` folds column `index % columns` of segment `s = index / columns`, the rows
// `offsets[s]` to `offsets[s + 1] - 1` in increasing order, from `initial` (the bits of a binary64
// value, rounded to the format as `Buffer.full` rounds it, through binary32 for a 16-bit format),
// every step ATen's sum of two values of the format.
constexpr char segments_kernel[] = R"CUDA(
extern "C" __global__ void torchlean_kernel(
    const Word* data, const long long* offsets, Word* out, unsigned long long initial,
    unsigned long long columns, unsigned long long n) {
  const unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= n) return;
  const unsigned long long segment = index / columns, column = index % columns;
#if TL_OPMATH == 1
  Word sum = wordOf64(__longlong_as_double((long long)initial));
#else
  Word sum = wordOf32(__double2float_rn(__longlong_as_double((long long)initial)));
#endif
  for (long long row = offsets[segment]; row < offsets[segment + 1]; ++row)
    sum = wordPlus(sum, data[row * columns + column]);
  out[index] = sum;
}
)CUDA";

// The extrema of parts of the fibers of a `[outer, extent, inner]` view along its middle axis
// (`exact::extremum`): part `p` of `parts` holds the fiber's entries `p * span` to
// `min(extent, (p + 1) * span) - 1`, and its extremum goes to `out[(o * parts + p) * inner + c]`.
// With `inner` one, a group of 32 threads takes a part; otherwise a thread takes a part of one
// column `c`. Entries are compared by a key that orders the words as their values, with `-0` below
// `+0`, reversed for the smallest (bit 0 of `mode`); a NaN counts as the identity (`-inf` for the
// largest, `+inf` for the smallest) or, with bit 1 of `mode`, is the result, the NaN word whose
// bits are the largest. Every comparison is exact and the order of the comparisons does not
// matter.
constexpr char extremum_kernel[] = R"CUDA(
// The exchange within a group of 32 threads: on a 64-wide wave (hipRTC) the shuffle of width 32
// keeps each half of the wave to itself, where a 32-bit `__shfl_xor_sync` mask would name only the
// lower half.
#if defined(__HIP_DEVICE_COMPILE__)
#define TL_XOR32(v, offset) __shfl_xor((v), (offset), 32)
#else
#define TL_XOR32(v, offset) __shfl_xor_sync(0xffffffffu, (v), (offset))
#endif
#define TL_TOP (1ULL << (TL_E + TL_F))
#define TL_ALL ((TL_TOP << 1) - 1)
__device__ inline bool wordIsNaN(unsigned long long bits) {
  return ((bits >> TL_F) & ((1ULL << TL_E) - 1)) == (1ULL << TL_E) - 1 &&
         (bits & ((1ULL << TL_F) - 1)) != 0;
}
// The key of a word that is not a NaN: from 1 up, increasing with the value, `-0` below `+0`.
__device__ inline unsigned long long ascending(unsigned long long v) {
  return (v & TL_TOP) ? (~v & TL_ALL) : (v | TL_TOP);
}
struct Best {
  unsigned long long key, nan;  // 0 for none; a NaN word is never 0
};
__device__ inline void take(Best& b, Word w, unsigned long long mode) {
  const unsigned long long bits = (unsigned long long)w;
  if (wordIsNaN(bits) && (mode & 2)) {
    b.nan = bits > b.nan ? bits : b.nan;
    return;
  }
  unsigned long long v = bits;
  if (wordIsNaN(bits)) v = (mode & 1) ? ((unsigned long long)negativeInfinity() & ~TL_TOP)
                                      : (unsigned long long)negativeInfinity();
  const unsigned long long a = ascending(v), k = (mode & 1) ? TL_ALL - a + 1 : a;
  b.key = k > b.key ? k : b.key;
}
__device__ inline void join(Best& b, const Best& o) {
  b.key = o.key > b.key ? o.key : b.key;
  b.nan = o.nan > b.nan ? o.nan : b.nan;
}
__device__ inline Word result(const Best& b, unsigned long long mode) {
  if (b.nan) return (Word)b.nan;
  const unsigned long long a = (mode & 1) ? TL_ALL - b.key + 1 : b.key;
  return (Word)((a & TL_TOP) ? (a ^ TL_TOP) : (~a & TL_ALL));
}
extern "C" __global__ void torchlean_kernel(
    const Word* x, Word* out, unsigned long long outer, unsigned long long extent,
    unsigned long long inner, unsigned long long parts, unsigned long long span,
    unsigned long long mode) {
  const unsigned long long thread = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  Best best = {0, 0};
  if (inner == 1) {
    const unsigned long long group = thread >> 5;
    const unsigned int lane = threadIdx.x & 31;
    if (group >= outer * parts) return;
    const unsigned long long start = group % parts * span;
    const unsigned long long end = extent - start < span ? extent : start + span;
    const Word* r = x + group / parts * extent;
#pragma unroll 8
    for (unsigned long long i = start + lane; i < end; i += 32) take(best, r[i], mode);
    for (unsigned int offset = 16; offset != 0; offset >>= 1) {
      const Best o = {TL_XOR32(best.key, offset), TL_XOR32(best.nan, offset)};
      join(best, o);
    }
    if (lane == 0) out[group] = result(best, mode);
    return;
  }
  if (thread >= outer * parts * inner) return;
  const unsigned long long c = thread % inner, piece = thread / inner;
  const unsigned long long o = piece / parts, start = piece % parts * span;
  const unsigned long long end = extent - start < span ? extent : start + span;
  const Word* column = x + o * extent * inner + c;
  for (unsigned long long e = start; e < end; ++e) take(best, column[e * inner], mode);
  out[piece * inner + c] = result(best, mode);
}
)CUDA";

// The format parameters of a native dtype: exponent width, fraction width, bias, word type and
// whether binary64 intervals can decide its rounding.
struct Parameters {
  int e, f, bias;
  const char* word;
  bool fast;
};

Parameters parameters(ScalarType dtype) {
  if (dtype == kFloat) return {8, 23, 127, "unsigned int", true};
  if (dtype == kDouble) return {11, 52, 1023, "unsigned long long", false};
  if (dtype == kHalf) return {5, 10, 15, "unsigned short", true};
  if (dtype == kBFloat16) return {8, 7, 127, "unsigned short", true};
  fail("exact recovery: binary32, binary64, binary16 or bfloat16 tensors expected");
}

// Limbs of an accumulator of `bits` bits.
int limbs(int bits) { return (bits + 31) / 32; }

// The source of a kernel for `dtype`: the format's definitions, `defines`, the prelude and `body`.
std::string source(ScalarType dtype, const std::string& defines, const std::string& body) {
  const auto p = parameters(dtype);
  return "#define TL_E " + std::to_string(p.e) + "\n#define TL_F " + std::to_string(p.f) +
         "\n#define TL_BIAS " + std::to_string(p.bias) + "\n#define TL_WORD " + p.word +
         "\n#define TL_FAST " + (p.fast ? "1" : "0") + "\n#define TL_OPMATH " +
         (dtype == kFloat ? "0" : dtype == kDouble ? "1" : "2") + "\n" + defines + prelude + body;
}

// The span of the format's finite values in bits: from the least subnormal bit to the bit above
// the largest finite value.
int span(ScalarType dtype) {
  const auto p = parameters(dtype);
  const int top = (1 << (p.e - 1));
  return top - (1 - p.bias - p.f);
}

// The kernel source of `kind` for `dtype`.
std::string kernel_source(ScalarType dtype, int kind) {
  const int s = span(dtype);
  std::string text;
  // Sums of fewer than 2^32 terms, a sign bit, a factor of at most 53 bits and two spare bits.
  if (kind == 2 || kind == 3) {
    text = source(dtype, "#define TL_TERMS " + std::to_string(kind) + "\n#define TL_LIMBS " +
                             std::to_string(limbs(kind * s + 32 + 1 + 53 + 2)) + "\n",
                  contraction_kernel);
  } else if (kind == 4) {
    text = source(dtype, "#define TL_LIMBS3 " + std::to_string(limbs(3 * s + 32 + 1 + 1 + 2)) +
                             "\n#define TL_LIMBST " + std::to_string(limbs(4 * s + 122)) + "\n",
                  softmax_kernel);
  } else if (kind == 5 || kind == 8 || kind == 9 || kind == 22) {
    // Factors of a numerator term and of the divisor; the terms of a numerator, at most four,
    // carry at most one bit of coefficient (`2 g dc a b`).
    const int factors = kind == 5 || kind == 22 ? 2 : kind == 8 ? 3 : 4;
    const int divisors = kind == 5 || kind == 22 ? 1 : kind == 8 ? 2 : 3;
    const int f = parameters(dtype).f;
    text = source(dtype,
                  "#define TL_LIMBS " + std::to_string(limbs(factors * s + 1 + 2 + 1 + 2)) +
                      "\n#define TL_MLIMBS " + std::to_string(limbs(factors * (f + 1) + 1)) +
                      "\n#define TL_WIDE " + std::to_string(64 * divisors + f + 40) + "\n",
                  std::string(flag_prelude) + ratio_prelude +
                      (kind == 5    ? std::string(quotient_recovery) + quotient_kernel
                       : kind == 22 ? std::string(quotient_recovery) + mul_div_kernel
                       : kind == 8  ? std::string(tangent_kernel)
                                    : std::string(divisor_kernel)));
  } else if (kind == 10 || kind == 11 || kind == 21) {
    text = source(dtype, "", std::string(flag_prelude) + normalization_prelude +
                                 (kind == 10   ? rescaled_kernel
                                  : kind == 11 ? halved_kernel
                                               : moments_kernel));
  } else if (kind >= 13) {
    const char* body = kind == 13 ? active_kernel : kind == 14 ? values_kernel
                       : kind == 15 ? asks_kernel : kind == 16 ? masked_kernel
                       : kind == 17 ? ordered_kernel : kind == 18 ? tree_kernel
                       : kind == 19 ? segments_kernel : extremum_kernel;
    text = source(dtype, "", std::string(flag_prelude) + word_prelude + body);
  } else {
    text = source(dtype, "", std::string(flag_prelude) + word_prelude +
                                 (kind == 6 ? range_operands_kernel
                                  : kind == 7 ? range_results_kernel : range_finish_kernel));
  }
  return text;
}

// The kernel source of each kind for `dtype`, made and hashed once (`kernel_text_of`).
const KernelText& kernel(ScalarType dtype, int kind) {
  constexpr size_t kinds = 23, dtypes = 32;
  const auto code = static_cast<size_t>(dtype);
  TORCHLEAN_CHECK(code < dtypes && kind >= 0 && static_cast<size_t>(kind) < kinds,
                  "exact recovery: no kernel of kind ", kind, " for this dtype");
  return kernel_text_of<kinds * dtypes>(code * kinds + static_cast<size_t>(kind),
                                        [&] { return kernel_source(dtype, kind); });
}

using torchlean::address;

uint64_t address(const Tensor* t) { return t ? address(*t) : 0; }

// The most blocks a recovery kernel gives one matrix: its threads step through the matrix, and the
// blocks of a matrix that is not flagged end at once.
constexpr uint64_t matrix_blocks = 256;

// `t` contiguous, of `dtype`, on the operation's device.
Tensor operand(const Tensor& t, ScalarType dtype, const char* what) {
  TORCHLEAN_CHECK(t.scalar_type() == dtype, "exact recovery: the ", what, " has another dtype");
  return aten<"contiguous">(t);
}

// The flags as a contiguous Boolean tensor of `count` entries.
Tensor flag_bytes(const Tensor& flags, uint64_t count) {
  TORCHLEAN_CHECK(static_cast<uint64_t>(flags.numel()) == count,
                  "exact recovery: one flag per matrix or entry expected");
  return aten<"contiguous">(aten<"to.dtype">(torchlean::reshape(flags, {-1}), kBool));
}

// One thread per entry of `kind`'s pointwise kernel over `inputs`, tensors of one size and of
// `inputs[0]`'s dtype on the operation's device, writing a new contiguous tensor of that size.
Tensor pointwise(int kind, const std::vector<Tensor>& inputs, const char* what) {
  const auto dtype = inputs[0].scalar_type();
  TORCHLEAN_CHECK(native_real(dtype), what, ": binary32, binary64, binary16 or bfloat16 expected");
  const auto n = static_cast<uint64_t>(inputs[0].numel());
  std::vector<Tensor> kept;
  std::vector<uint64_t> arguments;
  for (const auto& input : inputs) {
    TORCHLEAN_CHECK(static_cast<uint64_t>(input.numel()) == n, what, ": size mismatch");
    kept.push_back(operand(torchlean::reshape(input, {-1}), dtype, "operand"));
    arguments.push_back(address(kept.back()));
  }
  const auto out = aten<"empty_like">(kept[0]);
  if (n == 0) return out;
  arguments.push_back(reinterpret_cast<uint64_t>(out.mutable_data_ptr()));
  arguments.push_back(n);
  kept.push_back(out);
  std::vector<launch> launches{{n, std::move(arguments)}};
  enqueue_rows(kernel(dtype, kind), launches, kept);
  return out;
}

}  // namespace

Tensor contraction(const Tensor& ordinary, const Tensor& flags, const Strided& left,
                   const Tensor* extra, const Strided& right, const Strided* factor, double scale,
                   uint64_t batch, uint64_t rows, uint64_t inner, uint64_t columns,
                   bool in_place) {
  const auto dtype = ordinary.scalar_type();
  if (!native_real(dtype)) return ordinary;
  const auto previous = operand(ordinary, dtype, "ordinary result");
  TORCHLEAN_CHECK(static_cast<uint64_t>(previous.numel()) == batch * rows * columns,
                  "exact recovery: the ordinary result's size is not the contraction's");
  const auto marks = flag_bytes(flags, batch);
  const auto a = operand(*left.storage, dtype, "left operand");
  const auto b = operand(*right.storage, dtype, "right operand");
  std::optional<Tensor> x, f;
  if (extra) x = operand(*extra, dtype, "third operand");
  if (factor) f = operand(*factor->storage, dtype, "factor");
  const auto out = in_place ? previous : aten<"empty_like">(previous);
  const auto count = static_cast<uint64_t>(previous.numel());
  if (count == 0) return out;
  uint64_t bits = 0;
  std::memcpy(&bits, &scale, sizeof bits);
  // Blocks for each matrix: enough for one entry per thread, at most `matrix_blocks`.
  const uint64_t blocks = std::min(matrix_blocks, (rows * columns + thread_lanes - 1) / thread_lanes);
  std::vector<launch> launches{{batch * blocks * thread_lanes,
      {address(a), left.batch, left.row, left.inner, x ? address(*x) : 0, address(b), right.batch,
       right.row, right.inner, f ? address(*f) : 0, factor ? factor->batch : 0,
       factor ? factor->row : 0, factor ? factor->inner : 0, bits, address(marks),
       address(previous), reinterpret_cast<uint64_t>(out.mutable_data_ptr()), batch, rows, inner,
       columns, blocks}}};
  std::vector<Tensor> kept{a, b, marks, previous, out};
  if (x) kept.push_back(*x);
  if (f) kept.push_back(*f);
  enqueue_rows(kernel(dtype, extra ? 3 : 2), launches, kept);
  return out;
}

Tensor softmax(const Tensor& ordinary, const Tensor& flags, const Tensor& weights,
               const Tensor& gradient, const Tensor& value, const Tensor* multiplier,
               uint64_t batch, uint64_t rows, uint64_t keys, uint64_t width) {
  const auto dtype = ordinary.scalar_type();
  if (!native_real(dtype)) return ordinary;
  const auto previous = operand(ordinary, dtype, "ordinary result");
  const auto p = operand(weights, dtype, "weights");
  const auto g = operand(gradient, dtype, "gradient");
  const auto v = operand(value, dtype, "value");
  std::optional<Tensor> m;
  if (multiplier) m = operand(*multiplier, dtype, "multiplier");
  TORCHLEAN_CHECK(static_cast<uint64_t>(previous.numel()) == batch * rows * keys &&
                      static_cast<uint64_t>(p.numel()) == batch * rows * keys &&
                      (!m || static_cast<uint64_t>(m->numel()) == batch * rows * keys) &&
                      static_cast<uint64_t>(g.numel()) == batch * rows * width &&
                      static_cast<uint64_t>(v.numel()) == batch * keys * width,
                  "exact recovery: softmax pullback operand sizes");
  TORCHLEAN_CHECK(previous.data_ptr() == ordinary.data_ptr(),
                  "exact recovery: the softmax pullback recovers a contiguous result in place");
  const auto marks = flag_bytes(flags, batch);
  if (batch * rows * keys == 0) return previous;
  // Blocks for each matrix: enough for one row per thread, at most `matrix_blocks`.
  const uint64_t blocks = std::min(matrix_blocks, (rows + thread_lanes - 1) / thread_lanes);
  std::vector<launch> launches{{batch * blocks * thread_lanes,
      {address(p), address(g), address(v), m ? address(*m) : 0, address(marks),
       reinterpret_cast<uint64_t>(previous.mutable_data_ptr()), batch, rows, keys, width,
       blocks}}};
  std::vector<Tensor> kept{p, g, v, marks, previous};
  if (m) kept.push_back(*m);
  enqueue_rows(kernel(dtype, 4), launches, kept);
  return previous;
}

Tensor quotient(const Tensor& ordinary, const Tensor& flags, const Tensor& a, const Tensor& b,
                const Tensor& c) {
  const auto dtype = ordinary.scalar_type();
  if (!native_real(dtype)) return ordinary;
  const auto previous = operand(ordinary, dtype, "ordinary result");
  const auto n = static_cast<uint64_t>(previous.numel());
  const auto x = operand(a, dtype, "dividend");
  const auto y = operand(b, dtype, "factor");
  const auto z = operand(c, dtype, "divisor");
  TORCHLEAN_CHECK(static_cast<uint64_t>(x.numel()) == n && static_cast<uint64_t>(y.numel()) == n &&
                      static_cast<uint64_t>(z.numel()) == n,
                  "exact recovery: quotient operand sizes");
  const auto marks = flag_bytes(flags, n);
  const auto out = aten<"empty_like">(previous);
  if (n == 0) return out;
  std::vector<launch> launches{{n,
      {address(x), address(y), address(z), address(marks), address(previous),
       reinterpret_cast<uint64_t>(out.mutable_data_ptr()), n}}};
  enqueue_rows(kernel(dtype, 5), launches, {x, y, z, marks, previous, out});
  return out;
}

Tensor mul_div(const Tensor& a, const Tensor& b, const Tensor& c) {
  const auto dtype = a.scalar_type();
  TORCHLEAN_CHECK(dtype == kFloat || dtype == kDouble,
                  "exact recovery: the fused mulDiv takes binary32 or binary64");
  return pointwise(22, {a, b, c}, "mulDiv");
}

Tensor tangent(const Tensor& a, const Tensor& b, const Tensor& c, const Tensor& da,
               const Tensor& db, const Tensor& dc, const Tensor& t1, const Tensor& t2,
               const Tensor& t3) {
  return pointwise(8, {a, b, c, da, db, dc, t1, t2, t3}, "mulDivTangent");
}

Tensor divisor(const Tensor& g, const Tensor& a, const Tensor& b, const Tensor& c,
               const Tensor& da, const Tensor& db, const Tensor& dc) {
  return pointwise(9, {g, a, b, c, da, db, dc}, "mulDivTangentBackwardDivisor");
}

namespace {

RangeWork range_work(const Tensor& like, uint64_t batch, uint64_t rows, uint64_t columns) {
  const uint64_t marks = batch * rows + batch * columns;
  auto work = aten<"zeros">({static_cast<int64_t>(6 * batch + (marks + 7) / 8)},
                            options(like).dtype(kLong));
  const auto slots = reinterpret_cast<uint64_t>(work.mutable_data_ptr());
  return {std::move(work), slots, slots + 48 * batch, slots + 48 * batch + batch * rows};
}

// One operand of `range_operands_kernel`: its contiguous `[rows, columns]` storage matrices, the
// marks it sets and the products whose slots it fills (`place` 0 for a left operand, 2 for a right
// one), with its scale for a split product.
struct RangeOperand {
  const Tensor* x = nullptr;
  uint64_t rows = 0, columns = 0, rowMarks = 0, columnMarks = 0;
  uint64_t first = 0, firstPlace = 0, second = 0, secondPlace = 0;
  double scale = 0.0;
};

uint64_t tiles(uint64_t rows, uint64_t columns) {
  return ((rows + 255) / 256) * ((columns + 31) / 32);
}

void range_operands(ScalarType dtype, const RangeOperand& a, const RangeOperand& b, bool split,
                    uint64_t batch, const std::vector<Tensor>& kept,
                    const Tensor* scaled = nullptr) {
  const auto arguments = [](const RangeOperand& o) {
    uint64_t bits = 0;
    std::memcpy(&bits, &o.scale, sizeof bits);
    return std::vector<uint64_t>{address(o.x), o.rows, o.columns, o.rowMarks, o.columnMarks,
                                 o.first, o.firstPlace, o.second, o.secondPlace, bits};
  };
  auto all = arguments(a);
  for (const auto word : arguments(b)) all.push_back(word);
  all.push_back(split ? 1 : 0);
  all.push_back(batch);
  all.push_back(address(scaled));
  std::vector<launch> launches{
      {(tiles(a.rows, a.columns) + tiles(b.rows, b.columns)) * batch * thread_lanes,
       std::move(all)}};
  enqueue_rows(kernel(dtype, 6), launches, kept);
}

// The result kernel and the finish kernel of one product (`range_results_kernel`,
// `range_finish_kernel`), the unscaled product read only without a split and when it is not the
// result itself.
Flags range_finish(const RangeWork& w, const Tensor& value, const Tensor& whole, bool split,
                   uint64_t batch, uint64_t rows, uint64_t inner, uint64_t columns) {
  const auto dtype = value.scalar_type();
  Flags out{aten<"empty.memory_format">({static_cast<int64_t>(batch)}, options(value).dtype(kBool)),
            aten<"empty.memory_format">({static_cast<int64_t>(batch)}, options(value))};
  const bool unscaled = !split && whole.data_ptr() != value.data_ptr();
  std::vector<launch> results{{tiles(rows, columns) * batch * thread_lanes,
      {address(value), unscaled ? address(whole) : 0, w.rows, w.columns, w.slots, batch, rows,
       columns}}};
  enqueue_rows(kernel(dtype, 7), results, {value, whole, w.work});
  std::vector<launch> finish{{batch,
      {w.slots, reinterpret_cast<uint64_t>(out.bytes.mutable_data_ptr()),
       reinterpret_cast<uint64_t>(out.words.mutable_data_ptr()), batch, rows, inner, columns}}};
  enqueue_rows(kernel(dtype, 12), finish, {w.work, out.bytes, out.words});
  return out;
}

}  // namespace

Flags flags(const Strided& left, const Strided& right, const Tensor& whole, const Tensor& value,
            bool split, double leftScale, double rightScale, uint64_t batch, uint64_t rows,
            uint64_t inner, uint64_t columns) {
  const auto dtype = value.scalar_type();
  TORCHLEAN_CHECK(native_real(dtype),
                  "range flags: binary32, binary64, binary16 or bfloat16 expected");
  const auto a = operand(*left.storage, dtype, "left operand");
  const auto b = operand(*right.storage, dtype, "right operand");
  const auto w = operand(whole, dtype, "unscaled product");
  const auto v = operand(value, dtype, "product");
  TORCHLEAN_CHECK(static_cast<uint64_t>(v.numel()) == batch * rows * columns &&
                      static_cast<uint64_t>(w.numel()) == batch * rows * columns,
                  "range flags: the product's size is not the batch's");
  if (batch == 0) {
    return {aten<"empty.memory_format">({0}, options(v).dtype(kBool)),
            aten<"empty.memory_format">({0}, options(v))};
  }
  const auto work = range_work(v, batch, rows, columns);
  // An operand read at `(g, x, y)` from `g * batch + x * row + y * inner`, with logical extents
  // `[extentX, extentY]`, is `[extentX, extentY]` row-major matrices when `inner` is one and the
  // transposed `[extentY, extentX]` when `row` is one. Its tracked logical axis (`x` for the rows
  // of `a`, `y` for the columns of `b`) is a storage axis, whose marks go to `marks`.
  const auto place = [&](const Tensor& t, const Strided& s, uint64_t extentX, uint64_t extentY,
                         bool trackX, uint64_t marks, uint64_t slotPlace, double scale) {
    TORCHLEAN_CHECK(s.batch == extentX * extentY &&
                        ((s.inner == 1 && s.row == extentY) || (s.row == 1 && s.inner == extentX)),
                    "range flags: an operand must be contiguous matrices or their transposes");
    const bool rowMajor = s.inner == 1 && s.row == extentY;
    RangeOperand o;
    o.x = &t;
    o.rows = rowMajor ? extentX : extentY;
    o.columns = rowMajor ? extentY : extentX;
    // The tracked axis is the storage rows exactly when it is `x` of a row-major operand or `y` of
    // a transposed one.
    (trackX == rowMajor ? o.rowMarks : o.columnMarks) = marks;
    o.first = work.slots;
    o.firstPlace = slotPlace;
    o.scale = scale;
    return o;
  };
  range_operands(dtype, place(a, left, rows, inner, true, work.rows, 0, leftScale),
                 place(b, right, inner, columns, false, work.columns, 2, rightScale), split, batch,
                 {a, b, work.work});
  return range_finish(work, v, w, split, batch, rows, inner, columns);
}

PairRange pair_operands(const Tensor& shared, const Tensor& firstRight, const Tensor& secondRight,
                        bool split, double leftScale, double rightScale, uint64_t batch,
                        uint64_t m, uint64_t n, uint64_t p, uint64_t q) {
  const auto dtype = shared.scalar_type();
  TORCHLEAN_CHECK(native_real(dtype),
                  "range flags: binary32, binary64, binary16 or bfloat16 expected");
  const auto s = operand(shared, dtype, "shared operand");
  const auto b = operand(firstRight, dtype, "right operand");
  const auto c = operand(secondRight, dtype, "right operand");
  TORCHLEAN_CHECK(static_cast<uint64_t>(s.numel()) == batch * m * n &&
                      static_cast<uint64_t>(b.numel()) == batch * n * p &&
                      static_cast<uint64_t>(c.numel()) == batch * m * q,
                  "range flags: operand sizes of a pair of products");
  PairRange out{range_work(s, batch, m, p), range_work(s, batch, n, q),
                split ? aten<"empty_like">(s) : s, split, batch, m, n, p, q};
  if (batch == 0) return out;
  // One pass over the shared `[m, n]` operand: its rows are the first product's left rows, its
  // columns the second's (whose left operand is its transpose), and its statistics both products';
  // with a split scale the pass also writes the operand times its scale.
  RangeOperand a;
  a.x = &s;
  a.rows = m;
  a.columns = n;
  a.rowMarks = out.first.rows;
  a.columnMarks = out.second.rows;
  a.first = out.first.slots;
  a.second = out.second.slots;
  a.scale = leftScale;
  RangeOperand right1;
  right1.x = &b;
  right1.rows = n;
  right1.columns = p;
  right1.columnMarks = out.first.columns;
  right1.first = out.first.slots;
  right1.firstPlace = 2;
  right1.scale = rightScale;
  range_operands(dtype, a, right1, split, batch,
                 {s, b, out.first.work, out.second.work, out.scaled}, split ? &out.scaled : nullptr);
  RangeOperand right2;
  right2.x = &c;
  right2.rows = m;
  right2.columns = q;
  right2.columnMarks = out.second.columns;
  right2.first = out.second.slots;
  right2.firstPlace = 2;
  right2.scale = rightScale;
  range_operands(dtype, right2, RangeOperand{&c}, split, batch, {c, out.second.work});
  return out;
}

std::pair<Flags, Flags> pair_flags(const PairRange& range, const Tensor& firstWhole,
                                   const Tensor& firstValue, const Tensor& secondWhole,
                                   const Tensor& secondValue) {
  const auto dtype = firstValue.scalar_type();
  const auto w1 = operand(firstWhole, dtype, "unscaled product");
  const auto v1 = operand(firstValue, dtype, "product");
  const auto w2 = operand(secondWhole, dtype, "unscaled product");
  const auto v2 = operand(secondValue, dtype, "product");
  const auto [batch, m, n, p, q] =
      std::tuple{range.batch, range.m, range.n, range.p, range.q};
  TORCHLEAN_CHECK(static_cast<uint64_t>(v1.numel()) == batch * m * p &&
                      static_cast<uint64_t>(w1.numel()) == batch * m * p &&
                      static_cast<uint64_t>(v2.numel()) == batch * n * q &&
                      static_cast<uint64_t>(w2.numel()) == batch * n * q,
                  "range flags: result sizes of a pair of products");
  if (batch == 0) {
    const auto none = [&] {
      return Flags{aten<"empty.memory_format">({0}, options(v1).dtype(kBool)),
                   aten<"empty.memory_format">({0}, options(v1))};
    };
    return {none(), none()};
  }
  return {range_finish(range.first, v1, w1, range.split, batch, m, n, p),
          range_finish(range.second, v2, w2, range.split, batch, n, m, q)};
}

std::pair<Tensor, Tensor> active(const Tensor& weights, const Tensor& gradient, uint64_t count,
                                 uint64_t keys, uint64_t width) {
  const auto dtype = weights.scalar_type();
  TORCHLEAN_CHECK(native_real(dtype),
                  "attention: binary32, binary64, binary16 or bfloat16 expected");
  const auto p = operand(weights, dtype, "weights");
  const auto g = operand(gradient, dtype, "gradient");
  TORCHLEAN_CHECK(static_cast<uint64_t>(p.numel()) == count * keys &&
                      static_cast<uint64_t>(g.numel()) == count * width,
                  "attention: active rows: operand sizes");
  auto sums = aten<"empty.memory_format">({static_cast<int64_t>(count)}, options(p));
  auto masked = aten<"empty_like">(g);
  if (count == 0) return {std::move(masked), std::move(sums)};
  std::vector<launch> launches{{(count + 7) / 8 * thread_lanes,
      {address(p), address(g), reinterpret_cast<uint64_t>(sums.mutable_data_ptr()),
       reinterpret_cast<uint64_t>(masked.mutable_data_ptr()), count, keys, width}}};
  enqueue_rows(kernel(dtype, 13), launches, {p, g, sums, masked});
  return {std::move(masked), std::move(sums)};
}

Tensor ordered(const Tensor& x, uint64_t outer, uint64_t extent, uint64_t inner) {
  const auto dtype = x.scalar_type();
  TORCHLEAN_CHECK(native_real(dtype),
                  "ordered sums: binary32, binary64, binary16 or bfloat16 expected");
  const auto input = operand(x, dtype, "input");
  TORCHLEAN_CHECK(static_cast<uint64_t>(input.numel()) == outer * extent * inner,
                  "ordered sums: the input's size is not the view's");
  auto out = aten<"empty.memory_format">({static_cast<int64_t>(outer * inner)}, options(input));
  if (outer * inner == 0) return out;
  const uint64_t threads =
      (inner == 1 ? (outer + 7) / 8 : outer * ((inner + 7) / 8)) * thread_lanes;
  std::vector<launch> launches{{threads,
      {address(input), reinterpret_cast<uint64_t>(out.mutable_data_ptr()), outer, extent,
       inner}}};
  enqueue_rows(kernel(dtype, 17), launches, {input, out});
  return out;
}

Tensor tree_pass(const Tensor& x) {
  // The kernel's tree is the block's lanes.
  static_assert(thread_lanes == 256);
  constexpr uint64_t max_blocks = 65535;
  const auto dtype = x.scalar_type();
  TORCHLEAN_CHECK(native_real(dtype),
                  "tree sum: binary32, binary64, binary16 or bfloat16 expected");
  const auto input = operand(x, dtype, "input");
  const auto n = static_cast<uint64_t>(input.numel());
  const uint64_t blocks = std::min((n + thread_lanes - 1) / thread_lanes, max_blocks);
  auto out = aten<"empty.memory_format">({static_cast<int64_t>(blocks)}, options(input));
  if (blocks == 0) return out;
  std::vector<launch> launches{{blocks * thread_lanes,
      {address(input), reinterpret_cast<uint64_t>(out.mutable_data_ptr()), n,
       blocks * thread_lanes}}};
  enqueue_rows(kernel(dtype, 18), launches, {input, out});
  return out;
}

Tensor segments(const Tensor& data, const Tensor& offsets, uint64_t count, double initial) {
  const auto dtype = data.scalar_type();
  TORCHLEAN_CHECK(native_real(dtype),
                  "ordered segments: binary32, binary64, binary16 or bfloat16 expected");
  TORCHLEAN_CHECK(data.dim() == 2 && static_cast<uint64_t>(offsets.numel()) == count + 1,
                  "ordered segments: a matrix and one offset more than segments expected");
  const auto input = operand(data, dtype, "input");
  const auto columns = static_cast<uint64_t>(input.size(1));
  auto out = aten<"empty.memory_format">(
      {static_cast<int64_t>(count), static_cast<int64_t>(columns)}, options(input));
  const uint64_t n = count * columns;
  if (n == 0) return out;
  uint64_t bits = 0;
  std::memcpy(&bits, &initial, sizeof bits);
  std::vector<launch> launches{{n,
      {address(input), address(offsets), reinterpret_cast<uint64_t>(out.mutable_data_ptr()),
       bits, columns, n}}};
  enqueue_rows(kernel(dtype, 19), launches, {input, offsets, out});
  return out;
}

Tensor extremum(const Tensor& x, uint64_t outer, uint64_t extent, uint64_t inner, bool largest,
                Nans nans) {
  // A part: 32 entries for each of 32 threads, or for one thread of a column.
  constexpr uint64_t span = 1024;
  const auto dtype = x.scalar_type();
  TORCHLEAN_CHECK(native_real(dtype),
                  "extrema: binary32, binary64, binary16 or bfloat16 expected");
  auto current = operand(x, dtype, "input");
  TORCHLEAN_CHECK(static_cast<uint64_t>(current.numel()) == outer * extent * inner && extent > 0,
                  "extrema: a nonempty axis and the input's size expected");
  const uint64_t mode = (largest ? 0 : 1) | (nans == Nans::propagate ? 2 : 0);
  if (outer * inner == 0) return aten<"empty.memory_format">({0}, options(current));
  // Parts of the fibers until one word a fiber remains: the extremum of the parts' extrema is the
  // fiber's.
  for (uint64_t width = extent;;) {
    const uint64_t parts = (width + span - 1) / span;
    auto out = aten<"empty.memory_format">({static_cast<int64_t>(outer * parts * inner)},
                                           options(current));
    const uint64_t threads = inner == 1 ? outer * parts * 32 : outer * parts * inner;
    std::vector<launch> launches{{threads,
        {address(current), reinterpret_cast<uint64_t>(out.mutable_data_ptr()), outer, width,
         inner, parts, span, mode}}};
    enqueue_rows(kernel(dtype, 20), launches, {current, out});
    if (parts == 1) return out;
    current = out;
    width = parts;
  }
}

Tensor masked_rows(const Tensor& scores, const Tensor& mask, Tensor* out, uint64_t rows,
                   uint64_t cols, uint64_t period) {
  const auto dtype = scores.scalar_type();
  TORCHLEAN_CHECK(native_real(dtype),
                  "masked softmax: binary32, binary64, binary16 or bfloat16 expected");
  const auto x = operand(scores, dtype, "scores");
  const auto m = operand(mask, dtype, "mask");
  TORCHLEAN_CHECK(static_cast<uint64_t>(x.numel()) == rows * cols && period != 0 &&
                      rows % period == 0 && static_cast<uint64_t>(m.numel()) == period * cols,
                  "masked softmax: operand sizes");
  // Mode 0 writes a new input of the softmax, mode 1 zeroes `out` in place.
  auto result = out ? *out : aten<"empty_like">(x);
  TORCHLEAN_CHECK(result.is_contiguous() && static_cast<uint64_t>(result.numel()) == rows * cols,
                  "masked softmax: the result must be contiguous");
  if (rows * cols == 0) return result;
  std::vector<launch> launches{{(rows + 7) / 8 * thread_lanes,
      {address(x), address(m), reinterpret_cast<uint64_t>(result.mutable_data_ptr()),
       out ? 1ULL : 0ULL, rows, cols, period}}};
  enqueue_rows(kernel(dtype, 16), launches, {x, m, result});
  return result;
}

void values(uint64_t mode, const Tensor& weights, const Tensor& dp, const Tensor* multiplier,
            const Tensor& active, const Tensor& gradient, const Tensor& value, const Tensor& dv,
            const Tensor& ds, const Tensor* dm, const Tensor* dy, const Tensor* anchors,
            const Tensor* dots, const Tensor& slots, uint64_t batch, uint64_t rows, uint64_t keys,
            uint64_t width) {
  const auto dtype = weights.scalar_type();
  TORCHLEAN_CHECK(native_real(dtype),
                  "attention values pullback: binary32, binary64, binary16 or bfloat16 expected");
  for (const Tensor* t : {&weights, &dp, &active, &gradient, &value, &dv, &ds, &slots, multiplier,
                          dm, dy, anchors, dots})
    TORCHLEAN_CHECK(!t || t->is_contiguous(), "attention values pullback: contiguous operands");
  // Rows of a block, `TL_ROWS` of `values_kernel`: 2 for binary64 and 4 for the other formats.
  const uint64_t perBlock = dtype == kDouble ? 2 : 4;
  const uint64_t rowBlocks = (batch * rows + perBlock - 1) / perBlock;
  // Blocks for each matrix's value checks: enough for one entry per thread, at most 64, at least
  // one, so that every block of the grid has a matrix.
  const uint64_t valueBlocks = std::max<uint64_t>(
      1, std::min<uint64_t>(64, (keys * width + thread_lanes - 1) / thread_lanes));
  const uint64_t blocks = rowBlocks + (mode == 1 ? 0 : batch * valueBlocks);
  std::vector<launch> launches{{blocks * thread_lanes,
      {address(weights), address(dp), address(multiplier), address(active), address(gradient),
       address(value), address(dv), address(ds), address(dm), address(dy), address(anchors),
       address(dots), address(slots), mode, batch, rows, keys, width, rowBlocks, valueBlocks}}};
  std::vector<Tensor> kept{weights, dp, active, gradient, value, dv, ds, slots};
  for (const Tensor* t : {multiplier, dm, dy, anchors, dots})
    if (t) kept.push_back(*t);
  enqueue_rows(kernel(dtype, 14), launches, kept);
}

Tensor asks(const Tensor& slots, const Tensor& range, uint64_t batch) {
  const auto out =
      aten<"empty.memory_format">({static_cast<int64_t>(batch)}, options(range).dtype(kBool));
  if (batch == 0) return out;
  std::vector<launch> launches{{batch,
      {address(slots), address(range), reinterpret_cast<uint64_t>(out.mutable_data_ptr()),
       batch}}};
  enqueue_rows(kernel(range.scalar_type(), 15), launches, {slots, range, out});
  return out;
}

std::pair<Tensor, Tensor> rescaled(const Tensor& x, const Tensor& flag, const Tensor& xHat,
                                   const Tensor& invStd, const Tensor& root, uint64_t outer,
                                   uint64_t rows, uint64_t inner, bool negative) {
  const auto dtype = x.scalar_type();
  TORCHLEAN_CHECK(native_real(dtype),
                  "batch_norm: binary32, binary64, binary16 or bfloat16 expected");
  const auto input = operand(x, dtype, "input");
  const auto f = operand(flag, dtype, "row flags");
  const auto normalized = operand(xHat, dtype, "normalized input");
  const auto inverse = operand(invStd, dtype, "inverse standard deviation");
  const auto r = operand(root, dtype, "root of epsilon");
  const uint64_t cols = outer * inner;
  TORCHLEAN_CHECK(static_cast<uint64_t>(input.numel()) == rows * cols &&
                      static_cast<uint64_t>(f.numel()) == rows &&
                      static_cast<uint64_t>(normalized.numel()) == rows * cols &&
                      static_cast<uint64_t>(inverse.numel()) == rows &&
                      static_cast<uint64_t>(r.numel()) == rows,
                  "batch_norm: rescaled rows: operand sizes");
  auto xHatOut = aten<"empty_like">(normalized);
  auto invStdOut = aten<"empty_like">(inverse);
  if (rows == 0 || cols == 0) return {normalized, inverse};
  // The power of two of `Normalization.normalizedRows`, 2 ^ (Nat.log2 cols + 2).
  const uint64_t p = uint64_t{1} << (63 - __builtin_clzll(cols) + 2);
  std::vector<launch> launches{{rows * thread_lanes,
      {address(input), address(f), address(normalized), address(inverse), address(r),
       reinterpret_cast<uint64_t>(xHatOut.mutable_data_ptr()),
       reinterpret_cast<uint64_t>(invStdOut.mutable_data_ptr()), rows, outer, inner, p,
       negative ? 1u : 0u}}};
  enqueue_rows(kernel(dtype, 10), launches,
               {input, f, normalized, inverse, r, xHatOut, invStdOut});
  return {std::move(xHatOut), std::move(invStdOut)};
}

Tensor halved(const Tensor& xHat, const Tensor& x, const Tensor& mean, const Tensor& denominator) {
  return pointwise(11, {xHat, x, mean, denominator}, "batch_norm with running statistics");
}

std::pair<Tensor, Tensor> moments(const Tensor& x, const Tensor& mean, const Tensor& variance,
                                  uint64_t rows, uint64_t cols) {
  const auto dtype = x.scalar_type();
  TORCHLEAN_CHECK(native_real(dtype),
                  "rescaled moments: binary32, binary64, binary16 or bfloat16 expected");
  const auto input = operand(x, dtype, "rows");
  const auto m = operand(mean, dtype, "mean");
  const auto v = operand(variance, dtype, "variance");
  TORCHLEAN_CHECK(static_cast<uint64_t>(input.numel()) == rows * cols &&
                      static_cast<uint64_t>(m.numel()) == rows &&
                      static_cast<uint64_t>(v.numel()) == rows,
                  "rescaled moments: operand sizes");
  if (rows == 0) return {m, v};
  auto meanOut = aten<"empty_like">(m);
  auto varianceOut = aten<"empty_like">(v);
  std::vector<launch> launches{{rows,
      {address(input), address(m), address(v),
       reinterpret_cast<uint64_t>(meanOut.mutable_data_ptr()),
       reinterpret_cast<uint64_t>(varianceOut.mutable_data_ptr()), rows, cols}}};
  enqueue_rows(kernel(dtype, 21), launches, {input, m, v, meanOut, varianceOut});
  return {std::move(meanOut), std::move(varianceOut)};
}

}  // namespace torchlean::exact

// The rows of attention's weights that its values pullback keeps and the gradient masked to them
// (`TorchLean.LibTorch.Buffer.attentionValuesBackward`): for each of the `count` rows of the
// `[count, keys]` weights, its fold in order from `+0` in the format (the sum that
// `torchlean_cuda_buffer_reduce_sum_axis` folds with deterministic algorithms), and the row of the
// `[count, width]` gradient where that sum is nonzero (a NaN included) and `+0` elsewhere, as
// `Buffer.mask` selects. Returns `(masked gradient, sums)`; one kernel, on the device.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_attention_active(
    b_lean_obj_arg weightsObj, b_lean_obj_arg gradientObj, uint32_t count, uint32_t keys,
    uint32_t width) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_attention_active, weightsObj, gradientObj, count, keys,
                       width);
  using namespace torchlean;
  return invoke([&] {
    const auto p = checked(weightsObj, {count, keys});
    const auto g = checked(gradientObj, {count, width});
    TORCHLEAN_CHECK(p.scalar_type() == g.scalar_type(), "attention: active rows: dtype mismatch");
    auto [masked, sums] = exact::active(p, g, count, keys, width);
    return product(std::move(masked), std::move(sums));
  });
}

// The cotangents `(ds, dv, dm)` of attention's normalized product from the products of its
// pullback (`TorchLean.LibTorch.Buffer.attentionValuesBackward`): the weights `[batch, rows,
// keys]`, the gradient masked to the active rows (`torchlean_cuda_buffer_attention_active`, whose
// row sums are `active`), the value `[batch, keys, width]`, the multiplier (an empty buffer beside
// scores that have entries is the multiplier one), `dp`, the product of the masked gradient and the
// transposed value with its range flags `range`, and `dv`, the value cotangent. The steps of the
// pullback before its recovery run in one kernel on words (`values_kernel`): `dp` kept on the
// active rows and where a weight is nonzero, times the multiplier, the centered softmax pullback of
// `Buffer.softmaxByRowBackward` with its dot folded in order from `+0` under deterministic
// algorithms and ATen's sum of each row otherwise, and with `requested` the multiplier cotangent
// `dp ⊙ weights` on the active rows. A matrix asks for its exact recovery when its range flag is
// set, a pointwise factor `weights * multiplier` of it loses range, or a score, multiplier or value
// cotangent of it is not finite, and every entry of its weights, masked gradient, value and
// multiplier is finite; such a matrix gets the centered softmax pullback of `exact::softmax`, the
// multiplier cotangent `weights ⊙ (gradient valueᵀ)` and the value cotangent
// `(weights ⊙ multiplier)ᵀ gradient`, each entry exact and rounded once, and the other matrices
// keep theirs. Without `requested` the third result is empty. Every decision and recomputation runs
// on the device.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_attention_values_finish(
    b_lean_obj_arg weightsObj, b_lean_obj_arg gradientObj, b_lean_obj_arg valueObj,
    b_lean_obj_arg multiplierObj, b_lean_obj_arg dpObj, b_lean_obj_arg dvObj,
    b_lean_obj_arg rangeObj, b_lean_obj_arg activeObj, uint32_t batch, uint32_t rows,
    uint32_t keys, uint32_t width, uint8_t requested) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_attention_values_finish, weightsObj, gradientObj,
                       valueObj, multiplierObj, dpObj, dvObj, rangeObj, activeObj, batch, rows,
                       keys, width, requested);
  using namespace torchlean;
  return invoke([&] {
    const uint64_t scores = uint64_t{rows} * keys, values = uint64_t{keys} * width,
                   inputs = uint64_t{rows} * width, count = uint64_t{batch} * rows;
    const auto p = checked(weightsObj, {batch, rows, keys});
    const auto g = checked(gradientObj, {batch, rows, width});
    const auto v = checked(valueObj, {batch, keys, width});
    // An empty multiplier beside scores that have entries: the multiplier one.
    const bool weighted = tensor(multiplierObj).numel() != 0 || batch * scores == 0;
    std::optional<Tensor> m;
    if (weighted) m = checked(multiplierObj, {batch, rows, keys});
    TORCHLEAN_CHECK(weighted || !requested,
                    "attention values pullback: a multiplier cotangent without a multiplier");
    const auto dp = checked(dpObj, {batch, rows, keys});
    const auto dv = checked(dvObj, {batch, keys, width});
    const auto range = checked(rangeObj, {batch});
    const auto active = checked(activeObj, {count});
    const auto dtype = p.scalar_type();
    for (const Tensor* t : {&g, &v, &dp, &dv, &range, &active})
      TORCHLEAN_CHECK(t->scalar_type() == dtype, "attention values pullback: dtype mismatch");
    TORCHLEAN_CHECK(!m || m->scalar_type() == dtype, "attention values pullback: dtype mismatch");
    auto ds = aten<"empty_like">(p);
    auto dm = requested ? aten<"empty_like">(p) : no_entries(p);
    if (batch == 0) return product(std::move(ds), aten<"clone">(dv), std::move(dm));
    const Tensor* multiplier = m ? &*m : nullptr;
    const auto slots = aten<"zeros">({2 * static_cast<int64_t>(batch)}, options(p).dtype(kLong));
    const auto run = [&](uint64_t mode, const Tensor* dy, const Tensor* anchors,
                         const Tensor* dots) {
      exact::values(mode, p, dp, multiplier, active, g, v, dv, ds, requested ? &dm : nullptr, dy,
                    anchors, dots, slots, batch, rows, keys, width);
    };
    if (unstable::deterministic()) {
      run(0, nullptr, nullptr, nullptr);
    } else {
      // The dot of each row is ATen's sum of its terms, as `torchlean_cuda_buffer_reduce_sum_axis`
      // sums without deterministic algorithms.
      const auto dy = aten<"empty_like">(p);
      const auto anchors = aten<"empty.memory_format">({static_cast<int64_t>(count)}, options(p));
      run(1, &dy, &anchors, nullptr);
      const auto dots = aten<"sum.dim_IntList">(
          torchlean::reshape(dy, {static_cast<int64_t>(count), static_cast<int64_t>(keys)}), {1});
      run(2, &dy, &anchors, &dots);
    }
    const auto ask = exact::asks(slots, range, batch);
    // dm[g, i, j] = p[g, i, j] * Σ_k gradient[g, i, k] value[g, j, k], in place.
    const exact::Strided gradientRows{&g, inputs, width, 1};
    const exact::Strided valueColumns{&v, values, 1, width};
    const exact::Strided weightEntries{&p, scores, keys, 1};
    if (requested)
      dm = exact::contraction(dm, ask, gradientRows, nullptr, valueColumns, &weightEntries, 1.0,
                              batch, rows, width, keys, true);
    // dv[g, key, j] = Σ_r p[g, r, key] m[g, r, key] gradient[g, r, j], without `m` for the
    // multiplier one.
    const exact::Strided weightColumns{&p, scores, 1, keys};
    auto dvExact = exact::contraction(dv, ask, weightColumns, multiplier, gradientRows, nullptr,
                                      1.0, batch, keys, rows, width);
    ds = exact::softmax(ds, ask, p, g, v, multiplier, batch, rows, keys, width);
    return product(std::move(ds), std::move(dvExact), std::move(dm));
  });
}

// `Context.mulDivTangent a b c da db dc` per entry from its terms `t1 = mulDiv da b c`,
// `t2 = mulDiv a db c` and `t3 = mulDivSquare dc a b c` (`exact::tangent`), on the device.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_mul_div_tangent(
    b_lean_obj_arg aObj, b_lean_obj_arg bObj, b_lean_obj_arg cObj, b_lean_obj_arg daObj,
    b_lean_obj_arg dbObj, b_lean_obj_arg dcObj, b_lean_obj_arg t1Obj, b_lean_obj_arg t2Obj,
    b_lean_obj_arg t3Obj) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_mul_div_tangent, aObj, bObj, cObj, daObj, dbObj,
                       dcObj, t1Obj, t2Obj, t3Obj);
  using namespace torchlean;
  return invoke([&] {
    return box(exact::tangent(tensor(aObj), tensor(bObj), tensor(cObj), tensor(daObj),
                              tensor(dbObj), tensor(dcObj), tensor(t1Obj), tensor(t2Obj),
                              tensor(t3Obj)));
  });
}

// `Context.mulDivTangentBackwardDivisor g a b c da db dc` per entry (`exact::divisor`), on the
// device.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_mul_div_tangent_backward_divisor(
    b_lean_obj_arg gObj, b_lean_obj_arg aObj, b_lean_obj_arg bObj, b_lean_obj_arg cObj,
    b_lean_obj_arg daObj, b_lean_obj_arg dbObj, b_lean_obj_arg dcObj) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_mul_div_tangent_backward_divisor, gObj, aObj, bObj,
                       cObj, daObj, dbObj, dcObj);
  using namespace torchlean;
  return invoke([&] {
    return box(exact::divisor(tensor(gObj), tensor(aObj), tensor(bObj), tensor(cObj),
                              tensor(daObj), tensor(dbObj), tensor(dcObj)));
  });
}

// Batch normalization's rescaled rows (`exact::rescaled`): for the channel rows of the
// `(outer, rows, inner)` view of `x` with their flags `flag` (NaN where a centered entry is not
// finite), ordinary normalized input `xHat` and inverse standard deviation `invStd`, a flagged row
// takes, for each of those that is not finite, the steps of `Normalization.normalizedRows` on
// `x / p` where they give a finite value; `root` holds each row's `sqrt |epsilon|` in the format,
// `negative` epsilon's sign. Returns `(xHat, invStd)`. The decision and the steps run on the device.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_batch_norm_rescaled(
    b_lean_obj_arg xObj, b_lean_obj_arg flagObj, b_lean_obj_arg xHatObj,
    b_lean_obj_arg invStdObj, b_lean_obj_arg rootObj, uint32_t outer, uint32_t rows,
    uint32_t inner, uint8_t negative) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_batch_norm_rescaled, xObj, flagObj, xHatObj,
                       invStdObj, rootObj, outer, rows, inner, negative);
  using namespace torchlean;
  return invoke([&] {
    auto [xHat, invStd] = exact::rescaled(tensor(xObj), tensor(flagObj), tensor(xHatObj),
                                          tensor(invStdObj), tensor(rootObj), outer, rows, inner,
                                          negative != 0);
    return product(std::move(xHat), std::move(invStd));
  });
}

// The rescaled retry of the statistics of the `rows` rows of the row-major `[rows, cols]` buffer
// `x` (`exact::moments`), from their plain means and two-pass population variances: each plain
// value that is not finite becomes, where the row's largest magnitude is finite, its value from the
// row scaled by that magnitude; every other value is copied. Returns `(mean, variance)`. The
// decision and the steps run on the device.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_rescaled_moments(
    b_lean_obj_arg xObj, b_lean_obj_arg meanObj, b_lean_obj_arg varianceObj, uint64_t rows,
    uint64_t cols) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_rescaled_moments, xObj, meanObj, varianceObj, rows,
                       cols);
  using namespace torchlean;
  return invoke([&] {
    auto [mean, variance] =
        exact::moments(tensor(xObj), tensor(meanObj), tensor(varianceObj), rows, cols);
    return product(std::move(mean), std::move(variance));
  });
}

// Batch normalization's halved quotient with running statistics (`exact::halved`): each entry of
// `xHat` that is not finite becomes `(x / 2 - mean / 2) / (denominator / 2)` where that is finite,
// for operands of one size; on the device.
extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_buffer_batch_norm_halved(
    b_lean_obj_arg xHatObj, b_lean_obj_arg xObj, b_lean_obj_arg meanObj,
    b_lean_obj_arg denominatorObj) {
  TORCHLEAN_REPLAYABLE(torchlean_cuda_buffer_batch_norm_halved, xHatObj, xObj, meanObj,
                       denominatorObj);
  using namespace torchlean;
  return invoke([&] {
    return box(exact::halved(tensor(xHatObj), tensor(xObj), tensor(meanObj),
                             tensor(denominatorObj)));
  });
}
