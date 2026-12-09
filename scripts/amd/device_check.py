"""The device path of the GPU checks, before anything of TorchLean is built: compile kernels shaped
like the generated ones with the runtime compiler and the options of the bridge (hipRTC and
csrc/libtorch/hiprtc.cpp on ROCm, NVRTC and nvrtc.cpp on CUDA), load them on device 0, launch them
on torch's buffers, and compare each result bit for bit with a CPU computation. The kernels check
that a product and a sum are not fused, that subnormals are kept, that float32 division and square
root round correctly, that the bundled header (binary.h) rounds binary16 and bfloat16 sums,
products and quotients once, and read the device's lane width. They also count the lanes where
`__fsqrt_rn` is not the correctly rounded root, for information: CUDA's is, while HIP's is the bare
`v_sqrt_f32` (1 ulp) whatever the options, and only `sqrtf` has the correction step. No generated
kernel takes a square root.

Usage: python3 scripts/amd/device_check.py <tree> <rocm|cuda> [architecture]

With an architecture (gfx950, sm_80), it only compiles the kernels for it, which needs no device.
It prints the device's facts and one line per check, and exits 1 if a check fails. lease.sh runs it
after installing torch, so that a node whose runtime compiler or module launch does not work shows
it within minutes, in its own log, before the build.
"""
import ctypes
import glob
import re
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch

tree, runtime = Path(sys.argv[1]), sys.argv[2]
assert runtime in ("rocm", "cuda"), runtime
offline_architecture = sys.argv[3] if len(sys.argv) > 3 else None
torch_lib = Path(torch.__file__).parent / "lib"
lanes = 1024
block = 256

LANE_WIDTH = r'''
extern "C" __global__ void torchlean_kernel(long long* out, unsigned long long n) {
  if (blockIdx.x == 0 && threadIdx.x == 0) out[0] = warpSize;
}'''

SINGLE = r'''
extern "C" __global__ void torchlean_kernel(const float* a, const float* b, const float* c,
    float* sum, float* fused, float* quotient, float* root, float* product, float* raw_root,
    unsigned long long n) {
  unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  sum[i] = __fadd_rn(__fmul_rn(a[i], b[i]), c[i]);
  fused[i] = __fmaf_rn(a[i], b[i], c[i]);
  quotient[i] = __fdiv_rn(a[i], b[i]);
  root[i] = sqrtf(fabsf(a[i]));
  product[i] = a[i] * b[i];
  raw_root[i] = __fsqrt_rn(fabsf(a[i]));
}'''

DOUBLE = r'''
extern "C" __global__ void torchlean_kernel(const double* a, const double* b, const double* c,
    double* sum, double* quotient, unsigned long long n) {
  unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  sum[i] = __dadd_rn(__dmul_rn(a[i], b[i]), c[i]);
  quotient[i] = __ddiv_rn(a[i], b[i]);
}'''

NARROW = r'''#include "torchlean_binary.cuh"
using scalar = FORMAT;
extern "C" __global__ void torchlean_kernel(const scalar* a, const scalar* b, scalar* sum,
    scalar* product, scalar* quotient, unsigned long long n) {
  unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  sum[i] = a[i] + b[i];
  product[i] = a[i] * b[i];
  quotient[i] = a[i] / b[i];
}'''

NARROW_FORMATS = (("binary16", "TLBinary<5, 10, 15LL, 0>", torch.float16),
                  ("bfloat16", "TLBinary<8, 7, 127LL, 0>", torch.bfloat16))


def options_of(source: str) -> list[str]:
    """The options after the target in the bridge's compiler source, read from it."""
    text = (tree / "csrc/libtorch" / source).read_text()
    text = text[text.index("const char* options[]"):]
    return re.findall(r'"(-[^"]+)"', text[:text.index("};")])


binary_h = (tree / "csrc/libtorch/binary.h").read_text()
header = binary_h[binary_h.index('R"CUDA(') + len('R"CUDA('):binary_h.index(')CUDA"')]


class Runtime:
    """The runtime compiler and the module calls of the bridge's runtime, through ctypes."""

    def __init__(self, architecture: str | None) -> None:
        offline = architecture is not None
        if runtime == "rocm":
            # libhiprtc needs comgr and the HSA runtime by soname and has no runpath: load the
            # wheel's first, so that the loader takes those and not a ROCm installation's.
            for name in ("libnuma.so.1", "libamd_comgr.so", "libhsa-runtime64.so"):
                if (torch_lib / name).exists():
                    ctypes.CDLL(str(torch_lib / name), mode=ctypes.RTLD_GLOBAL)
            self.rtc = ctypes.CDLL(str(torch_lib / "libhiprtc.so"))
            self.prefix = "hiprtc"
            self.architecture = architecture or torch.cuda.get_device_properties(0).gcnArchName
            self.options = [f"--offload-arch={self.architecture}", *options_of("hiprtc.cpp")]
            self.code = ("GetCodeSize", "GetCode")
        else:
            self.rtc = ctypes.CDLL(self.nvrtc())
            self.prefix = "nvrtc"
            if not architecture:
                major, minor = torch.cuda.get_device_capability(0)
                architecture = f"sm_{major}{minor}"
            self.architecture = architecture
            self.options = [f"--gpu-architecture={self.architecture}", *options_of("nvrtc.cpp")]
            self.code = ("GetCUBINSize", "GetCUBIN")
        getattr(self.rtc, f"{self.prefix}GetErrorString").restype = ctypes.c_char_p
        self.device = None
        if not offline:
            if runtime == "rocm":
                self.device = ctypes.CDLL(str(torch_lib / "libamdhip64.so"))
                self.device.hipGetErrorString.restype = ctypes.c_char_p
            else:
                self.device = ctypes.CDLL("libcuda.so.1")

    @staticmethod
    def nvrtc() -> str:
        """The NVRTC of torch's CUDA wheels, with its builtins loaded as nvrtc.cpp loads them."""
        for root in [Path(p) for p in sys.path if p]:
            for found in sorted(glob.glob(str(root / "nvidia/*/lib/libnvrtc.so.*"))):
                for builtins in glob.glob(str(Path(found).parent / "libnvrtc-builtins.so.*")):
                    ctypes.CDLL(builtins, mode=ctypes.RTLD_GLOBAL)
                return found
        return "libnvrtc.so"

    def rtc_call(self, name: str, *args) -> None:
        result = getattr(self.rtc, f"{self.prefix}{name}")(*args)
        if result != 0:
            text = getattr(self.rtc, f"{self.prefix}GetErrorString")(result).decode()
            raise RuntimeError(f"{self.prefix}{name}: {text}")

    def device_call(self, name: str, *args) -> None:
        if runtime == "rocm":
            result = getattr(self.device, f"hip{name}")(*args)
            if result != 0:
                raise RuntimeError(f"hip{name}: {self.device.hipGetErrorString(result).decode()}")
        else:
            result = getattr(self.device, f"cu{name}")(*args)
            if result != 0:
                text = ctypes.c_char_p()
                self.device.cuGetErrorString(result, ctypes.byref(text))
                raise RuntimeError(f"cu{name}: {(text.value or b'?').decode()}")

    def compile(self, source: str) -> bytes:
        program = ctypes.c_void_p()
        headers = (ctypes.c_char_p * 1)(header.encode())
        names = (ctypes.c_char_p * 1)(b"torchlean_binary.cuh")
        self.rtc_call("CreateProgram", ctypes.byref(program), source.encode(),
                      b"torchlean_kernel.cu", 1, headers, names)
        try:
            options = (ctypes.c_char_p * len(self.options))(*[o.encode() for o in self.options])
            compiled = getattr(self.rtc, f"{self.prefix}CompileProgram")(
                program, len(self.options), options)
            size = ctypes.c_size_t()
            self.rtc_call("GetProgramLogSize", program, ctypes.byref(size))
            log = ctypes.create_string_buffer(max(size.value, 1))
            self.rtc_call("GetProgramLog", program, log)
            if compiled != 0:
                raise RuntimeError(f"compilation failed:\n{log.value.decode(errors='replace')}")
            # Both calls are checked, as the bridge checks them, and the size is the code's own: a
            # failed size query would otherwise leave the log's size and an unfilled buffer.
            code_size = ctypes.c_size_t()
            self.rtc_call(self.code[0], program, ctypes.byref(code_size))
            if code_size.value == 0:
                raise RuntimeError(f"{self.prefix}{self.code[0]}: the compiler returned no code")
            code = ctypes.create_string_buffer(code_size.value)
            self.rtc_call(self.code[1], program, code)
            return code.raw
        finally:
            getattr(self.rtc, f"{self.prefix}DestroyProgram")(ctypes.byref(program))

    def launch(self, source: str, arguments: list, count: int) -> None:
        """Compile `source`, then run `torchlean_kernel` over `count` lanes on torch's stream."""
        code = self.compile(source)
        module, function = ctypes.c_void_p(), ctypes.c_void_p()
        launch, synchronize = (("ModuleLaunchKernel", "DeviceSynchronize") if runtime == "rocm"
                               else ("LaunchKernel", "CtxSynchronize"))
        self.device_call("ModuleLoadData", ctypes.byref(module), code)
        try:
            self.device_call("ModuleGetFunction", ctypes.byref(function), module,
                             b"torchlean_kernel")
            values = []
            for argument in arguments:
                if isinstance(argument, torch.Tensor):
                    values.append(ctypes.c_void_p(argument.data_ptr()))
                else:
                    values.append(ctypes.c_ulonglong(argument))
            pointers = (ctypes.c_void_p * len(values))(
                *[ctypes.cast(ctypes.byref(v), ctypes.c_void_p) for v in values])
            stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
            grid = (count + block - 1) // block
            self.device_call(launch, function, grid, 1, 1, block, 1, 1, 0, stream, pointers, None)
            self.device_call(synchronize)
        finally:
            self.device_call("ModuleUnload", module)


def round_float32(exact: Fraction) -> np.float32:
    """`exact` rounded to the nearest float32, ties to even, with IEEE overflow."""
    largest = Fraction(2 ** 128 - 2 ** 104)
    if abs(exact) >= largest + Fraction(2 ** 103):
        return np.float32(np.inf if exact > 0 else -np.inf)
    best = np.float32(float(exact))
    if not np.isfinite(best):
        best = np.float32(float(largest if exact > 0 else -largest))
    for neighbor in (np.nextafter(best, np.float32(-np.inf)),
                     np.nextafter(best, np.float32(np.inf))):
        if not np.isfinite(neighbor):
            continue
        here, there = abs(Fraction(float(best)) - exact), abs(Fraction(float(neighbor)) - exact)
        if there < here or (there == here and int(neighbor.view(np.uint32)) % 2 == 0):
            best = neighbor
    return best


def fused_float32(a: np.float32, b: np.float32, c: np.float32) -> np.float32:
    """IEEE 754's fused `a * b + c` in float32: the exact value rounded once, ties to even."""
    if not (np.isfinite(a) and np.isfinite(b)):
        # A product with an infinite or NaN factor is infinite or NaN exactly, as when rounded.
        with np.errstate(all="ignore"):
            return a * b + c
    if not np.isfinite(c):
        # The exact product of finite factors is finite, even where its rounding overflows.
        return c
    exact = Fraction(float(a)) * Fraction(float(b)) + Fraction(float(c))
    if exact == 0:
        # An exact zero is -0 when it adds two zeros of sign -, and +0 when it cancels.
        negative = (a == 0 or b == 0) and np.signbit(a) != np.signbit(b) and np.signbit(c)
        return np.float32(-0.0 if negative else 0.0)
    return round_float32(exact)


def random_words(generator, count: int, bits: int) -> np.ndarray:
    """Random encodings: every exponent, so subnormals, zeros, infinities and NaNs too."""
    dtype = {16: np.uint16, 32: np.uint32, 64: np.uint64}[bits]
    return generator.integers(0, 2 ** bits, size=count, dtype=np.uint64).astype(dtype)


def report(name: str, got: np.ndarray, want: np.ndarray, inputs: list) -> bool:
    """Compare encodings; NaNs compare by being NaNs, since payloads are the device's."""
    got_bits, want_bits = got.view(f"u{got.itemsize}"), want.view(f"u{want.itemsize}")
    both_nan = np.isnan(got.astype(np.float64)) & np.isnan(want.astype(np.float64))
    wrong = np.nonzero((got_bits != want_bits) & ~both_nan)[0]
    if len(wrong) == 0:
        print(f"  {name}: passed, {len(got)} lanes bit for bit")
        return True
    print(f"  {name}: FAILED in {len(wrong)} of {len(got)} lanes; the first:")
    for i in wrong[:5]:
        operands = ", ".join(f"{x[i]!r} (0x{int(x.view(f'u{x.itemsize}')[i]):x})" for x in inputs)
        print(f"    lane {i}: {operands} -> got {got[i]!r} (0x{int(got_bits[i]):x}), "
              f"want {want[i]!r} (0x{int(want_bits[i]):x})")
    return False


def on_device(array: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(array.copy()).cuda()


def compile_only(architecture: str) -> int:
    rt = Runtime(architecture)
    print(f"compiler options: {' '.join(rt.options)}")
    sources = {"lane width": LANE_WIDTH, "float32": SINGLE, "float64": DOUBLE}
    for name, form, _ in NARROW_FORMATS:
        sources[name] = NARROW.replace("FORMAT", form)
    for name, source in sources.items():
        print(f"  {name}: {len(rt.compile(source))} bytes of code for {architecture}")
    return 0


def main() -> int:
    if offline_architecture:
        return compile_only(offline_architecture)
    if not torch.cuda.is_available():
        print("device_check: torch sees no device")
        return 1
    properties = torch.cuda.get_device_properties(0)
    print(f"torch {torch.__version__}, hip {torch.version.hip}, cuda {torch.version.cuda}, "
          f"{torch.cuda.device_count()} devices")
    print(f"device 0: {properties.name}, {properties.total_memory >> 30} GiB, "
          f"{properties.multi_processor_count} compute units, warp size "
          f"{getattr(properties, 'warp_size', '?')}, gcnArchName "
          f"{getattr(properties, 'gcnArchName', '-')}")
    rt = Runtime(None)
    print(f"compiler options: {' '.join(rt.options)}")
    generator = np.random.default_rng(20261202)
    ok = True

    # The lane width that device code sees; no generated kernel depends on it.
    width = torch.zeros(1, dtype=torch.int64, device="cuda")
    rt.launch(LANE_WIDTH, [width, 1], 1)
    print(f"  warpSize in device code: {int(width.item())}")

    # float32: a product and a sum stay two roundings, as with NVRTC's --fmad=false, and fmaf is
    # one. The first lanes are cases where the two differ, the result is subnormal, a product
    # that overflows when rounded meets an infinite addend, or the fused zero is -0; half of the
    # others have moderate exponents, the rest any encoding.
    a, b, c = (random_words(generator, lanes, 32).view(np.float32) for _ in range(3))
    special = np.array([[1 + 2 ** -13, 1 + 2 ** -13, -(1 + 2 ** -12)],
                        [1 - 2 ** -13, 1 + 2 ** -13, -1.0],
                        [2 ** -100, 2 ** -30, 0.0],
                        [2 ** -149, 3.0, 2 ** -148],
                        [2 ** 100, 2 ** 100, -np.inf],
                        [-0.0, 1.0, -0.0]], dtype=np.float32)
    fixed = len(special)
    a[:fixed], b[:fixed], c[:fixed] = special.T
    half = lanes // 2
    a[fixed:half], b[fixed:half], c[fixed:half] = (
        generator.uniform(-4, 4, (3, half - fixed)).astype(np.float32))
    out = [torch.empty(lanes, dtype=torch.float32, device="cuda") for _ in range(6)]
    rt.launch(SINGLE, [on_device(a), on_device(b), on_device(c), *out, lanes], lanes)
    got = [t.cpu().numpy() for t in out]
    with np.errstate(all="ignore"):
        want_sum, want_quotient, want_root = (a * b) + c, a / b, np.sqrt(np.abs(a))
    want_fused = np.array([fused_float32(*operands) for operands in zip(a, b, c)],
                          dtype=np.float32)
    ok &= report("float32 product then sum, two roundings", got[0], want_sum, [a, b, c])
    ok &= report("float32 fmaf, one rounding", got[1], want_fused, [a, b, c])
    ok &= report("float32 division, correctly rounded", got[2], want_quotient, [a, b])
    ok &= report("float32 square root, correctly rounded", got[3], want_root, [a])
    with np.errstate(all="ignore"):
        ok &= report("float32 product, subnormals kept", got[4], a * b, [a, b])
    finite = np.isfinite(want_root)
    differ = int(np.sum((got[5].view(np.uint32) != want_root.view(np.uint32)) & finite))
    print(f"  float32 __fsqrt_rn (information): {differ} of {int(np.sum(finite))} finite lanes "
          "differ from the correctly rounded root")

    # float64 products, sums and quotients.
    a, b, c = (random_words(generator, lanes, 64).view(np.float64) for _ in range(3))
    a[:half], b[:half], c[:half] = generator.uniform(-4, 4, (3, half))
    out = [torch.empty(lanes, dtype=torch.float64, device="cuda") for _ in range(2)]
    rt.launch(DOUBLE, [on_device(a), on_device(b), on_device(c), *out, lanes], lanes)
    with np.errstate(all="ignore"):
        ok &= report("float64 product then sum, two roundings", out[0].cpu().numpy(),
                     (a * b) + c, [a, b, c])
        ok &= report("float64 division, correctly rounded", out[1].cpu().numpy(), a / b, [a, b])

    # binary16 and bfloat16 through the bundled header: hardware sums and products where the
    # header uses them, and its software quotient. The float32 result of two such operands, then
    # rounded to the narrow format, is the correctly rounded one (float32 has more than twice
    # their precision plus two bits). Results compare as float32, which holds them exactly.
    for name, form, dtype in NARROW_FORMATS:
        x, y = (torch.from_numpy(random_words(generator, lanes, 16).view(np.int16)).view(dtype)
                for _ in range(2))
        x, y = torch.where(x.isfinite(), x, 1), torch.where(y.isfinite(), y, 1)
        out = [torch.empty(lanes, dtype=dtype, device="cuda") for _ in range(3)]
        rt.launch(NARROW.replace("FORMAT", form), [x.cuda(), y.cuda(), *out, lanes], lanes)
        xf, yf = x.float(), y.float()
        wants = (xf + yf, xf * yf, xf / yf)
        for label, got_narrow, want in zip(("sum", "product", "quotient"), out, wants):
            ok &= report(f"{name} {label}, one rounding", got_narrow.cpu().float().numpy(),
                         want.to(dtype).float().numpy(), [xf.numpy(), yf.numpy()])
    print("device_check:", "every check passed" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
