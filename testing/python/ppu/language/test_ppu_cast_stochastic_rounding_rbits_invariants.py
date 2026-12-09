"""rbits lowering invariants that keep two reviewed failure paths unreachable.

Scenario 1 (vector-valued rbits reaching the conversion helpers): for every
rbits form expressible in the DSL -- inline constant, loop-invariant load,
rbits[i // 4], rbits[i // 2], per-element rbits[i] -- the vectorizer keeps the
cast annotation scalar (invariant loads are planned as broadcast loads and
floordiv(ramp) folds back to a scalar index), so codegen never receives a
vector rbits and never emits a make_uint2/make_uint4 helper argument. The
source tests pin the scalar emission and the planned lane count; the jit tests
compile the device code for real, which would fail loudly if a vector argument
ever reached the helper signature.

Scenario 2 (stateful rbits repeated per vector chunk): T.rng_rand() is a
side-effecting (kOpaque) call, so the planner clamps the vector width to 1.
The cast always dispatches to the x1 helper with one inline acrand per
element; a packed helper sharing one materialized stateful sample would be
wrong, and never happens.

Boundary: these tests cover DSL-expressible kernels. Hand-crafted TIR with a
vector-typed annotation is outside the DSL contract and remains an upstream
vectorizer/codegen concern.
"""

import pytest

import tilelang
import tilelang.ppu.language as T
import tilelang.testing
from tilelang.ppu.target import _detect_ppu_target
from tvm.target import Target

TARGET = _detect_ppu_target()
M, THREADS = 128, 32
RM, RTHREADS = 256, 128

TAGS = {
    "float16": "f16",
    "bfloat16": "bf16",
    "float8_e4m3fn": "e4m3",
    "float8_e5m2": "e5m2",
    "float4_e2m1fn": "e2m1",
}
DTYPES = list(TAGS)

# form -> (lanes per thread planned for the cast loop, scalar rbits argument
# expected in the emitted source; None = inline constant, no buffer load).
FORMS = {
    "const": (4, None),
    "invariant": (4, "rbits_buf[0]"),
    "idiv4": (4, "rbits_buf[0]"),
    "idiv2": (2, "rbits_buf[i]"),
    "per_element": (1, "rbits_buf[i]"),
}


def _make_rbits_kernel(dtype, form):
    @T.prim_func
    def main(A: T.Tensor((M,), "float32"), B: T.Tensor((M,), dtype)):
        with T.Kernel(1, threads=THREADS):
            A_local = T.alloc_fragment((M,), "float32")
            B_local = T.alloc_fragment((M,), dtype)
            T.copy(A, A_local)
            if form == "const":
                for i in T.Parallel(M):
                    B_local[i] = T.cast(A_local[i], dtype, round="rs", rbits=T.int32(0x12345678))
            else:
                rbits_buf = T.alloc_fragment((M,), "int32")
                for j in T.Parallel(M):
                    rbits_buf[j] = T.cast(0x11111111, "int32")
                if form == "invariant":
                    for i in T.Parallel(M):
                        B_local[i] = T.cast(A_local[i], dtype, round="rs", rbits=rbits_buf[0])
                elif form == "idiv4":
                    for i in T.Parallel(M):
                        B_local[i] = T.cast(A_local[i], dtype, round="rs", rbits=rbits_buf[i // 4])
                elif form == "idiv2":
                    for i in T.Parallel(M):
                        B_local[i] = T.cast(A_local[i], dtype, round="rs", rbits=rbits_buf[i // 2])
                else:  # per_element
                    for i in T.Parallel(M):
                        B_local[i] = T.cast(A_local[i], dtype, round="rs", rbits=rbits_buf[i])
            T.copy(B_local, B)

    return main


def _make_rng_kernel(dtype):
    # Verbatim structure of upstream _kernel_rbits_rng_rand: the side effect of
    # T.rng_rand() forces lanes=1 (upstream _RBITS_EXPECTED_LANES contract).
    @T.prim_func
    def main(A: T.Tensor((RM,), "float32"), B: T.Tensor((RM,), dtype)):
        with T.Kernel(1, threads=RTHREADS):
            A_local = T.alloc_fragment((RM,), "float32")
            B_local = T.alloc_fragment((RM,), dtype)
            T.copy(A, A_local)
            T.rng_init(42)
            for i in T.Parallel(RM):
                B_local[i] = T.cast(A_local[i], dtype, round="rs", rbits=T.rng_rand())
            T.copy(B_local, B)

    return main


def _helper(dtype, width):
    return f"__tl_cvt_f32x{width}_to_{TAGS[dtype]}x{width}_rs_sat"


def _expected_width(dtype, lanes):
    if lanes == 1:
        return 1
    if dtype in ("float16", "bfloat16"):
        return 2  # f16/bf16 packed cvt.rs is natively x2; wider vectors chunk
    return min(lanes, 4)


def _lower_source(main):
    with Target(TARGET):
        artifact = tilelang.lower(main, target=TARGET, enable_host_codegen=False, enable_device_compile=False)
    return artifact.kernel_source


def _assert_scalar_rbits(src, dtype, lanes, arg_pattern):
    # A vector rbits argument would be materialized as make_uint2/make_uint4.
    assert "make_uint2" not in src and "make_uint4" not in src
    width = _expected_width(dtype, lanes)
    assert _helper(dtype, width) in src
    for other in (1, 2, 4):
        if other != width:
            assert _helper(dtype, other) not in src
    if arg_pattern is not None:
        assert arg_pattern in src


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("form", list(FORMS))
def test_ppu_cast_rs_rbits_stays_scalar(form, dtype):
    lanes, arg = FORMS[form]
    src = _lower_source(_make_rbits_kernel(dtype, form))
    _assert_scalar_rbits(src, dtype, lanes, arg)


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float8_e4m3fn", "float4_e2m1fn"])
@pytest.mark.parametrize("form", list(FORMS))
def test_ppu_cast_rs_rbits_scalar_device_compiles(form, dtype):
    @tilelang.jit(target=TARGET)
    def kern():
        return _make_rbits_kernel(dtype, form)

    kernel = kern()
    lanes, arg = FORMS[form]
    _assert_scalar_rbits(kernel.get_kernel_source(), dtype, lanes, arg)


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("dtype", DTYPES)
def test_ppu_cast_rs_stateful_rbits_lanes1(dtype):
    src = _lower_source(_make_rng_kernel(dtype))
    assert _helper(dtype, 1) in src
    for other in (2, 4):
        assert _helper(dtype, other) not in src
    # One inline generator call per element, not a single shared sample.
    assert "acrand" in src
    assert "make_uint2" not in src and "make_uint4" not in src


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("dtype", DTYPES)
def test_ppu_cast_rs_stateful_rbits_device_compiles(dtype):
    @tilelang.jit(target=TARGET)
    def kern():
        return _make_rng_kernel(dtype)

    kernel = kern()
    src = kernel.get_kernel_source()
    assert _helper(dtype, 1) in src
    assert "acrand" in src


if __name__ == "__main__":
    tilelang.testing.main()
