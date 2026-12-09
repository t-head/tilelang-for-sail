"""Stochastic rounding (round='rs') float32 -> float16 / bfloat16 casts on the PPU backend.

Mirror of the `rs` f16/bf16 codegen cases in
testing/python/language/test_tilelang_cast_rounding.py (upstream #2735). The
upstream cases are gated on CUDA and lower for sm_100a. PPU has no cvt.rs
instruction, so the same kernels are lowered for the PPU target and the
generated source is checked against the software helpers
tl::__tl_cvt_f32x{1,2}_to_{f16,bf16}x{1,2}_rs_sat.

Payload v2 adds the remaining rs cases (fp8/fp4 codegen and lane selection,
rbits invariance, device-compile variants) as 24 board-arch parameterized
nodes: each board runs only its own detected PPU arch and the arch is part
of every new node id.  The 8 f16/bf16 nodes above keep their original ids and
resolve their target from the detected board arch as well.
"""

import pytest

import tilelang
import tilelang.ppu.language as T
import tilelang.testing
from tilelang import tvm
from tilelang.backend.target import determine_target
from tilelang.ppu.target import _detect_ppu_target as _PPU_TARGET
from tilelang.ppu.target import target_is_ppu

_PPU = _PPU_TARGET()
TARGET = tvm.target.Target(_PPU) if _PPU is not None else None


def _make_rs_prim_func(target_dtype: str, M: int = 128, threads: int = 128):

    @T.prim_func
    def main(
        A: T.Tensor[(M,), T.float32],
        B: T.Tensor[(M,), target_dtype],
    ):
        with T.Kernel(1, threads=threads):
            A_local = T.alloc_fragment((M,), "float32")
            B_local = T.alloc_fragment((M,), target_dtype)
            rbits = T.alloc_fragment((1,), "int32")
            T.copy(A, A_local)
            rbits[0] = T.int32(0x12345678)
            for i in T.Parallel(M):
                B_local[i] = T.cast(A_local[i], target_dtype, round="rs", rbits=rbits[0])
            T.copy(B_local, B)

    return main


@tilelang.testing.requires_ppu
@pytest.mark.parametrize(
    "target_dtype,expected",
    [
        ("float16", "__tl_cvt_f32x1_to_f16x1_rs_sat"),
        ("bfloat16", "__tl_cvt_f32x1_to_bf16x1_rs_sat"),
    ],
)
def test_ppu_cast_rs_fp16_bf16_codegen(target_dtype, expected):
    with TARGET:
        artifact = tilelang.lower(_make_rs_prim_func(target_dtype), target=TARGET)

    assert expected in artifact.kernel_source


@tilelang.testing.requires_ppu
@pytest.mark.parametrize(
    "target_dtype,expected",
    [
        ("float16", "__tl_cvt_f32x2_to_f16x2_rs_sat"),
        ("bfloat16", "__tl_cvt_f32x2_to_bf16x2_rs_sat"),
    ],
)
def test_ppu_cast_rs_fp16_bf16_packed_codegen(target_dtype, expected):
    with TARGET:
        artifact = tilelang.lower(_make_rs_prim_func(target_dtype, M=256), target=TARGET)

    assert expected in artifact.kernel_source


@tilelang.testing.requires_ppu
@pytest.mark.parametrize(
    "target_dtype,expected",
    [
        ("float16", "__tl_cvt_f32x1_to_f16x1_rs_sat"),
        ("bfloat16", "__tl_cvt_f32x1_to_bf16x1_rs_sat"),
    ],
)
def test_ppu_cast_rs_fp16_bf16_per_element_rbits_codegen(target_dtype, expected):
    M = 128

    @T.prim_func
    def main(
        A: T.Tensor[(M,), T.float32],
        B: T.Tensor[(M,), target_dtype],
    ):
        with T.Kernel(1, threads=128):
            A_local = T.alloc_fragment((M,), "float32")
            B_local = T.alloc_fragment((M,), target_dtype)
            rbits = T.alloc_fragment((M,), "uint32")
            T.copy(A, A_local)
            for i in T.Parallel(M):
                rbits[i] = T.uint32(0x12345678)
            for i in T.Parallel(M):
                B_local[i] = T.cast(A_local[i], target_dtype, round="rs", rbits=rbits[i])
            T.copy(B_local, B)

    with TARGET:
        artifact = tilelang.lower(main, target=TARGET)

    assert expected in artifact.kernel_source


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("target_dtype", ["float16", "bfloat16"])
def test_ppu_cast_rs_fp16_bf16_rejects_sat_false(target_dtype):
    M = 256

    @T.prim_func
    def main(
        A: T.Tensor[(M,), T.float32],
        B: T.Tensor[(M,), target_dtype],
    ):
        with T.Kernel(1, threads=128):
            A_local = T.alloc_fragment((M,), "float32")
            B_local = T.alloc_fragment((M,), target_dtype)
            T.copy(A, A_local)
            for i in T.Parallel(M):
                B_local[i] = T.cast(A_local[i], target_dtype, round="rs", sat=False, rbits=T.uint32(0x12345678))
            T.copy(B_local, B)

    with TARGET, pytest.raises(Exception, match="sat=false is not supported"):
        tilelang.lower(main, target=TARGET)


# ===========================================================================
# Board-arch parameterized coverage (24 nodes)
#
# Mirrors the remaining rs cases of
# testing/python/language/test_tilelang_cast_rounding.py that the f16/bf16
# section above does not cover: fp8/fp4 codegen and lane selection, rbits
# invariance, and the device-compile variants.  Only the dialect import, the
# target (this board's detected PPU arch, carried in every node id) and the
# CUDA gates differ from upstream; kernel bodies and assertions are verbatim.
# `enable_device_compile=True` is kept: dropping it would degrade these cases
# to text-only assertions.
# ===========================================================================


def _is_ppu_board() -> bool:
    try:
        return target_is_ppu(determine_target("auto", return_object=True))
    except (ValueError, RuntimeError, AttributeError):
        return False


def _resolve_board_arch() -> str:
    """Return this board's PPU arch.  Raises instead of falling back."""
    target = determine_target("auto", return_object=True)
    if not target_is_ppu(target):
        raise RuntimeError(f"expected a PPU target, got {target}")
    arch = target.attrs.get("arch", None)
    if arch is None or not str(arch):
        raise RuntimeError(f"PPU target carries no arch: {target}")
    return str(arch)


# On a non-PPU machine every case below is skipped by requires_ppu, so no arch
# is invented.  On a PPU board a target without an arch raises at import time
# (collection error) -- never a silent fallback to ppu_15.
BOARD_ARCH = _resolve_board_arch() if _is_ppu_board() else "ppu_unavailable"


def _ppu_target(arch: str):
    """Build the target for `arch`, refusing any mismatch with the board."""
    detected = _resolve_board_arch()
    if arch != detected:
        raise RuntimeError(f"arch param {arch!r} != detected board arch {detected!r}; refusing to run")
    return tvm.target.Target({"kind": "ppu", "arch": arch})


def _make_rs_kernel(M: int, num_threads: int, target_dtype: str):
    @T.prim_func
    def main(
        A: T.Tensor[(M,), "float32"],  # noqa: F821
        B: T.Tensor[(M,), target_dtype],  # noqa: F821
    ):
        with T.Kernel(1, threads=num_threads):
            A_local = T.alloc_fragment((M,), "float32")
            B_local = T.alloc_fragment((M,), target_dtype)
            rbits = T.alloc_fragment((1,), "int32")
            T.copy(A, A_local)
            rbits[0] = T.cast(T.int32(0x12345678), "int32")
            for i in T.Parallel(M):
                B_local[i] = T.cast(A_local[i], target_dtype, round="rs", rbits=rbits[0])
            T.copy(B_local, B)

    return main


def _lower_rs_prim_func(target_dtype: str, arch: str, *, enable_device_compile: bool = False):
    target = _ppu_target(arch)
    with target:
        return tilelang.lower(
            _make_rs_prim_func(target_dtype),
            target=target,
            enable_device_compile=enable_device_compile,
        )


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("arch", [BOARD_ARCH])
def test_ppu_cast_rs_codegen(arch):
    """Test that round='rs' with rbits emits __tl_cvt_f32x4_to_e4m3x4_rs_sat."""
    M = 256
    target = _ppu_target(arch)

    def cast_rs_kernel(M_val: int):
        @T.prim_func
        def main(
            A: T.Tensor[(M_val,), "float32"],  # noqa: F821
            B: T.Tensor[(M_val,), "float8_e4m3fn"],  # noqa: F821
        ):
            with T.Kernel(1, threads=128):
                A_local = T.alloc_fragment((M_val,), "float32")
                B_local = T.alloc_fragment((M_val,), "float8_e4m3fn")
                rbits = T.alloc_fragment((1,), "int32")
                T.copy(A, A_local)
                rbits[0] = T.cast(T.int32(0x12345678), "int32")
                for i in T.Parallel(M_val):
                    B_local[i] = T.cast(A_local[i], "float8_e4m3fn", round="rs", rbits=rbits[0])
                T.copy(B_local, B)

        return main

    kernel = tilelang.jit(target=target)(cast_rs_kernel)(M)
    code = kernel.get_kernel_source()
    # lanes=2 after vectorization -> uses x2 variant with zero-padding
    assert "__tl_cvt_f32x2_to_e4m3x2_rs_sat" in code or "__tl_cvt_f32x4_to_e4m3x4_rs_sat" in code, (
        f"Expected stochastic rounding helper in generated code.\nGenerated code:\n{code}"
    )


@tilelang.testing.requires_ppu
@pytest.mark.parametrize(
    "arch,M,threads,expected",
    [
        (BOARD_ARCH, 128, 128, "__tl_cvt_f32x1_to_e4m3x1_rs_sat"),
        (BOARD_ARCH, 256, 128, "__tl_cvt_f32x2_to_e4m3x2_rs_sat"),
        (BOARD_ARCH, 512, 128, "__tl_cvt_f32x4_to_e4m3x4_rs_sat"),
        (BOARD_ARCH, 1024, 128, "__tl_cvt_f32x4_to_e4m3x4_rs_sat"),
    ],
)
def test_ppu_cast_rs_fp8_lanes(arch, M, threads, expected):
    """Test FP8 rs codegen across lanes=1,2,4,8."""
    target = _ppu_target(arch)
    kernel = tilelang.jit(target=target)(_make_rs_kernel)(M, threads, "float8_e4m3fn")
    code = kernel.get_kernel_source()
    assert expected in code, f"Expected '{expected}' in generated code for M={M}, threads={threads}.\nGenerated code:\n{code}"


@tilelang.testing.requires_ppu
@pytest.mark.parametrize(
    "arch,M,threads,expected",
    [
        (BOARD_ARCH, 128, 128, "__tl_cvt_f32x1_to_e2m1x1_rs_sat"),
        (BOARD_ARCH, 256, 128, "__tl_cvt_f32x2_to_e2m1x2_rs_sat"),
        (BOARD_ARCH, 512, 128, "__tl_cvt_f32x4_to_e2m1x4_rs_sat"),
        (BOARD_ARCH, 1024, 128, "__tl_cvt_f32x4_to_e2m1x4_rs_sat"),
    ],
)
def test_ppu_cast_rs_fp4_lanes(arch, M, threads, expected):
    """Test FP4 rs codegen across lanes=1,2,4,8."""
    target = _ppu_target(arch)
    kernel = tilelang.jit(target=target)(_make_rs_kernel)(M, threads, "float4_e2m1fn")
    code = kernel.get_kernel_source()
    assert expected in code, f"Expected '{expected}' in generated code for M={M}, threads={threads}.\nGenerated code:\n{code}"


def _kernel_rbits_scalar(M: int, num_threads: int, target_dtype: str):
    """rbits = scalar fragment (loop-invariant) -> max lanes."""

    @T.prim_func
    def main(
        A: T.Tensor[(M,), "float32"],  # noqa: F821
        B: T.Tensor[(M,), target_dtype],  # noqa: F821
    ):
        with T.Kernel(1, threads=num_threads):
            A_local = T.alloc_fragment((M,), "float32")
            B_local = T.alloc_fragment((M,), target_dtype)
            rbits_scalar = T.alloc_fragment((1,), "int32")
            T.copy(A, A_local)
            rbits_scalar[0] = T.cast(T.int32(0x12345678), "int32")
            for i in T.Parallel(M):
                B_local[i] = T.cast(A_local[i], target_dtype, round="rs", rbits=rbits_scalar[0])
            T.copy(B_local, B)

    return main


def _kernel_rbits_idiv4(M: int, num_threads: int, target_dtype: str):
    """rbits = rbits_buf[i // 4] -> shared across 4 lanes, expect x4."""

    @T.prim_func
    def main(
        A: T.Tensor[(M,), "float32"],  # noqa: F821
        B: T.Tensor[(M,), target_dtype],  # noqa: F821
    ):
        with T.Kernel(1, threads=num_threads):
            A_local = T.alloc_fragment((M,), "float32")
            B_local = T.alloc_fragment((M,), target_dtype)
            rbits_buf = T.alloc_fragment((M,), "int32")
            T.copy(A, A_local)
            for j in T.Parallel(M):
                rbits_buf[j] = T.cast(0x11111111, "int32")
            for i in T.Parallel(M):
                B_local[i] = T.cast(A_local[i], target_dtype, round="rs", rbits=rbits_buf[i // 4])
            T.copy(B_local, B)

    return main


def _kernel_rbits_idiv2(M: int, num_threads: int, target_dtype: str):
    """rbits = rbits_buf[i // 2] -> shared across 2 lanes, expect x2."""

    @T.prim_func
    def main(
        A: T.Tensor[(M,), "float32"],  # noqa: F821
        B: T.Tensor[(M,), target_dtype],  # noqa: F821
    ):
        with T.Kernel(1, threads=num_threads):
            A_local = T.alloc_fragment((M,), "float32")
            B_local = T.alloc_fragment((M,), target_dtype)
            rbits_buf = T.alloc_fragment((M,), "int32")
            T.copy(A, A_local)
            for j in T.Parallel(M):
                rbits_buf[j] = T.cast(0x22222222, "int32")
            for i in T.Parallel(M):
                B_local[i] = T.cast(A_local[i], target_dtype, round="rs", rbits=rbits_buf[i // 2])
            T.copy(B_local, B)

    return main


def _kernel_rbits_per_element(M: int, num_threads: int, target_dtype: str):
    """rbits = rbits_buf[i] (per-element) -> no sharing, expect x1."""

    @T.prim_func
    def main(
        A: T.Tensor[(M,), "float32"],  # noqa: F821
        B: T.Tensor[(M,), target_dtype],  # noqa: F821
    ):
        with T.Kernel(1, threads=num_threads):
            A_local = T.alloc_fragment((M,), "float32")
            B_local = T.alloc_fragment((M,), target_dtype)
            rbits_buf = T.alloc_fragment((M,), "int32")
            T.copy(A, A_local)
            for j in T.Parallel(M):
                rbits_buf[j] = T.cast(0x33333333, "int32")
            for i in T.Parallel(M):
                B_local[i] = T.cast(A_local[i], target_dtype, round="rs", rbits=rbits_buf[i])
            T.copy(B_local, B)

    return main


def _kernel_rbits_rng_rand(M: int, num_threads: int, target_dtype: str):
    """rbits = T.rng_rand() -> curand call carries side effects, expect x1.

    Each lane needs its own random sample (PTX cvt.rs semantics shares one
    rbits across the chunk, which is the *opposite* of what callers want
    when they ask for fresh randomness per element). The vectorizer sees
    the side effect and falls back to lanes=1.
    """

    @T.prim_func
    def main(
        A: T.Tensor[(M,), "float32"],  # noqa: F821
        B: T.Tensor[(M,), target_dtype],  # noqa: F821
    ):
        with T.Kernel(1, threads=num_threads):
            A_local = T.alloc_fragment((M,), "float32")
            B_local = T.alloc_fragment((M,), target_dtype)
            T.copy(A, A_local)
            T.rng_init(42)
            for i in T.Parallel(M):
                B_local[i] = T.cast(A_local[i], target_dtype, round="rs", rbits=T.rng_rand())
            T.copy(B_local, B)

    return main


_RBITS_BUILDERS = {
    "scalar": _kernel_rbits_scalar,
    "idiv4": _kernel_rbits_idiv4,
    "idiv2": _kernel_rbits_idiv2,
    "per_element": _kernel_rbits_per_element,
    "rng_rand": _kernel_rbits_rng_rand,
}

# Lane count is determined by rbits invariance, not by dtype, so fp8 and
# fp4 share the same expected lane table.
_RBITS_EXPECTED_LANES = {
    "scalar": 4,
    "idiv4": 4,
    "idiv2": 2,
    "per_element": 1,
    "rng_rand": 1,
}

_DTYPE_HELPER_TAG = {
    "float8_e4m3fn": "e4m3",
    "float4_e2m1fn": "e2m1",
}


@tilelang.testing.requires_ppu
@pytest.mark.parametrize(
    "arch,rbits_mode,dtype",
    [(BOARD_ARCH, mode, dtype) for mode in _RBITS_BUILDERS for dtype in ("float8_e4m3fn", "float4_e2m1fn")],
)
def test_ppu_cast_rs_rbits_invariance(arch, rbits_mode, dtype):
    """rbits shape determines the chunk size of cvt.rs.x{N}."""
    M, threads = 128, 32
    target = _ppu_target(arch)
    builder = _RBITS_BUILDERS[rbits_mode]
    kernel = tilelang.jit(target=target)(builder)(M, threads, dtype)
    code = kernel.get_kernel_source()
    n = _RBITS_EXPECTED_LANES[rbits_mode]
    tag = _DTYPE_HELPER_TAG[dtype]
    expected = f"__tl_cvt_f32x{n}_to_{tag}x{n}_rs_sat"
    assert expected in code, f"Expected '{expected}' for rbits_mode={rbits_mode}, dtype={dtype}.\nGenerated code:\n{code}"


@tilelang.testing.requires_ppu
@pytest.mark.parametrize(
    "arch,target_dtype,expected",
    [
        (BOARD_ARCH, "float8_e4m3fn", "__tl_cvt_f32x1_to_e4m3x1_rs_sat"),
        (BOARD_ARCH, "float8_e5m2", "__tl_cvt_f32x1_to_e5m2x1_rs_sat"),
        (BOARD_ARCH, "float4_e2m1fn", "__tl_cvt_f32x1_to_e2m1x1_rs_sat"),
    ],
)
def test_ppu_cast_rs_compiles_for_sm100a(arch, target_dtype, expected):
    artifact = _lower_rs_prim_func(target_dtype, arch, enable_device_compile=True)

    assert expected in artifact.kernel_source


@tilelang.testing.requires_ppu
@pytest.mark.parametrize(
    "arch,target_dtype,expected",
    [
        (BOARD_ARCH, "float16", "__tl_cvt_f32x1_to_f16x1_rs_sat"),
        (BOARD_ARCH, "bfloat16", "__tl_cvt_f32x1_to_bf16x1_rs_sat"),
    ],
)
def test_ppu_cast_rs_fp16_bf16_compiles_for_sm100a(arch, target_dtype, expected):
    artifact = _lower_rs_prim_func(target_dtype, arch, enable_device_compile=True)

    assert expected in artifact.kernel_source


if __name__ == "__main__":
    tilelang.testing.main()
