"""Tests for T.fma and T.fmul intrinsics on the PPU backend.

PPU mirror of testing/python/cuda/test_cuda_fma_fmul.py (Aone #90008033):
tl.fma/tl.fmul must lower to the IEEE rn intrinsics instead of raising
"Unresolved call" in CodeGenC. Vector forms expand lane-by-lane.
"""

import pytest
import torch

import tilelang
import tilelang.ppu.language as T
import tilelang.testing
from tilelang import tvm
from tilelang.engine.lower import lower


ROWS = 32
WIDTH = 4

TARGET = tvm.target.Target({"kind": "ppu", "arch": "ppu_15"})


def _make_scalar_program(dtype=T.float32):
    @T.prim_func
    def main(
        A: T.Tensor((ROWS,), dtype),
        B: T.Tensor((ROWS,), dtype),
        C: T.Tensor((ROWS,), dtype),
        D: T.Tensor((ROWS,), dtype),
    ):
        with T.Kernel(1, threads=ROWS):
            i = T.get_thread_binding()
            D[i] = T.fma(A[i], B[i], T.fmul(C[i], B[i]))

    return main


def _make_vectorized_program(dtype=T.float32):
    @T.prim_func
    def main(
        A: T.Tensor((ROWS, WIDTH), dtype),
        B: T.Tensor((ROWS, WIDTH), dtype),
        C: T.Tensor((ROWS, WIDTH), dtype),
        D: T.Tensor((ROWS, WIDTH), dtype),
    ):
        with T.Kernel(1, threads=ROWS):
            for i, j in T.Parallel(ROWS, WIDTH):
                D[i, j] = T.fma(A[i, j], B[i, j], T.fmul(C[i, j], B[i, j]))

    return main


def _lower_ppu_source(program) -> str:
    with tvm.transform.PassContext(), TARGET:
        artifact = lower(program, target=TARGET)
    assert artifact.kernel_source is not None
    return artifact.kernel_source


@tilelang.testing.requires_ppu
def test_ppu_fma_fmul_build_registered_intrinsics():
    x = tvm.tirx.Var("x", "float32")
    y = tvm.tirx.Var("y", "float32")
    z = tvm.tirx.Var("z", "float32")

    assert T.fmul(x, y).op.name == "tl.fmul"
    assert T.fma(x, y, z).op.name == "tl.fma"


@pytest.mark.parametrize("intrinsic", [T.fma, T.fmul])
def test_ppu_fma_fmul_reject_integer_inputs(intrinsic):
    x = tvm.tirx.Var("x", "int32")
    args = (x, x, x) if intrinsic is T.fma else (x, x)
    with pytest.raises(TypeError, match="only supports floating-point inputs"):
        intrinsic(*args)


def test_ppu_fma_fmul_reject_mixed_dtypes():
    x = tvm.tirx.Var("x", "float32")
    y = tvm.tirx.Var("y", "float16")
    with pytest.raises(ValueError, match="same dtype"):
        T.fmul(x, y)
    with pytest.raises(ValueError, match="same dtype"):
        T.fma(x, x, y)


@tilelang.testing.requires_ppu
@pytest.mark.parametrize(
    ("dtype", "expected_mul", "expected_fma"),
    [
        (T.float32, "__fmul_rn", "__fmaf_rn"),
        (T.float64, "__dmul_rn", "__fma_rn"),
        (T.float16, "__hmul_rn", "__hfma"),
        (T.bfloat16, "__hmul_rn", "__hfma"),
    ],
)
def test_ppu_fma_fmul_scalar_codegen(dtype, expected_mul, expected_fma):
    source = _lower_ppu_source(_make_scalar_program(dtype))
    assert expected_mul in source
    assert expected_fma in source


@tilelang.testing.requires_ppu
def test_ppu_fma_fmul_vectorized_codegen():
    source = _lower_ppu_source(_make_vectorized_program())

    # PPU lowers vector fma/fmul lane-by-lane to the scalar rn intrinsics.
    assert source.count("__fmul_rn(") >= WIDTH
    assert source.count("__fmaf_rn(") >= WIDTH
    assert "tl::mul2" not in source
    assert "tl::fma2" not in source


@tilelang.testing.requires_ppu
def test_ppu_fma_fmul_vectorized_result():
    kernel = tilelang.compile(_make_vectorized_program(), out_idx=[3], target="ppu")
    torch.manual_seed(0)
    a = torch.randn((ROWS, WIDTH), device="cuda", dtype=torch.float32)
    b = torch.randn((ROWS, WIDTH), device="cuda", dtype=torch.float32)
    c = torch.randn((ROWS, WIDTH), device="cuda", dtype=torch.float32)

    # Single-rounding FMA semantics: compare against a float64 reference.
    # The residual must stay within fp32 1-ulp scale (a plain mul+add
    # contraction would drift further on adversarial inputs).
    expected = (a.double() * b.double() + c.double() * b.double()).float()
    actual = kernel(a, b, c)
    torch.testing.assert_close(actual, expected, rtol=0, atol=5e-7)


if __name__ == "__main__":
    tilelang.testing.main()
