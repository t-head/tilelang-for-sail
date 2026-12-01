"""Math intrinsics added by upstream #3172 on the PPU backend.

The eleven ops lower through the PPU math dispatch to tl_templates/ppu/common.h:
float32 calls the `*f(` libm names, 16-bit types evaluate in float32 through the
`h*(` helpers. References are computed in double precision from the values
actually fed to the kernel.
"""

import numpy as np
import pytest
import torch

import tilelang
import tilelang.ppu.language as T
import tilelang.testing

N = 64
UNARY_F32 = ["asin", "acos", "asinh", "acosh", "atanh", "log1p"]
UNARY_F16 = ["asin", "acos", "asinh", "atanh", "log1p"]
BINARY_F16 = ["atan2", "hypot", "copysign"]


def _unary_kernel(op, dtype):
    @T.prim_func
    def main(A: T.Tensor((N,), dtype), B: T.Tensor((N,), dtype)):
        with T.Kernel(1, threads=32):
            for i in T.Parallel(N):
                B[i] = op(A[i])

    return main


def _binary_kernel(op, x_dtype, y_dtype, out_dtype, n=N):
    @T.prim_func
    def main(A: T.Tensor((n,), x_dtype), C: T.Tensor((n,), y_dtype), B: T.Tensor((n,), out_dtype)):
        with T.Kernel(1, threads=32):
            for i in T.Parallel(n):
                B[i] = op(A[i], C[i])

    return main


def _inputs():
    idx = torch.arange(N, dtype=torch.float32)
    a = (idx - 31.5) * 0.03125  # inside (-1, 1)
    c = idx * 0.0625 + 1.0  # [1, 5], valid for acosh
    return a, c


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("name", UNARY_F32)
def test_unary_float32(name):
    a, c = _inputs()
    x = c if name == "acosh" else a
    kernel = tilelang.compile(_unary_kernel(getattr(T, name), "float32"), out_idx=[1], target="ppu")
    got = kernel(x.cuda().contiguous()).cpu()
    torch.testing.assert_close(got, getattr(torch, name)(x.double()).float(), atol=1e-5, rtol=1e-5)
    assert f"{name}f(" in kernel.get_kernel_source()


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("name", UNARY_F16)
def test_unary_float16(name):
    a, _ = _inputs()
    a16 = a.to(torch.float16)
    kernel = tilelang.compile(_unary_kernel(getattr(T, name), "float16"), out_idx=[1], target="ppu")
    got = kernel(a16.cuda().contiguous()).cpu().float()
    torch.testing.assert_close(got, getattr(torch, name)(a16.float()).to(torch.float16).float(), atol=2e-2, rtol=2e-2)
    assert f"h{name}(" in kernel.get_kernel_source()


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("name", BINARY_F16)
def test_binary_float16(name):
    idx = torch.arange(N, dtype=torch.float32)
    a16 = ((idx - 31.5) * 0.03125).to(torch.float16)
    c16 = (idx * 0.0625 - 1.0).to(torch.float16)  # crosses zero: all quadrants / sign flips
    kernel = tilelang.compile(_binary_kernel(getattr(T, name), "float16", "float16", "float16"), out_idx=[2], target="ppu")
    got = kernel(a16.cuda().contiguous(), c16.cuda().contiguous()).cpu().float()
    torch.testing.assert_close(got, getattr(torch, name)(a16.float(), c16.float()).to(torch.float16).float(), atol=2e-2, rtol=2e-2)
    assert f"h{name}(" in kernel.get_kernel_source()


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("dtype", ["float32", "float16"])
def test_ldexp(dtype):
    torch.manual_seed(0)  # unseeded randn hit a reference-side double-rounding case
    a = torch.randn(N, dtype=torch.float32)
    n = torch.arange(N, dtype=torch.int32) - 32
    kernel = tilelang.compile(_binary_kernel(T.ldexp, dtype, "int32", dtype), out_idx=[2], target="ppu")
    a_dev = a.to("cuda").to(getattr(torch, dtype)).contiguous()
    got = kernel(a_dev, n.cuda().contiguous()).cpu()
    if dtype == "float32":
        torch.testing.assert_close(got, torch.ldexp(a, n), atol=1e-6, rtol=1e-6)
        assert "ldexpf(" in kernel.get_kernel_source()
    else:
        # torch.ldexp(float16) itself deviates from the exact value in 4 of
        # these 64 places, while the device matches it bit-exactly. The reference
        # must start from the float16 input actually fed to the kernel: starting
        # from the float32 value double-rounds in the float16 subnormal range.
        a16 = a.to(torch.float16)
        with np.errstate(over="ignore"):  # the exact value overflows float16 in places
            ref = (a16.double().numpy() * np.exp2(n.double().numpy())).astype(np.float16)
        np.testing.assert_array_equal(got.numpy().view(np.uint16), ref.view(np.uint16))
        assert "hldexp(" in kernel.get_kernel_source()


def _norm_zero_bits(bits, width):
    # C99 nextafter(x, y) with x == y returns y, numpy returns +0: only the
    # sign of a zero result may differ, so compare with zeros normalized.
    neg_zero = np.array(1 << (width - 1), dtype=bits.dtype)
    return np.where(bits == neg_zero, bits.dtype.type(0), bits)


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("dtype, width", [("float32", 32), ("float16", 16)])
def test_nextafter(dtype, width):
    torch_dtype = getattr(torch, dtype)
    # Zero, subnormal and overflow crossings, plus a random tail.
    a = torch.tensor([0.0, 1.0, -1.0, 0.5, -0.0, 6e-08, 65504.0, -65504.0, 0.1, -0.1, 2.0, -2.0, 1.5, -1.5, 0.0, 0.0], dtype=torch_dtype)
    c = torch.tensor([1.0, 2.0, -2.0, 0.0, 1.0, -1.0, 1e9, -1e9, 0.05, -0.05, 1.9, -2.1, 1.0, -1.0, -0.0, 1.0], dtype=torch_dtype)
    torch.manual_seed(0)
    r = torch.randn(16).to(torch_dtype)
    a = torch.cat([a, r])
    c = torch.cat([c, (r.float() + 0.5).to(torch_dtype)])

    kernel = tilelang.compile(_binary_kernel(T.nextafter, dtype, dtype, dtype, a.numel()), out_idx=[2], target="ppu")
    got = kernel(a.cuda().contiguous(), c.cuda().contiguous()).cpu().numpy()
    with np.errstate(over="ignore"):  # max float16 steps toward Inf
        ref = np.nextafter(a.numpy(), c.numpy())
    uint = np.uint32 if width == 32 else np.uint16
    np.testing.assert_array_equal(_norm_zero_bits(got.view(uint), width), _norm_zero_bits(ref.view(uint), width))
    assert ("nextafterf(" if width == 32 else "hnextafter(") in kernel.get_kernel_source()


if __name__ == "__main__":
    tilelang.testing.main()
