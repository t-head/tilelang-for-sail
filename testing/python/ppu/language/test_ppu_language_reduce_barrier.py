"""PPU NamedBarrier AllReduce codegen and runtime regression tests.

Verifies that PPU AllReduce lowering emits `tl::NamedBarrier<all_threads>`
(backed by `ppu.bar.sync`) instead of `tl::SyncThreadsBarrier` across both
scalar and batched `T.reduce_*` / `T.finalize_reducer` paths, matching CUDA
NamedBarrier emission on v0.1.12.
"""

import pytest
import torch

import tilelang
import tilelang as tl
import tilelang.language as T
import tilelang.testing
from tilelang import tvm

_COMPILE_FLAGS = {
    tl.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
}


def _make_reduce_kernel(block_M, block_N, dtype, op, batch, threads=256):
    @T.prim_func
    def kernel(A: T.Tensor((block_M, block_N), dtype), B: T.Tensor((block_M,), dtype)):
        with T.Kernel(1, threads=threads):
            src = T.alloc_shared((block_M, block_N), dtype)
            dst = T.alloc_fragment((block_M,), dtype)
            T.copy(A, src, disable_tma=True)
            if op == "sum":
                T.reduce_sum(src, dst, dim=1, batch=batch)
            elif op == "max":
                T.reduce_max(src, dst, dim=1, batch=batch)
            else:
                T.reduce_min(src, dst, dim=1, batch=batch)
            T.copy(dst, B)

    return kernel


def _make_finalize_reducer_kernel(block_M, block_N, dtype, op, batch, threads=256):
    @T.prim_func
    def kernel(A: T.Tensor((block_M, block_N), dtype), B: T.Tensor((block_M,), dtype)):
        with T.Kernel(1, threads=threads):
            o_reducer = T.alloc_reducer(block_M, dtype, op=op, replication="all")
            T.clear(o_reducer)
            A_smem = T.alloc_shared((block_M, block_N), dtype)
            T.copy(A, A_smem, disable_tma=True)
            A_frag = T.alloc_fragment((block_M, block_N), dtype)
            T.copy(A_smem, A_frag)
            for i, j in T.Parallel(block_M, block_N):
                if op == "sum":
                    o_reducer[i] += A_frag[i, j]
                elif op == "max":
                    o_reducer[i] = T.max(o_reducer[i], A_frag[i, j])
                else:
                    o_reducer[i] = T.min(o_reducer[i], A_frag[i, j])
            T.finalize_reducer(o_reducer, batch=batch)
            T.copy(o_reducer, B)

    return kernel


def _reference_reduce(x: torch.Tensor, op: str) -> torch.Tensor:
    if op == "sum":
        return x.sum(dim=1)
    if op == "max":
        return x.amax(dim=1)
    return x.amin(dim=1)


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("batch", [1, 4])
def test_reduce_uses_named_barrier_codegen(batch):
    target = {"kind": "ppu", "arch": "ppu_10"}
    with tvm.transform.PassContext(config=_COMPILE_FLAGS), tvm.target.Target(target):
        artifact = tilelang.lower(
            _make_reduce_kernel(128, 64, T.float32, "sum", batch, threads=256),
            target=target,
        )
    assert "tl::NamedBarrier<256>" in artifact.kernel_source
    assert "tl::SyncThreadsBarrier" not in artifact.kernel_source


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("batch", [1, 4])
def test_finalize_reducer_uses_named_barrier_codegen(batch):
    target = {"kind": "ppu", "arch": "ppu_10"}
    with tvm.transform.PassContext(config=_COMPILE_FLAGS), tvm.target.Target(target):
        artifact = tilelang.lower(
            _make_finalize_reducer_kernel(128, 64, T.float32, "sum", batch, threads=256),
            target=target,
        )
    assert "tl::NamedBarrier<256>" in artifact.kernel_source
    assert "tl::SyncThreadsBarrier" not in artifact.kernel_source


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("op", ["sum", "max"])
@pytest.mark.parametrize("batch", [1, 4])
def test_reduce_named_barrier_runtime(op, batch):
    torch.manual_seed(0)
    a = torch.randn((4, 1024), dtype=torch.float32, device="cuda")
    kernel = tilelang.compile(
        _make_reduce_kernel(4, 1024, T.float32, op, batch, threads=256),
        out_idx=-1,
        target="ppu",
        pass_configs=_COMPILE_FLAGS,
    )
    src = kernel.get_kernel_source()
    assert "tl::NamedBarrier<256>" in src, src
    assert "tl::SyncThreadsBarrier" not in src, src
    out = kernel(a)
    torch.cuda.synchronize()
    torch.testing.assert_close(out, _reference_reduce(a, op), rtol=1e-4, atol=1e-4)


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("op", ["sum", "max"])
@pytest.mark.parametrize("batch", [1, 4])
def test_finalize_reducer_named_barrier_runtime(op, batch):
    torch.manual_seed(1)
    a = torch.randn((4, 1024), dtype=torch.float32, device="cuda")
    kernel = tilelang.compile(
        _make_finalize_reducer_kernel(4, 1024, T.float32, op, batch, threads=256),
        out_idx=-1,
        target="ppu",
        pass_configs=_COMPILE_FLAGS,
    )
    src = kernel.get_kernel_source()
    assert "tl::NamedBarrier<256>" in src, src
    assert "tl::SyncThreadsBarrier" not in src, src
    out = kernel(a)
    torch.cuda.synchronize()
    torch.testing.assert_close(out, _reference_reduce(a, op), rtol=1e-4, atol=1e-4)


if __name__ == "__main__":
    tilelang.testing.main()
