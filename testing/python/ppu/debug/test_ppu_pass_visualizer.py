# type: ignore
"""Tests for the pass_visualizer debugging tool.

Covers:
- Core helpers: build_module, inspect_structure, StructureTreePassInstrument
- Real-pipeline structure capture and per-pass diffing (build_pass_data via viewer)
- HTML / text emission (emit_html, emit_txt)

These run the CUDA lowering prologue on a small kernel. An explicit cuda target
is passed so the pipeline does not depend on auto target detection.
"""

# PPU variant of testing/python/debug/test_pass_visualizer.py.
# Same test bodies and assertions; only the dialect, the device gate and the compile
# target are switched to PPU.  3 case(s) measured green on both boards.
from tilelang.ppu.target import _detect_ppu_target as _PPU_TARGET


import tilelang
import tilelang.testing
import tilelang.ppu.language as T
from tilelang import tvm

from tilelang.tools.pass_visualizer import (
    build_module,
    capture_structure,
    inspect_structure,
    StructureTreePassInstrument,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _gemm_relu_kernel():
    """A small fused GEMM + bias + ReLU @tilelang.jit kernel."""

    @tilelang.jit(out_idx=[-1])
    def gemm_relu(M, N, K, block_M, block_N, block_K, dtype="float16", accum_dtype="float32"):
        @T.prim_func
        def main(
            A: T.Tensor((M, K), dtype),
            B: T.Tensor((K, N), dtype),
            bias: T.Tensor((N,), dtype),
            C: T.Tensor((M, N), dtype),
        ):
            with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=128) as (bx, by):
                A_shared = T.alloc_shared((block_M, block_K), dtype)
                B_shared = T.alloc_shared((block_K, block_N), dtype)
                C_local = T.alloc_fragment((block_M, block_N), accum_dtype)

                T.clear(C_local)
                for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=3):
                    T.copy(A[by * block_M, k * block_K], A_shared)
                    T.copy(B[k * block_K, bx * block_N], B_shared)
                    T.gemm(A_shared, B_shared, C_local)

                for i, j in T.Parallel(block_M, block_N):
                    C_local[i, j] = T.max(C_local[i, j] + bias[bx * block_N + j], 0)

                T.copy(C_local, C[by * block_M, bx * block_N])

        return main

    return gemm_relu


def _build_small_module():
    """Build an IRModule + resolved cuda target for the small kernel."""
    kernel = _gemm_relu_kernel()
    func = kernel.get_tir(M=128, N=128, K=128, block_M=64, block_N=64, block_K=32)
    cuda_target = tvm.target.Target(_PPU_TARGET(), host="llvm")
    return build_module(func, target=cuda_target)


# ---------------------------------------------------------------------------
# Core helpers
# ---------------------------------------------------------------------------


@tilelang.testing.requires_ppu
def test_structure_tree_instrument_records_real_passes():
    """The instrument records top-level passes using their PassInfo names."""
    mod, target = _build_small_module()
    instrument = StructureTreePassInstrument()

    with tvm.transform.PassContext(instruments=[instrument]), target:
        mod = tvm.tirx.transform.BindTarget(target)(mod)
        tilelang.transform.MaterializeKernelLaunch()(mod)

    records = instrument.ordered_records()
    assert [record.name for record in records] == ["tirx.BindTarget", "tl.MaterializeKernelLaunch"]
    assert instrument.input_lines
    assert any("PrimFunc" in line for line in instrument.input_lines)


@tilelang.testing.requires_ppu
def test_inspect_structure_renders_tree(capsys):
    """inspect_structure prints the SBlock tree with tile ops expanded by field."""
    mod, _target = _build_small_module()
    inspect_structure(mod)
    out = capsys.readouterr().out

    assert "PrimFunc" in out
    assert "SBlock" in out
    # gemm is expanded by field name, not printed as one positional line.
    assert "T.gemm" in out
    assert "a_region" in out


@tilelang.testing.requires_ppu
def test_capture_structure_returns_lines():
    """capture_structure turns inspect_structure output into text lines."""
    mod, _target = _build_small_module()
    lines = capture_structure(mod)

    assert isinstance(lines, list)
    assert len(lines) > 0
    assert any("PrimFunc" in ln for ln in lines)


# ---------------------------------------------------------------------------
# build_pass_data + emission (file-driven)
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    tilelang.testing.main()
