"""Regression tests for PPU SDK header and builtin compatibility."""

import importlib
import os
import subprocess

import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing
from tilelang import tvm
from tilelang.contrib import hgcc
from tilelang.jit.adapter import libgen as libgen_mod

PPU_TARGET = "ppu"

_requires_ppu_codegen = pytest.mark.skipif(
    tvm.get_global_func("target.build.tilelang_ppu_without_compile", allow_missing=True) is None,
    reason="Requires a build with PPU codegen",
)


@tilelang.testing.requires_ppu
@pytest.mark.parametrize(
    ("src_dtype", "dst_dtype", "expected_macro", "forbidden_legacy", "lanes"),
    [
        (T.float32, T.bfloat16, "TL_PPU_FLOAT22BF162_RN", "__float22bfloat162_rn", 2),
        (T.float32, T.bfloat16, "TL_PPU_FLOAT22BF162_RN", "__float22bfloat162_rn", 4),
        (T.bfloat16, T.float32, "TL_PPU_BF1622FLOAT2", "__bfloat1622float2", 2),
        (T.bfloat16, T.float32, "TL_PPU_BF1622FLOAT2", "__bfloat1622float2", 4),
    ],
)
def test_ppu_vectorized_bf16_cast_codegen_and_runtime(src_dtype, dst_dtype, expected_macro, forbidden_legacy, lanes):
    m = 128 * lanes

    @T.prim_func
    def copy_cast(A: T.Tensor((m,), src_dtype), B: T.Tensor((m,), dst_dtype)):
        with T.Kernel(1, threads=128):
            T.copy(A, B)

    @T.prim_func
    def parallel_cast(A: T.Tensor((m,), src_dtype), B: T.Tensor((m,), dst_dtype)):
        with T.Kernel(1, threads=128):
            a_local = T.alloc_fragment((m,), src_dtype)
            b_local = T.alloc_fragment((m,), dst_dtype)
            T.copy(A, a_local)
            for i in T.Parallel(m):
                b_local[i] = a_local[i]
            T.copy(b_local, B)

    compiled_copy = tilelang.compile(copy_cast, target=PPU_TARGET, execution_backend="tvm_ffi")
    compiled_parallel = tilelang.compile(parallel_cast, target=PPU_TARGET, execution_backend="tvm_ffi")

    for compiled in (compiled_copy, compiled_parallel):
        src = compiled.get_kernel_source()
        assert "#include <tl_templates/ppu/api_builtin.h>" in src
        assert expected_macro in src
        assert forbidden_legacy not in src

    a_float = torch.randn(m, dtype=torch.float32, device="cuda")
    a = a_float.to(src_dtype.as_torch())
    out_copy = torch.zeros(m, dtype=dst_dtype.as_torch(), device="cuda")
    out_parallel = torch.zeros(m, dtype=dst_dtype.as_torch(), device="cuda")

    compiled_copy(a, out_copy)
    compiled_parallel(a, out_parallel)
    torch.cuda.synchronize()

    expected = a.to(dst_dtype.as_torch())
    torch.testing.assert_close(out_copy, expected)
    torch.testing.assert_close(out_parallel, expected)


@tilelang.testing.requires_ppu
def test_ppu_sync_grid_codegen_and_runtime():
    n = 512
    block = 128

    @T.prim_func
    def grid_sync_kernel(A: T.Tensor((n,), T.float32)):
        with T.Kernel(T.ceildiv(n, block), threads=block) as bx:
            a_local = T.alloc_fragment((block,), dtype=T.float32)
            n_idx = bx * block
            for i in T.Parallel(block):
                A[n_idx + i] = T.cast(n_idx + i, T.float32)
            T.sync_grid()
            for i in T.Parallel(block):
                a_local[i] = A[n - n_idx - i - 1]
            T.sync_grid()
            for i in T.Parallel(block):
                A[n_idx + i] = A[n_idx + i] + a_local[i]

    compiled = tilelang.compile(grid_sync_kernel, target=PPU_TARGET, execution_backend="tvm_ffi")
    src = compiled.get_kernel_source()
    assert "#include <tl_templates/ppu/api_builtin.h>" in src
    assert "#include <tl_templates/ppu/cooperative_groups_compat.h>" in src
    assert "sail::cooperative_groups::this_grid().sync();" in src
    assert "#include <cooperative_groups.h>" not in src

    tensor = torch.zeros((n,), dtype=torch.float32, device="cuda")
    compiled(tensor)
    torch.cuda.synchronize()

    expected = torch.full((n,), float(n - 1), dtype=torch.float32, device="cuda")
    torch.testing.assert_close(tensor, expected)


@_requires_ppu_codegen
def test_ppu_compile_commands_exclude_sail_include_dir(monkeypatch, tmp_path):
    fake_sdk = tmp_path / "ppu_sdk"
    inc_dir = fake_sdk / "targets" / "x86_64-linux" / "include"
    sail_dir = inc_dir / "sail"
    sail_dir.mkdir(parents=True)
    actlize_dir = tmp_path / "actlize"
    actlize_dir.mkdir()

    monkeypatch.setenv("PPU_SDK", str(fake_sdk))
    monkeypatch.setattr(hgcc, "get_target_compute_version", lambda target=None: "1.0")
    monkeypatch.setattr(libgen_mod, "get_target_compute_version", lambda target=None: "1.0")
    monkeypatch.setattr(hgcc, "ACTLIZE_INCLUDE_DIR", str(actlize_dir))
    env_mod = importlib.import_module("tilelang.env")
    monkeypatch.setattr(env_mod, "ACTLIZE_INCLUDE_DIR", str(actlize_dir))

    ppu_target = tvm.target.Target(PPU_TARGET)

    hgcc_cmds = []

    def fake_hgcc_run(cmd, **kwargs):
        hgcc_cmds.append(list(cmd))
        out_path = cmd[cmd.index("-o") + 1]
        with open(out_path, "wb") as fp:
            fp.write(b"hgbin")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(hgcc.subprocess, "run", fake_hgcc_run)
    binary = hgcc.compile_ppu('extern "C" __global__ void dummy() {}', target=ppu_target)
    assert binary == b"hgbin"
    assert len(hgcc_cmds) == 1
    assert f"-I{inc_dir}" in hgcc_cmds[0]
    assert f"-I{sail_dir}" not in hgcc_cmds[0]

    libgen_cmds = []

    def fake_libgen_run(cmd, **kwargs):
        libgen_cmds.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, b"", b"")

    monkeypatch.setattr(libgen_mod.subprocess, "run", fake_libgen_run)

    generator = libgen_mod.LibraryGenerator(target=ppu_target)
    generator.update_lib_code('extern "C" void dummy() {}')
    try:
        generator.compile_lib()
    finally:
        if generator.srcpath and os.path.exists(generator.srcpath):
            os.unlink(generator.srcpath)

    assert len(libgen_cmds) == 1
    assert f"-I{inc_dir}" in libgen_cmds[0]
    assert f"-I{sail_dir}" not in libgen_cmds[0]


@tilelang.testing.requires_ppu
def test_ppu_bf16_atomic_add_runtime():
    num_blocks = 4
    n = 64

    @T.prim_func
    def scalar_bf16_atomic_add(Src: T.Tensor((n,), T.float32), Out: T.Tensor((n,), T.bfloat16)):
        with T.Kernel(num_blocks, threads=n):
            tx = T.get_thread_binding()
            T.atomic_add(Out[tx], Src[tx])

    @T.prim_func
    def vec2_bf16_atomic_add(Src: T.Tensor((n,), T.float32), Out: T.Tensor((n,), T.bfloat16)):
        with T.Kernel(num_blocks, threads=n // 2):
            for i in T.Parallel(n // 2):
                T.atomic_addx2(Out[i * 2], Src[i * 2])

    compiled_scalar = tilelang.compile(scalar_bf16_atomic_add, target=PPU_TARGET, execution_backend="tvm_ffi")
    compiled_vec2 = tilelang.compile(vec2_bf16_atomic_add, target=PPU_TARGET, execution_backend="tvm_ffi")

    assert "AtomicAdd(" in compiled_scalar.get_kernel_source()
    assert "AtomicAddx2(" in compiled_vec2.get_kernel_source()

    src = torch.arange(1, n + 1, dtype=torch.float32, device="cuda")
    out_scalar = torch.zeros(n, dtype=torch.bfloat16, device="cuda")
    out_vec2 = torch.zeros(n, dtype=torch.bfloat16, device="cuda")

    compiled_scalar(src, out_scalar)
    compiled_vec2(src, out_vec2)
    torch.cuda.synchronize()

    expected = (src * num_blocks).to(torch.bfloat16)
    torch.testing.assert_close(out_scalar, expected, atol=0, rtol=0)
    torch.testing.assert_close(out_vec2, expected, atol=0, rtol=0)


if __name__ == "__main__":
    tilelang.testing.main()
