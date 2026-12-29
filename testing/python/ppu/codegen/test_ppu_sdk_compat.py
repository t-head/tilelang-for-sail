"""Regression tests for PPU SDK 2.2/2.3 header and builtin compatibility."""

import importlib
from pathlib import Path
import re
import subprocess
from types import SimpleNamespace

import pytest
import torch

import tilelang
import tilelang.contrib.hgcc as hgcc
import tilelang.ppu.language as T
import tilelang.testing
from tilelang.jit.adapter.libgen import LibraryGenerator
from tvm.target import Target


@tilelang.testing.requires_ppu
@pytest.mark.parametrize(
    "src_dtype, dst_dtype, expected_macro, forbidden_legacy, lanes",
    [
        ("float32", "bfloat16", "TL_PPU_FLOAT22BF162_RN", "__float22bfloat162_rn", 2),
        ("float32", "bfloat16", "TL_PPU_FLOAT22BF162_RN", "__float22bfloat162_rn", 4),
        ("bfloat16", "float32", "TL_PPU_BF1622FLOAT2", "__bfloat1622float2", 2),
        ("bfloat16", "float32", "TL_PPU_BF1622FLOAT2", "__bfloat1622float2", 4),
    ],
)
def test_ppu_vectorized_bf16_cast_sdk_compat(src_dtype, dst_dtype, expected_macro, forbidden_legacy, lanes):
    """Vectorized bf16 <-> f32 casts emit TL_PPU_* compat macros and match PyTorch."""
    num_elems = 128 * lanes

    @T.prim_func
    def copy_cast_kernel(
        src: T.Tensor((num_elems,), src_dtype),
        dst: T.Tensor((num_elems,), dst_dtype),
    ):
        with T.Kernel(1, threads=128):
            T.copy(src, dst)

    @T.prim_func
    def parallel_cast_kernel(
        src: T.Tensor((num_elems,), src_dtype),
        dst: T.Tensor((num_elems,), dst_dtype),
    ):
        with T.Kernel(1, threads=128):
            src_local = T.alloc_fragment((num_elems,), src_dtype)
            dst_local = T.alloc_fragment((num_elems,), dst_dtype)
            T.copy(src, src_local)
            for i in T.Parallel(num_elems):
                dst_local[i] = src_local[i]
            T.copy(dst_local, dst)

    compiled_copy = tilelang.compile(copy_cast_kernel, target="ppu")
    compiled_parallel = tilelang.compile(parallel_cast_kernel, target="ppu")

    for compiled in (compiled_copy, compiled_parallel):
        source = compiled.get_kernel_source()
        assert "#include <tl_templates/ppu/api_builtin.h>" in source
        assert expected_macro in source
        assert forbidden_legacy not in source

    src_torch_dtype = getattr(torch, src_dtype)
    dst_torch_dtype = getattr(torch, dst_dtype)
    inp = torch.randn(num_elems, dtype=torch.float32, device="cuda").to(src_torch_dtype)
    out_copy = torch.zeros(num_elems, dtype=dst_torch_dtype, device="cuda")
    out_parallel = torch.zeros(num_elems, dtype=dst_torch_dtype, device="cuda")

    compiled_copy(inp, out_copy)
    compiled_parallel(inp, out_parallel)

    expected = inp.to(dst_torch_dtype)
    torch.testing.assert_close(out_copy, expected)
    torch.testing.assert_close(out_parallel, expected)


def test_ppu_grid_sync_header_invariants():
    """Template headers use cooperative_groups_compat.h and sail::cooperative_groups."""
    env_mod = importlib.import_module("tilelang.env")
    ppu_templates = Path(env_mod.TILELANG_TEMPLATE_PATH) / "tl_templates" / "ppu"
    grid_sync_src = (ppu_templates / "grid_sync.h").read_text(encoding="utf-8")
    cg_compat_src = (ppu_templates / "cooperative_groups_compat.h").read_text(encoding="utf-8")

    assert '#include "cooperative_groups_compat.h"' in grid_sync_src
    assert "#include <cooperative_groups.h>" not in grid_sync_src
    assert "sail::cooperative_groups::" in grid_sync_src
    assert re.search(r"(?<!sail::)\bcooperative_groups::", grid_sync_src) is None

    assert '#include "api_builtin.h"' in cg_compat_src
    assert "#include <sail/cooperative_groups.h>" in cg_compat_src
    assert "namespace cooperative_groups = ::cooperative_groups;" in cg_compat_src


@tilelang.testing.requires_ppu
def test_ppu_grid_sync_sdk_compat():
    """T.sync_grid() lowers through grid_sync.h/api_builtin.h and synchronizes blocks."""
    blocks = 2
    threads = 32
    elements = blocks * threads

    @T.prim_func
    def kernel(
        data: T.Tensor((elements,), T.int32),
        out: T.Tensor((elements,), T.int32),
    ):
        with T.Kernel(blocks, threads=threads) as bx:
            tx = T.get_thread_binding(0)
            idx = bx * threads + tx
            peer = ((bx + 1) % blocks) * threads + (threads - 1 - tx)
            data[idx] = idx + 1
            T.sync_grid()
            out[idx] = data[peer]

    compiled = tilelang.compile(kernel, target="ppu", execution_backend="tvm_ffi")
    source = compiled.get_kernel_source()
    assert "#include <tl_templates/ppu/api_builtin.h>" in source
    assert "#include <tl_templates/ppu/cooperative_groups_compat.h>" in source
    assert "#include <tl_templates/ppu/grid_sync.h>" in source
    assert "#include <cooperative_groups.h>" not in source
    assert "tl::sync_grid();" in source

    data = torch.zeros(elements, dtype=torch.int32, device="cuda")
    out = torch.zeros(elements, dtype=torch.int32, device="cuda")
    compiled(data, out)

    expected = torch.empty(elements, dtype=torch.int32, device="cuda")
    for b in range(blocks):
        for t in range(threads):
            peer = ((b + 1) % blocks) * threads + (threads - 1 - t)
            expected[b * threads + t] = peer + 1
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


def test_ppu_compile_commands_omit_sail_include(tmp_path, monkeypatch):
    """PPU compile drivers include targets/x86_64-linux/include without include/sail."""
    fake_sdk = tmp_path / "fake_ppu_sdk"
    fake_inc = fake_sdk / "targets" / "x86_64-linux" / "include"
    fake_sail_inc = fake_inc / "sail"
    fake_sail_inc.mkdir(parents=True)
    (fake_sdk / "include").mkdir(parents=True)
    (fake_sdk / "bin").mkdir(parents=True)
    fake_actlize = tmp_path / "fake_actlize"
    fake_actlize.mkdir()

    env_mod = importlib.import_module("tilelang.env")
    monkeypatch.setenv("PPU_SDK", str(fake_sdk))
    monkeypatch.setattr(hgcc, "get_target_compute_version", lambda _target=None: "1.0")
    monkeypatch.setattr(hgcc, "get_target_arch", lambda _cv: "ppu_arch")
    monkeypatch.setattr(env_mod, "ACTLIZE_INCLUDE_DIR", str(fake_actlize))
    monkeypatch.setattr(hgcc, "ACTLIZE_INCLUDE_DIR", str(fake_actlize))

    captured_cmds: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        captured_cmds.append(list(cmd))
        out_path = Path(cmd[cmd.index("-o") + 1])
        out_path.write_bytes(b"fake")
        stdout = b"" if kwargs.get("stdout") == subprocess.PIPE else ""
        return SimpleNamespace(returncode=0, stdout=stdout, stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)

    target = Target("ppu")
    binary = hgcc.compile_ppu('extern "C" __global__ void noop() {}\n', target=target)
    assert binary == b"fake"

    libgen = LibraryGenerator(target)
    libgen.assign_pass_configs({})
    libgen.update_lib_code('extern "C" __global__ void noop() {}\n')
    try:
        libgen.compile_lib()
    finally:
        for path in (libgen.srcpath, libgen.libpath):
            if path and Path(path).exists():
                Path(path).unlink()

    assert len(captured_cmds) == 2
    expected_inc_flag = f"-I{fake_inc}"
    forbidden_sail_flag = f"-I{fake_sail_inc}"
    for cmd in captured_cmds:
        assert expected_inc_flag in cmd
        assert forbidden_sail_flag not in cmd
        assert not any(arg.rstrip("/").endswith("/sail") for arg in cmd)


@tilelang.testing.requires_ppu
def test_ppu_bfloat16_atomic_add_sdk_compat():
    """Scalar and vectorized float32 -> bfloat16 atomic adds compile and match reference."""

    @T.prim_func
    def scalar_atomic_add(
        src: T.Tensor((1,), "float32"),
        dst: T.Tensor((1,), "bfloat16"),
    ):
        with T.Kernel(1, threads=1):
            T.atomic_add(dst[0], src[0])

    num_elems = 4

    @T.prim_func
    def vectorized_atomic_add(
        src: T.Tensor((num_elems,), "float32"),
        dst: T.Tensor((num_elems,), "bfloat16"),
    ):
        with T.Kernel(1, threads=1):
            for i in T.serial(num_elems // 2):
                T.atomic_addx2(dst[i * 2], src[i * 2])

    compiled_scalar = tilelang.compile(scalar_atomic_add, target="ppu")
    compiled_vec = tilelang.compile(vectorized_atomic_add, target="ppu")

    scalar_src = compiled_scalar.get_kernel_source()
    vec_src = compiled_vec.get_kernel_source()
    for source in (scalar_src, vec_src):
        assert "#include <tl_templates/ppu/api_builtin.h>" in source
        assert "#include <tl_templates/ppu/atomic.h>" in source
    assert "AtomicAdd(" in scalar_src
    assert "AtomicAddx2(" in vec_src

    src_scalar = torch.tensor([2.5], dtype=torch.float32, device="cuda")
    dst_scalar = torch.tensor([1.0], dtype=torch.bfloat16, device="cuda")
    compiled_scalar(src_scalar, dst_scalar)
    torch.testing.assert_close(dst_scalar, torch.tensor([3.5], dtype=torch.bfloat16, device="cuda"), rtol=0, atol=0)

    src_vec = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32, device="cuda")
    dst_vec = torch.tensor([0.5, 1.5, 2.5, 3.5], dtype=torch.bfloat16, device="cuda")
    compiled_vec(src_vec, dst_vec)
    torch.testing.assert_close(
        dst_vec,
        torch.tensor([1.5, 3.5, 5.5, 7.5], dtype=torch.bfloat16, device="cuda"),
        rtol=0,
        atol=0,
    )


if __name__ == "__main__":
    tilelang.testing.main()
