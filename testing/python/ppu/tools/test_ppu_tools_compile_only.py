"""PPU mirror of the compile-only cases in testing/python/tools/test_tilelang_tools_compile_only.py."""

import subprocess
import sys
from pathlib import Path

import pytest

import tilelang
import tilelang.ppu.language as T
import tilelang.testing
from tilelang.tools.compile_only import (
    compile_kernel_source,
    ppu_codegen_available,
    resolve_target,
)

_COMPILE_ONLY_EXAMPLE = """\
import tilelang
import tilelang.ppu.language as T


@tilelang.jit
def add(A, B):
    N = 64
    A: T.Tensor((N,), T.float16)
    B: T.Tensor((N,), T.float16)
    C = T.empty((N,), T.float16)
    with T.Kernel(1, threads=64):
        for i in T.Parallel(N):
            C[i] = A[i] + B[i]  # line_marker_store
    return C
"""


@tilelang.jit
def _add(A, B):
    N = 64
    A: T.Tensor((N,), T.float16)
    B: T.Tensor((N,), T.float16)
    C = T.empty((N,), T.float16)
    with T.Kernel(1, threads=64):
        for i in T.Parallel(N):
            C[i] = A[i] + B[i]  # line_marker_jit
    return C


def _run_cli(*args):
    return subprocess.run(
        [sys.executable, "-I", "-m", "tilelang.tools.compile_only", *args],
        capture_output=True,
        text=True,
        check=False,
        timeout=180,
    )


def _looks_like_generated_source(text: str) -> bool:
    source = text.strip()
    if not source:
        return False
    markers = (
        "#include",
        'extern "C"',
        "tilelang target",
        "primfn",
        "@T.prim_func",
        "_kernel",
    )
    return any(marker in source for marker in markers)


def test_resolve_target_ppu_forms():
    assert resolve_target("ppu") == {"kind": "ppu", "arch": "ppu_10"}
    assert resolve_target("ppu -arch=ppu_15") == {"kind": "ppu", "arch": "ppu_15"}
    assert resolve_target('{"kind": "ppu"}') == {"kind": "ppu", "arch": "ppu_10"}
    assert resolve_target('{"kind": "ppu", "arch": "ppu_15"}') == {"kind": "ppu", "arch": "ppu_15"}


@pytest.mark.skipif(
    not ppu_codegen_available(),
    reason="PPU codegen FFI missing (wheel built without PPU support)",
)
def test_compile_kernel_source_optional_ppu():
    source = compile_kernel_source(_add.get_tir(), "ppu")

    assert source.strip()
    assert _looks_like_generated_source(source)
    assert "__global__" in source
    assert "add_kernel" in source


@pytest.mark.skipif(
    not ppu_codegen_available(),
    reason="PPU codegen FFI missing (wheel built without PPU support)",
)
def test_compile_only_cli_optional_ppu_target(tmp_path: Path):
    example = tmp_path / "example.py"
    output = tmp_path / "out.s"
    example.write_text(_COMPILE_ONLY_EXAMPLE)

    result = _run_cli("--target", "ppu", "--output_file", str(output), str(example))

    assert result.returncode == 0, result.stderr
    text = output.read_text()
    assert text.strip()
    assert _looks_like_generated_source(text)
    assert "__global__" in text
    assert "add_kernel" in text


if __name__ == "__main__":
    tilelang.testing.main()
