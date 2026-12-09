"""PPU mirror of the three build_pass_data cases of testing/python/debug/test_pass_visualizer.py."""

import os

import tilelang
import tilelang.testing
from tilelang import tvm

from tilelang.tools.pass_visualizer.viewer import (
    build_pass_data,
    emit_html,
    emit_txt,
)


def _example_gemm_relu_path() -> str:
    return os.path.join(
        os.path.dirname(tilelang.tools.pass_visualizer.__file__),
        "examples",
        "gemm_relu.py",
    )


@tilelang.testing.requires_ppu
def test_build_pass_data_and_emit():
    """End-to-end: observe the real prologue and emit HTML/txt."""
    kernel_path = _example_gemm_relu_path()
    with open(kernel_path) as f:
        source = f.read()

    kwargs = {"M": 128, "N": 128, "K": 128, "block_M": 64, "block_N": 64, "block_K": 32}
    name, stages = build_pass_data(kernel_path, None, "auto", kwargs, source)

    assert name == "gemm_relu"
    # source + (input) + at least one pass.
    assert len(stages) >= 3
    for st in stages:
        assert "name" in st and "flag" in st and "rows" in st
    flags = {st["flag"] for st in stages}
    assert "source" in flags
    assert "input" in flags
    stage_names = [st["name"].split("] ", 1)[-1] for st in stages[2:]]
    assert "LayoutInference" in stage_names
    assert "LowerTileOp" in stage_names
    assert "AddWrapperForSingleBufStore" in stage_names
    assert "DecoupleTypeCast" in stage_names
    assert "pass_fn" not in stage_names

    html = emit_html(name, stages)
    assert "Pass browser" in html
    assert "gemm_relu" in html

    txt = emit_txt(name, stages)
    assert "kernel: gemm_relu" in txt
    assert "T.gemm" in txt


@tilelang.testing.requires_ppu
def test_build_pass_data_observes_canonical_prologue(monkeypatch):
    """A newly introduced real pipeline pass appears without a viewer pass list."""
    kernel_path = _example_gemm_relu_path()
    with open(kernel_path) as f:
        source = f.read()

    @tvm.transform.module_pass(opt_level=0, name="test.InjectedPipelinePass")
    def injected_pass(mod, _ctx):
        return mod

    def injected_prologue(mod, _target):
        return injected_pass(mod)

    monkeypatch.setattr("tilelang.ppu.pipeline.PPUPassPipelineBodyPrologue", injected_prologue)
    kwargs = {"M": 128, "N": 128, "K": 128, "block_M": 64, "block_N": 64, "block_K": 32}
    _name, stages = build_pass_data(kernel_path, None, "ppu", kwargs, source)

    assert [stage["name"] for stage in stages] == ["source code", "(input)", "[01] InjectedPipelinePass"]


@tilelang.testing.requires_ppu
def test_build_pass_data_respects_jit_pass_configs(tmp_path):
    """Conditional stages use the analyzed JITImpl's real PassContext config."""
    kernel_path = _example_gemm_relu_path()
    with open(kernel_path) as f:
        default_source = f.read()

    kwargs = {"M": 128, "N": 128, "K": 128, "block_M": 64, "block_N": 64, "block_K": 32}
    _name, default_stages = build_pass_data(kernel_path, None, "ppu", kwargs, default_source)
    default_stage_names = [st["name"].split("] ", 1)[-1] for st in default_stages[2:]]
    assert "LetInline" not in default_stage_names

    configured_source = default_source.replace(
        "@tilelang.jit(out_idx=[-1])",
        '@tilelang.jit(out_idx=[-1], pass_configs={"tl.force_let_inline": True})',
    )
    configured_path = tmp_path / "gemm_relu_force_let_inline.py"
    configured_path.write_text(configured_source)

    _name, configured_stages = build_pass_data(str(configured_path), None, "ppu", kwargs, configured_source)
    configured_stage_names = [st["name"].split("] ", 1)[-1] for st in configured_stages[2:]]
    assert "LetInline" in configured_stage_names


if __name__ == "__main__":
    tilelang.testing.main()
