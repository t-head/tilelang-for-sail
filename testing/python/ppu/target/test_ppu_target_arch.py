"""Unit tests for PPU target normalization, have_mbarrier, and runtime device attributes."""

from __future__ import annotations

import pytest

import tilelang.testing
from tilelang import tvm
from tilelang.backend.target import determine_target
from tilelang.contrib import hgcc
from tilelang.ppu import target as ppu_target
from tvm.target import Target

pytestmark = pytest.mark.skipif(
    tvm.get_global_func("tl.TargetIsPPU", allow_missing=True) is None,
    reason="Requires a build with PPU target support",
)


@pytest.mark.parametrize(
    "raw_arch,expected",
    [
        ("ppu_10", "ppu_10"),
        ("ppu001", "ppu_10"),
        ("ppu0010", "ppu_10"),
        ("PPU0010", "ppu_10"),
        ("  ppu_15  ", "ppu_15"),
        ("ppu0015", "ppu_15"),
        ("ppu_15a", "ppu_15"),
        ("ppu0015f", "ppu_15"),
    ],
)
def test_normalize_ppu_arch_aliases(raw_arch, expected):
    assert ppu_target.normalize_ppu_arch(raw_arch) == expected


def test_normalize_ppu_arch_rejects_unknown():
    with pytest.raises(ValueError, match="Unsupported PPU arch"):
        ppu_target.normalize_ppu_arch("ppu_invalid")


@pytest.mark.parametrize(
    "raw_arch,expected_arch,expected_cv",
    [
        ("ppu0015", "ppu_15", "1.5"),
        ("ppu0010", "ppu_10", "1.0"),
        ("ppu001", "ppu_10", "1.0"),
        ("ppu_15", "ppu_15", "1.5"),
        ("ppu_10", "ppu_10", "1.0"),
    ],
)
def test_normalize_ppu_target_dict_and_object(raw_arch, expected_arch, expected_cv):
    target_from_dict = determine_target({"kind": "ppu", "arch": raw_arch}, return_object=True)
    assert isinstance(target_from_dict, Target)
    assert target_from_dict.kind.name == "ppu"
    assert str(target_from_dict.attrs["arch"]) == expected_arch
    assert hgcc.get_target_compute_version(target_from_dict) == expected_cv

    raw_target = Target({"kind": "ppu", "arch": raw_arch})
    normalized = determine_target(raw_target, return_object=True)
    assert isinstance(normalized, Target)
    assert str(normalized.attrs["arch"]) == expected_arch
    assert hgcc.get_target_compute_version(raw_target) == expected_cv


def test_normalize_ppu_target_ignores_non_ppu():
    cuda_dict = {"kind": "cuda", "arch": "sm_90"}
    assert ppu_target.normalize_ppu_target(cuda_dict) is None
    assert ppu_target.normalize_ppu_target(Target(cuda_dict)) is None


@pytest.mark.parametrize(
    "target_config,expected",
    [
        ({"kind": "ppu", "arch": "ppu_10"}, False),
        ({"kind": "ppu", "arch": "ppu001"}, False),
        ({"kind": "ppu", "arch": "ppu0010"}, False),
        ({"kind": "ppu", "arch": "ppu_15"}, True),
        ({"kind": "ppu", "arch": "ppu0015"}, True),
        ({"kind": "cuda", "arch": "sm_90"}, False),
    ],
)
def test_have_mbarrier_by_target(target_config, expected):
    assert hgcc.have_mbarrier(Target(target_config)) is expected


def test_have_mbarrier_uses_current_target():
    with Target({"kind": "ppu", "arch": "ppu_10"}):
        assert hgcc.have_mbarrier() is False
    with Target({"kind": "ppu", "arch": "ppu_15"}):
        assert hgcc.have_mbarrier() is True
    with Target({"kind": "cuda", "arch": "sm_90"}):
        assert hgcc.have_mbarrier() is False


def test_get_target_compute_version_ignores_non_ppu_current_target(monkeypatch):
    class _FakeDev:
        exist = True
        compute_version = "8.9"

    monkeypatch.setattr(tvm, "device", lambda *_args, **_kwargs: _FakeDev())
    with Target({"kind": "cuda", "arch": "sm_90"}):
        assert hgcc.get_target_compute_version() == "1.5"


@tilelang.testing.requires_ppu
def test_ppu_device_multi_processor_count_on_live_ppu():
    ppu_dev_type = getattr(tvm.ffi.DLDeviceType, "kDLPPU", 19)
    dev = tvm.device(ppu_dev_type, 0)
    assert dev.exist
    assert int(dev.multi_processor_count) > 0
