"""Validate PPU cache policies, AIU cache ops/prefetch, and tilelang.ppu __ld*/__st* codegen & SASS without requiring a device."""

import inspect
import os
from pathlib import Path
import subprocess

import pytest

import tilelang
import tilelang.language as T
import tilelang.ppu as tl_ppu
from tilelang import tvm
from tilelang.engine.lower import lower, tilelang_callback_ppu_compile
from tilelang.layout import make_full_bank_swizzled_layout

if tvm.get_global_func("target.build.tilelang_ppu", allow_missing=True) is None:
    pytest.skip("Requires a build with PPU codegen", allow_module_level=True)


def _get_target():
    return tvm.target.Target({"kind": "ppu", "arch": "ppu_15"})


LOAD_POLICY_KP = {
    "ca": "",
    "cr": ".kp1",
    "cg": ".kp2",
    "rt": ".kp3",
    "cs": ".kp4",
    "cv": ".kp3",
    "bl": ".kp6",
    "ba": ".kp7",
}

STORE_POLICY_KP = {
    "wb": "",
    "cg": ".kp2",
    "wt": ".kp3",
    "cs": ".kp4",
    "bl": ".kp6",
    "ba": ".kp7",
}

AIU_POLICY_KP = {
    "cg": ".kp2",
    "rt": ".kp3",
    "cs": ".kp4",
    "bl": ".kp6",
    "ba": ".kp7",
}


def _lower_source(program, config=None):
    cfg = dict(config or {})
    target = _get_target()
    with target, tvm.transform.PassContext(opt_level=3, config=cfg):
        return lower(program, target=target, enable_device_compile=False).kernel_source


@pytest.fixture(scope="module")
def sdk_tools():
    sdk = os.environ.get("PPU_SDK")
    if not sdk or not Path(sdk, "bin", "hgcc").is_file():
        pytest.skip("PPU SDK compiler is required; no PPU device is needed")
    tools = (Path(sdk, "bin", "llvm-dis"), Path(sdk, "bin", "llvm-objdump"))
    if not all(tool.is_file() for tool in tools):
        pytest.skip("PPU SDK llvm-dis and llvm-objdump are required")
    return tools


def _assemble(source, tmp_path, tools):
    binary = tilelang_callback_ppu_compile(
        source,
        _get_target(),
        {"tl.device_compile_flags": ["-keep", "--keep-dir", str(tmp_path)]},
    )
    assert binary
    bitcode = list(tmp_path.glob("*ppu-ppu0015.bc"))
    objects = list(tmp_path.glob("*ppu0015.o"))
    assert len(bitcode) == 1
    assert len(objects) == 1
    dis = subprocess.run([str(tools[0]), str(bitcode[0]), "-o", "-"], capture_output=True, text=True, timeout=30)
    assert dis.returncode == 0, dis.stderr
    obj = subprocess.run([str(tools[1]), "-d", str(objects[0])], capture_output=True, text=True, timeout=30)
    assert obj.returncode == 0, obj.stderr
    return dis.stdout, obj.stdout


def test_ppu_isolation_and_public_surface_unchanged():
    from tvm.tirx.expr import CallEffectKind

    # New PPU cached load/store APIs must NOT leak into common tilelang.language.
    for name in ("__ldcv", "__ldcg", "__ldcs", "__ldca", "__stwt", "__stcg", "__stcs", "__stwb"):
        assert not hasattr(T, name), f"{name} must stay isolated in tilelang.ppu"
        assert hasattr(tl_ppu, name), f"{name} must be exported by tilelang.ppu"

    # Common T.__ldg keeps original Pure effect kind; PPU ops use tl.ppu.* with ReadState/Opaque.
    common_ldg = tvm.tirx.op.Op.get("tl.__ldg")
    assert int(common_ldg.get_attr("TCallEffectKind")) == int(CallEffectKind.Pure.value)

    for op_name in ("tl.ppu.__ldg", "tl.ppu.__ldcv", "tl.ppu.__ldcg", "tl.ppu.__ldcs", "tl.ppu.__ldca"):
        op = tvm.tirx.op.Op.get(op_name)
        assert int(op.get_attr("TCallEffectKind")) == int(CallEffectKind.ReadState.value), op_name
        assert bool(op.get_attr("TVectorizable")) is True, op_name

    for op_name in ("tl.ppu.__stwt", "tl.ppu.__stcg", "tl.ppu.__stcs", "tl.ppu.__stwb"):
        op = tvm.tirx.op.Op.get(op_name)
        assert int(op.get_attr("TCallEffectKind")) == int(CallEffectKind.Opaque.value), op_name

    # Common T.copy, T.async_copy, T.ppu_aiu_load, and T.ldg32/T.stg32 keep original signatures.
    copy_params = set(inspect.signature(T.copy).parameters)
    assert {"load_cache_policy", "store_cache_policy", "aiu_prefetch"}.isdisjoint(copy_params)
    assert "annotations" in copy_params

    async_copy_params = set(inspect.signature(T.async_copy).parameters)
    assert "load_cache_policy" not in async_copy_params
    assert "annotations" in async_copy_params

    aiu_params = set(inspect.signature(T.ppu_aiu_load).parameters)
    assert {"prefetch_bytes", "cache_op"}.isdisjoint(aiu_params)

    assert "cache_policy" not in inspect.signature(T.ldg32).parameters
    assert "cache_policy" not in inspect.signature(T.stg32).parameters


@pytest.mark.parametrize("policy", ["evict_first", "evict_last"])
def test_eviction_policy_ignored_on_ppu(policy, capfd):
    @T.prim_func
    def main(A: T.Tensor((128,), "float16"), B: T.Tensor((128,), "float16")):
        with T.Kernel(1, threads=32):
            frag = T.alloc_fragment((128,), "float16")
            T.copy(A, frag, eviction_policy=policy)
            T.copy(frag, B)

    capfd.readouterr()
    src = _lower_source(main)
    err = capfd.readouterr().err
    assert "load_global_cached" not in src
    assert "is ignored on PPU" in err


def test_eviction_policy_coexists_with_ppu_cache_policy(capfd):
    @T.prim_func
    def main(A: T.Tensor((128,), "float16"), B: T.Tensor((128,), "float16")):
        with T.Kernel(1, threads=32):
            frag = T.alloc_fragment((128,), "float16")
            tl_ppu.copy(A, frag, eviction_policy="evict_first", load_cache_policy="cv")
            tl_ppu.copy(frag, B, eviction_policy="evict_last", store_cache_policy="wt")

    capfd.readouterr()
    src = _lower_source(main)
    err = capfd.readouterr().err
    assert "tl::load_global_cached<tl::LoadCachePolicy::kCV>" in src
    assert "tl::store_global_cached<tl::StoreCachePolicy::kWT" in src
    assert "is ignored on PPU" not in err


def test_common_copy_annotations_channel_works(sdk_tools, tmp_path):
    @T.prim_func
    def simt_ann(A: T.Tensor((256,), "float16"), B: T.Tensor((256,), "float16")):
        with T.Kernel(1, threads=32):
            frag = T.alloc_fragment((256,), "float16")
            T.copy(A, frag, annotations={"load_cache_policy": tvm.tirx.StringImm("cv")})
            T.copy(frag, B, annotations={"store_cache_policy": tvm.tirx.StringImm("wt")})

    src_simt = _lower_source(simt_ann)
    assert "tl::load_global_cached<tl::LoadCachePolicy::kCV>" in src_simt
    assert "tl::store_global_cached<tl::StoreCachePolicy::kWT" in src_simt

    @T.prim_func
    def aiu_ann(A: T.Tensor((16, 64), "float16"), B: T.Tensor((16, 64), "float16")):
        with T.Kernel(1, threads=32):
            s = T.alloc_shared((16, 64), "float16")
            T.annotate_layout({s: make_full_bank_swizzled_layout(s)})
            T.copy(
                A,
                s,
                prefer_instruction="aiu",
                annotations={
                    "load_cache_policy": tvm.tirx.StringImm("rt"),
                    "aiu_prefetch": tvm.tirx.IntImm("int32", 256),
                },
            )
            T.copy(s, B)

    src_aiu = _lower_source(aiu_ann, {"tl.disable_aiu_lower": False})
    assert "tl::aiu_load<true, tl::AiuCacheOp::kRT>(" in src_aiu
    assert "tl::AiuPrefetch::kLLC256B" in src_aiu
    _, sass = _assemble(src_aiu, tmp_path, sdk_tools)
    aiu_lines = [line for line in sass.splitlines() if "vmem.aiu.ld.tsm." in line]
    assert len(aiu_lines) == 1
    assert ".kp3" in aiu_lines[0] and ".pref256" in aiu_lines[0]

    @T.prim_func
    def async_ann(A: T.Tensor((16, 64), "float16"), B: T.Tensor((16, 64), "float16")):
        with T.Kernel(1, threads=32):
            s = T.alloc_shared((16, 64), "float16")
            T.async_copy(A, s, annotations={"load_cache_policy": tvm.tirx.StringImm("cg")})
            T.ptx_wait_group(0)
            T.copy(s, B)

    src_async = _lower_source(async_ann)
    assert "tl::cp_async_gs<16, tl::LoadCachePolicy::kCG>(" in src_async


def test_evict_normal_is_noop_on_ppu(capfd):
    @T.prim_func
    def main(A: T.Tensor((128,), "float16"), B: T.Tensor((128,), "float16")):
        with T.Kernel(1, threads=32):
            frag = T.alloc_fragment((128,), "float16")
            T.copy(A, frag, eviction_policy="evict_normal")
            T.copy(frag, B)

    capfd.readouterr()
    src = _lower_source(main)
    err = capfd.readouterr().err
    assert "load_global_cached" not in src
    assert "is ignored on PPU" not in err


def test_invalid_policy_and_direction_diagnostics():
    @T.prim_func
    def bad_load_name(A: T.Tensor((128,), "float16"), B: T.Tensor((128,), "float16")):
        with T.Kernel(1, threads=32):
            tl_ppu.copy(A, B, load_cache_policy="bogus")

    with pytest.raises(Exception, match='Unsupported T.copy load_cache_policy="bogus"'):
        _lower_source(bad_load_name)

    @T.prim_func
    def bad_store_name(A: T.Tensor((128,), "float16"), B: T.Tensor((128,), "float16")):
        with T.Kernel(1, threads=32):
            tl_ppu.copy(A, B, store_cache_policy="bogus")

    with pytest.raises(Exception, match='Unsupported T.copy store_cache_policy="bogus"'):
        _lower_source(bad_store_name)

    @T.prim_func
    def bad_load_scope(A: T.Tensor((128,), "float16"), B: T.Tensor((128,), "float16")):
        with T.Kernel(1, threads=32):
            s = T.alloc_shared((128,), "float16")
            f = T.alloc_fragment((128,), "float16")
            T.copy(A, s)
            tl_ppu.copy(s, f, load_cache_policy="cv")
            T.copy(f, B)

    with pytest.raises(Exception, match="requires a global source buffer"):
        _lower_source(bad_load_scope)

    @T.prim_func
    def bad_store_scope(A: T.Tensor((128,), "float16"), B: T.Tensor((128,), "float16")):
        with T.Kernel(1, threads=32):
            s = T.alloc_shared((128,), "float16")
            tl_ppu.copy(A, s, store_cache_policy="wt")
            T.copy(s, B)

    with pytest.raises(Exception, match="requires a global destination buffer"):
        _lower_source(bad_store_scope)

    @T.prim_func
    def bad_aiu_policy(A: T.Tensor((16, 64), "float16"), B: T.Tensor((16, 64), "float16")):
        with T.Kernel(1, threads=32):
            s = T.alloc_shared((16, 64), "float16")
            T.annotate_layout({s: make_full_bank_swizzled_layout(s)})
            tl_ppu.copy(A, s, prefer_instruction="aiu", load_cache_policy="cv")
            T.copy(s, B)

    with pytest.raises(Exception, match='prefer_instruction="aiu" only supports load_cache_policy'):
        _lower_source(bad_aiu_policy, {"tl.disable_aiu_lower": False})

    with pytest.raises(ValueError, match='only supports load_cache_policy "ca" or "cg"'):

        @T.prim_func
        def bad_async_policy(A: T.Tensor((16, 64), "float16"), B: T.Tensor((16, 64), "float16")):
            with T.Kernel(1, threads=32):
                s = T.alloc_shared((16, 64), "float16")
                tl_ppu.async_copy(A, s, load_cache_policy="rt")
                T.ptx_wait_group(0)
                T.copy(s, B)

        _ = bad_async_policy

    @T.prim_func
    def bad_async_policy_raw_ann(A: T.Tensor((16, 64), "float16"), B: T.Tensor((16, 64), "float16")):
        with T.Kernel(1, threads=32):
            s = T.alloc_shared((16, 64), "float16")
            T.async_copy(A, s, annotations={"load_cache_policy": tvm.tirx.StringImm("rt")})
            T.ptx_wait_group(0)
            T.copy(s, B)

    with pytest.raises(Exception, match='T.async_copy only supports load_cache_policy "ca" or "cg"'):
        _lower_source(bad_async_policy_raw_ann)

    @T.prim_func
    def bad_prefetch_when_aiu_disabled(A: T.Tensor((16, 64), "float16"), B: T.Tensor((16, 64), "float16")):
        with T.Kernel(1, threads=32):
            s = T.alloc_shared((16, 64), "float16")
            T.annotate_layout({s: make_full_bank_swizzled_layout(s)})
            tl_ppu.copy(A, s, aiu_prefetch=256)
            T.copy(s, B)

    with pytest.raises(Exception, match="aiu_prefetch requires AIU lowering"):
        _lower_source(bad_prefetch_when_aiu_disabled, {"tl.disable_aiu_lower": True})

    @T.prim_func
    def bad_prefetch_sync(A: T.Tensor((16, 64), "float16"), B: T.Tensor((16, 64), "float16")):
        with T.Kernel(1, threads=32):
            s = T.alloc_shared((16, 64), "float16")
            tl_ppu.copy(A, s, prefer_instruction="sync", aiu_prefetch=64)
            T.copy(s, B)

    with pytest.raises(Exception, match='aiu_prefetch conflicts with prefer_instruction="sync"'):
        _lower_source(bad_prefetch_sync, {"tl.disable_aiu_lower": False})


def test_ppu_aiu_load_ir_validation():
    ptr = tvm.tirx.Var("p", "handle")
    call_default = tl_ppu.ppu_aiu_load(ptr, ptr, 128, 16, 128, 16, 128, 0, 0, 0)
    assert len(call_default.args) == 11
    assert "aiu_prefetch" not in call_default.annotations
    assert "cache_op" not in call_default.annotations

    call_linear_cache = tl_ppu.ppu_aiu_load(ptr, ptr, 128, 16, 128, 16, 128, 0, 0, 0, is_swizzle=0, cache_op="rt")
    assert len(call_linear_cache.args) == 11
    assert "aiu_prefetch" not in call_linear_cache.annotations
    assert str(call_linear_cache.annotations["cache_op"].value) == "rt"

    call_rt = tl_ppu.ppu_aiu_load(ptr, ptr, 128, 16, 128, 16, 128, 0, 0, 0, prefetch_bytes=256, cache_op="rt")
    assert len(call_rt.args) == 11
    assert int(call_rt.annotations["aiu_prefetch"].value) == 256
    assert str(call_rt.annotations["cache_op"].value) == "rt"

    with pytest.raises(ValueError, match="ppu_aiu_load cache_op must be"):
        tl_ppu.ppu_aiu_load(ptr, ptr, 128, 16, 128, 16, 128, 0, 0, 0, cache_op="cv")

    with pytest.raises(TypeError, match="ppu_aiu_load cache_op must be a compile-time string"):
        tl_ppu.ppu_aiu_load(ptr, ptr, 128, 16, 128, 16, 128, 0, 0, 0, cache_op=123)


def test_ppu_aiu_load_linear_default_preserves_no_prefetch(sdk_tools, tmp_path):
    @T.prim_func
    def linear_default(A: T.Tensor((16, 64), "float16"), B: T.Tensor((16, 64), "float16")):
        with T.Kernel(1, threads=32):
            s = T.alloc_shared((16, 64), "float16")
            T.ppu_aiu_load(
                T.access_ptr(s[0, 0], "w"),
                T.access_ptr(A[0, 0], "r"),
                128,
                16,
                128,
                16,
                128,
                0,
                0,
                0,
                is_swizzle=0,
            )
            T.ptx_commit_group()
            T.ptx_wait_group(0)
            T.copy(s, B)

    src = _lower_source(linear_default)
    assert "tl::aiu_load<false>(" in src
    assert "tl::AiuPrefetch::" not in src
    default_dir = tmp_path / "default"
    default_dir.mkdir()
    _, sass_default = _assemble(src, default_dir, sdk_tools)
    aiu_default = [line for line in sass_default.splitlines() if "vmem.aiu.ld.tsm." in line]
    assert len(aiu_default) == 1
    assert ".pref" not in aiu_default[0]

    @T.prim_func
    def linear_explicit_128(A: T.Tensor((16, 64), "float16"), B: T.Tensor((16, 64), "float16")):
        with T.Kernel(1, threads=32):
            s = T.alloc_shared((16, 64), "float16")
            tl_ppu.ppu_aiu_load(
                T.access_ptr(s[0, 0], "w"),
                T.access_ptr(A[0, 0], "r"),
                128,
                16,
                128,
                16,
                128,
                0,
                0,
                0,
                is_swizzle=0,
                prefetch_bytes=128,
            )
            T.ptx_commit_group()
            T.ptx_wait_group(0)
            T.copy(s, B)

    src_explicit = _lower_source(linear_explicit_128)
    assert "tl::aiu_load<false>(" in src_explicit
    assert "tl::AiuPrefetch::kLLC128B" in src_explicit
    explicit_dir = tmp_path / "explicit"
    explicit_dir.mkdir()
    _, sass_explicit = _assemble(src_explicit, explicit_dir, sdk_tools)
    aiu_explicit = [line for line in sass_explicit.splitlines() if "vmem.aiu.ld.tsm." in line]
    assert len(aiu_explicit) == 1
    assert ".pref128" in aiu_explicit[0]


@pytest.mark.parametrize("policy,kp", list(LOAD_POLICY_KP.items()))
def test_simt_load_cache_policy_sass(sdk_tools, tmp_path, policy, kp):
    @T.prim_func
    def main(A: T.Tensor((256,), "float16"), B: T.Tensor((256,), "float16")):
        with T.Kernel(1, threads=32):
            frag = T.alloc_fragment((256,), "float16")
            tl_ppu.copy(A, frag, load_cache_policy=policy)
            T.copy(frag, B)

    src = _lower_source(main)
    assert f"tl::load_global_cached<tl::LoadCachePolicy::k{policy.upper()}>" in src
    _, sass = _assemble(src, tmp_path, sdk_tools)
    ld_lines = [line for line in sass.splitlines() if "vmem.ld." in line]
    assert ld_lines, f"No vmem.ld instructions found for policy={policy}"
    if kp:
        assert any(kp in line for line in ld_lines), f"Expected {kp} in {ld_lines}"
    else:
        assert all(".kp" not in line for line in ld_lines), f"Expected default kp0 in {ld_lines}"


@pytest.mark.parametrize("policy,kp", list(STORE_POLICY_KP.items()))
def test_simt_store_cache_policy_sass(sdk_tools, tmp_path, policy, kp):
    @T.prim_func
    def main(A: T.Tensor((256,), "float16"), B: T.Tensor((256,), "float16")):
        with T.Kernel(1, threads=32):
            frag = T.alloc_fragment((256,), "float16")
            T.copy(A, frag)
            tl_ppu.copy(frag, B, store_cache_policy=policy)

    src = _lower_source(main)
    assert f"tl::store_global_cached<tl::StoreCachePolicy::k{policy.upper()}" in src
    _, sass = _assemble(src, tmp_path, sdk_tools)
    st_lines = [line for line in sass.splitlines() if "vmem.st." in line]
    assert st_lines, f"No vmem.st instructions found for policy={policy}"
    if kp:
        assert any(kp in line for line in st_lines), f"Expected {kp} in {st_lines}"
    else:
        assert all(".kp" not in line for line in st_lines), f"Expected default kp0 in {st_lines}"


def test_global_to_global_dual_policy_and_lower_ldgstg(sdk_tools, tmp_path):
    @T.prim_func
    def main(A: T.Tensor((256,), "float16"), B: T.Tensor((256,), "float16")):
        with T.Kernel(1, threads=32):
            tl_ppu.copy(A, B, load_cache_policy="cv", store_cache_policy="wt")

    src = _lower_source(main)
    assert "tl::load_global_cached<tl::LoadCachePolicy::kCV>" in src
    assert "tl::store_global_cached<tl::StoreCachePolicy::kWT" in src
    d_normal = tmp_path / "normal"
    d_normal.mkdir()
    _, sass = _assemble(src, d_normal, sdk_tools)
    assert any("vmem.ld." in line and ".kp3" in line for line in sass.splitlines())
    assert any("vmem.st." in line and ".kp3" in line for line in sass.splitlines())

    src_ldgstg = _lower_source(main, {"tl.enable_lower_ldgstg": True})
    assert "tl::load_global_128<tl::LoadCachePolicy::kCV>" in src_ldgstg
    assert "tl::store_global_128<tl::StoreCachePolicy::kWT>" in src_ldgstg
    d_ldgstg = tmp_path / "ldgstg"
    d_ldgstg.mkdir()
    _, sass_ldgstg = _assemble(src_ldgstg, d_ldgstg, sdk_tools)
    assert any("vmem.ld." in line and ".kp3" in line for line in sass_ldgstg.splitlines())
    assert any("vmem.st." in line and ".kp3" in line for line in sass_ldgstg.splitlines())


@pytest.mark.parametrize("policy,kp", list(AIU_POLICY_KP.items()))
@pytest.mark.parametrize("prefetch", [0, 128, 256])
def test_aiu_copy_cache_policy_and_prefetch_sass(sdk_tools, tmp_path, policy, kp, prefetch):
    @T.prim_func
    def main(A: T.Tensor((16, 64), "float16"), B: T.Tensor((16, 64), "float16")):
        with T.Kernel(1, threads=32):
            s = T.alloc_shared((16, 64), "float16")
            T.annotate_layout({s: make_full_bank_swizzled_layout(s)})
            tl_ppu.copy(A, s, prefer_instruction="aiu", load_cache_policy=policy, aiu_prefetch=prefetch)
            T.copy(s, B)

    src = _lower_source(main, {"tl.disable_aiu_lower": False})
    pref_enum = "kNone" if prefetch == 0 else f"kLLC{prefetch}B"
    assert f"tl::aiu_load<true, tl::AiuCacheOp::k{policy.upper()}>(" in src
    assert f"tl::AiuPrefetch::{pref_enum}" in src

    bc, sass = _assemble(src, tmp_path, sdk_tools)
    pref_tix = f".LLC::{prefetch}B" if prefetch else ""
    expected_tix = f"ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.{policy}{pref_tix}.padz.swzl.b8"
    assert expected_tix in bc

    aiu_lines = [line for line in sass.splitlines() if "vmem.aiu.ld.tsm." in line]
    assert len(aiu_lines) == 1
    assert kp in aiu_lines[0]
    if prefetch in (128, 256):
        assert f".pref{prefetch}" in aiu_lines[0]
    else:
        assert ".pref" not in aiu_lines[0]


def test_pipelined_aiu_rt_copy_sass(sdk_tools, tmp_path):
    @T.prim_func
    def main(A: T.Tensor((2, 16, 64), "float16"), B: T.Tensor((16, 64), "float16")):
        with T.Kernel(1, threads=32):
            s = T.alloc_shared((16, 64), "float16")
            T.annotate_layout({s: make_full_bank_swizzled_layout(s)})
            for k in T.Pipelined(2, num_stages=2):
                tl_ppu.copy(A[k, :, :], s, load_cache_policy="rt", aiu_prefetch=128)
                T.copy(s, B)

    src = _lower_source(main, {"tl.disable_aiu_lower": False})
    assert "tl::aiu_load<true, tl::AiuCacheOp::kRT>(" in src
    _, sass = _assemble(src, tmp_path, sdk_tools)
    aiu_lines = [line for line in sass.splitlines() if "vmem.aiu.ld.tsm." in line]
    assert aiu_lines and all(".kp3" in line for line in aiu_lines)


@pytest.mark.parametrize("policy,expected_tix_op", [(None, "ca"), ("ca", "ca"), ("cg", "cg")])
def test_cp_async_cache_policy_sass(sdk_tools, tmp_path, policy, expected_tix_op):
    @T.prim_func
    def main(A: T.Tensor((16, 64), "float16"), B: T.Tensor((16, 64), "float16")):
        with T.Kernel(1, threads=32):
            s = T.alloc_shared((16, 64), "float16")
            if policy is None:
                T.async_copy(A, s)
            else:
                tl_ppu.async_copy(A, s, load_cache_policy=policy)
            T.ptx_wait_group(0)
            T.copy(s, B)

    src = _lower_source(main)
    if policy is None:
        assert "tl::cp_async_gs<16>(" in src
    else:
        assert f"tl::cp_async_gs<16, tl::LoadCachePolicy::k{policy.upper()}>(" in src
    bc, sass = _assemble(src, tmp_path, sdk_tools)
    assert f"ppu.cp.async.{expected_tix_op}.shared.global" in bc
    acp_lines = [line for line in sass.splitlines() if "vmem.ld.tsm." in line]
    assert acp_lines
    if expected_tix_op == "ca":
        assert all(".kp1" in line for line in acp_lines)
    else:
        # Older PPU toolchains lower cp.async.cg to .kp1, newer ones to .kp2.
        assert all(".kp1" in line or ".kp2" in line for line in acp_lines)


def test_explicit_cached_intrinsics_sass(sdk_tools, tmp_path):
    @T.prim_func
    def main(
        X: T.Tensor((256,), "float32"),
        Y: T.Tensor((256,), "float32"),
    ):
        with T.Kernel(1, threads=32):
            tx = T.get_thread_binding(0)
            v_cv = tl_ppu.__ldcv(X[tx])
            v_cg = tl_ppu.__ldcg(X[tx + 32])
            v_cs = tl_ppu.__ldcs(X[tx + 64])
            v_ca = tl_ppu.__ldca(X[tx + 96])
            tl_ppu.__stwt(Y[tx], v_cv)
            tl_ppu.__stcg(Y[tx + 32], v_cg)
            tl_ppu.__stcs(Y[tx + 64], v_cs)
            tl_ppu.__stwb(Y[tx + 96], v_ca)
            vec = tl_ppu.__ldcv(X[128 + tx * 4 : 128 + tx * 4 + 4])
            tl_ppu.__stwt(Y[128 + tx * 4 : 128 + tx * 4 + 4], vec)

    src = _lower_source(main)
    assert "tl::load_global_cached<tl::LoadCachePolicy::kCV>" in src
    assert "tl::load_global_cached<tl::LoadCachePolicy::kCG>" in src
    assert "tl::load_global_cached<tl::LoadCachePolicy::kCS>" in src
    assert "tl::load_global_cached<tl::LoadCachePolicy::kCA>" in src
    assert "tl::store_global_cached<tl::StoreCachePolicy::kWT" in src
    assert "tl::store_global_cached<tl::StoreCachePolicy::kCG" in src
    assert "tl::store_global_cached<tl::StoreCachePolicy::kCS" in src
    assert "tl::store_global_cached<tl::StoreCachePolicy::kWB" in src

    _, sass = _assemble(src, tmp_path, sdk_tools)
    ld_lines = [line for line in sass.splitlines() if "vmem.ld." in line]
    st_lines = [line for line in sass.splitlines() if "vmem.st." in line]
    for kp in (".kp2", ".kp3", ".kp4"):
        assert any(kp in line for line in ld_lines), f"Missing load {kp} in {ld_lines}"
        assert any(kp in line for line in st_lines), f"Missing store {kp} in {st_lines}"
    assert any("vmem.ld.b32x4.kp3" in line for line in ld_lines)
    assert any("vmem.st.b32x4.kp3" in line for line in st_lines)


@pytest.mark.parametrize(
    "op_name,policy_cpp,kp",
    [
        ("__ldg", "kCR", ".kp1"),
        ("__ldcv", "kCV", ".kp3"),
        ("__ldcg", "kCG", ".kp2"),
        ("__ldcs", "kCS", ".kp4"),
        ("__ldca", "kCA", ""),
    ],
)
def test_cached_load_parallel_auto_vectorize_sass(sdk_tools, tmp_path, op_name, policy_cpp, kp):
    ld_fn = getattr(tl_ppu, op_name)

    @T.prim_func
    def main(X: T.Tensor((256,), "bfloat16"), Y: T.Tensor((256,), "bfloat16")):
        with T.Kernel(1, threads=32):
            for i in T.Parallel(256):
                Y[i] = ld_fn(X[i])

    src = _lower_source(main)
    assert f"tl::load_global_cached<tl::LoadCachePolicy::{policy_cpp}>" in src
    _, sass = _assemble(src, tmp_path, sdk_tools)
    ld_lines = [line for line in sass.splitlines() if "vmem.ld." in line]
    assert ld_lines, f"No vmem.ld instructions found for {op_name}"
    if kp:
        assert any(f"vmem.ld.b32x4{kp}" in line for line in ld_lines), f"Expected 128-bit vmem.ld.b32x4{kp} for {op_name}, got {ld_lines}"
    else:
        assert any("vmem.ld.b32x4" in line and ".kp" not in line for line in ld_lines), (
            f"Expected 128-bit default-policy vmem.ld.b32x4 for {op_name}, got {ld_lines}"
        )


def test_cached_load_vectorized_broadcast_scalar_and_fallback_sass(sdk_tools, tmp_path):
    @T.prim_func
    def broadcast_kernel(
        X: T.Tensor((256,), "float32"),
        scale: T.Tensor((1,), "float32"),
        Y: T.Tensor((256,), "float32"),
    ):
        with T.Kernel(1, threads=32):
            for i in T.Parallel(256):
                Y[i] = tl_ppu.__ldcv(X[i]) * tl_ppu.__ldcg(scale[0])

    src_bcast = _lower_source(broadcast_kernel)
    assert "tl::load_global_cached<tl::LoadCachePolicy::kCV>" in src_bcast
    assert "tl::load_global_cached<tl::LoadCachePolicy::kCG>(&(scale[0]))" in src_bcast
    d_bcast = tmp_path / "bcast"
    d_bcast.mkdir()
    _, sass_bcast = _assemble(src_bcast, d_bcast, sdk_tools)
    ld_bcast = [line for line in sass_bcast.splitlines() if "vmem.ld." in line]
    assert any("vmem.ld.b32x4.kp3" in line for line in ld_bcast), ld_bcast
    assert any(".kp2" in line for line in sass_bcast.splitlines()), sass_bcast

    @T.prim_func
    def gather_and_strided(
        X: T.Tensor((512,), "float32"),
        idx: T.Tensor((128,), "int32"),
        Y: T.Tensor((128,), "float32"),
    ):
        with T.Kernel(1, threads=32):
            for i in T.Parallel(128):
                Y[i] = tl_ppu.__ldcv(X[i * 2]) + tl_ppu.__ldcs(X[idx[i]])

    src_fallback = _lower_source(gather_and_strided)
    d_fb = tmp_path / "fallback"
    d_fb.mkdir()
    _, sass_fb = _assemble(src_fallback, d_fb, sdk_tools)
    assert any("vmem.ld.b32.kp3" in line for line in sass_fb.splitlines())
    assert any("vmem.ld.b32.kp4" in line for line in sass_fb.splitlines())

    # Common T.__ldg keeps its original scalar codegen on PPU.
    @T.prim_func
    def scalar_ldg_compat(X: T.Tensor((32,), "float32"), Y: T.Tensor((32,), "float32")):
        with T.Kernel(1, threads=32):
            tx = T.get_thread_binding(0)
            Y[tx] = T.__ldg(X[tx])

    src_scalar = _lower_source(scalar_ldg_compat)
    assert "__ldg(&(" in src_scalar


def test_cached_load_safe_memory_access_oob_tail_sass(sdk_tools, tmp_path):
    @T.prim_func
    def tail_kernel(X: T.Tensor((301,), "bfloat16"), Y: T.Tensor((301,), "bfloat16")):
        with T.Kernel(T.ceildiv(301, 128), threads=32) as bx:
            frag = T.alloc_fragment((128,), "bfloat16")
            for i in T.Parallel(128):
                frag[i] = tl_ppu.__ldcv(X[bx * 128 + i])
            T.copy(frag, Y[bx * 128 : bx * 128 + 128])

    src = _lower_source(tail_kernel)
    assert "tl::load_global_cached<tl::LoadCachePolicy::kCV>" in src
    assert "reinterpret_cast<const " not in src
    _, sass = _assemble(src, tmp_path, sdk_tools)
    assert any("vmem.ld." in line and ".kp3" in line for line in sass.splitlines())


def test_common_passes_untouched_and_ppu_passes_handle_cached_ops():
    cuda_target = tvm.target.Target({"kind": "cuda", "arch": "sm_80"})
    ppu_target = _get_target()

    # Common T.__ldg is untouched by common VectorizeLoop on both CUDA and PPU.
    @T.prim_func
    def common_ldg_main(X: T.Tensor((128,), "float32"), Y: T.Tensor((128,), "float32")):
        for i in T.serial(32):
            for v in T.vectorized(4):
                Y[i * 4 + v] = T.__ldg(X[i * 4 + v])

    def _call_dtypes(mod, op_name):
        dtypes = []

        def _visit(node):
            if isinstance(node, tvm.tirx.Call) and getattr(node.op, "name", "") == op_name:
                dtypes.append(str(node.dtype))

        tvm.tirx.stmt_functor.post_order_visit(mod["main"].body, _visit)
        return dtypes

    for target in (cuda_target, ppu_target):
        mod = tvm.IRModule({"main": common_ldg_main.with_attr("target", target)})
        with target, tvm.transform.PassContext(opt_level=3):
            mod = tilelang.transform.LegalizeVectorizedLoop()(mod)
            mod = tilelang.transform.VectorizeLoop(True)(mod)
        assert _call_dtypes(mod, "tl.__ldg") == ["float32"]

    # PPU-owned tl.ppu.__ldcv vectorizes cleanly via shared TVectorizable, and
    # SanitizePPUCachedVectorizedLoops scalarizes unsupported widths (e.g. 12B).
    @T.prim_func
    def ppu_ldcv_valid(X: T.Tensor((128,), "float32"), Y: T.Tensor((128,), "float32")):
        for i in T.serial(32):
            for v in T.vectorized(4):
                Y[i * 4 + v] = tl_ppu.__ldcv(X[i * 4 + v])

    mod_valid = tvm.IRModule({"main": ppu_ldcv_valid.with_attr("target", ppu_target)})
    with ppu_target, tvm.transform.PassContext(opt_level=3):
        mod_valid = tilelang.ppu.transform.SanitizePPUCachedVectorizedLoops()(mod_valid)
        mod_valid = tilelang.transform.VectorizeLoop(True)(mod_valid)
    assert _call_dtypes(mod_valid, "tl.ppu.__ldcv") == ["float32x4"]

    @T.prim_func
    def ppu_ldcv_unsupported_12b(X: T.Tensor((12,), "float32"), Y: T.Tensor((12,), "float32")):
        for i in T.serial(4):
            for v in T.vectorized(3):
                Y[i * 3 + v] = tl_ppu.__ldcv(X[i * 3 + v])

    mod_12b = tvm.IRModule({"main": ppu_ldcv_unsupported_12b.with_attr("target", ppu_target)})
    with ppu_target, tvm.transform.PassContext(opt_level=3):
        mod_12b = tilelang.ppu.transform.SanitizePPUCachedVectorizedLoops()(mod_12b)
        mod_12b = tilelang.transform.VectorizeLoop(True)(mod_12b)
    assert _call_dtypes(mod_12b, "tl.ppu.__ldcv") == ["float32"]

    # Common LegalizeSafeMemoryAccess has no PPU cached-store special case;
    # PPU-specific tail legalization lives exclusively in tilelang.ppu.transform.LegalizePPUCachedMemory.
    @T.prim_func
    def store_tail_main(X: T.Tensor((304,), "float32"), Y: T.Tensor((301,), "float32")):
        for i in T.serial(76):
            v = tl_ppu.__ldcv(X[i * 4 : i * 4 + 4])
            tl_ppu.__stwt(Y[i * 4 : i * 4 + 4], v)

    def _stwt_arities(mod):
        arities = set()

        def _visit(node):
            if isinstance(node, tvm.tirx.Call) and getattr(node.op, "name", "") == "tl.ppu.__stwt":
                arities.add(len(node.args))

        tvm.tirx.stmt_functor.post_order_visit(mod["main"].body, _visit)
        return arities

    mod_common = tvm.IRModule({"main": store_tail_main.with_attr("target", ppu_target)})
    with ppu_target, tvm.transform.PassContext(opt_level=3):
        mod_common = tilelang.transform.LegalizeSafeMemoryAccess()(mod_common)
    assert _stwt_arities(mod_common) == {2}

    with ppu_target, tvm.transform.PassContext(opt_level=3):
        mod_ppu = tilelang.ppu.transform.LegalizePPUCachedMemory()(mod_common)
    assert _stwt_arities(mod_ppu) == {2, 5}


def test_cp_async_cg_rejects_non_16b_transfer():
    @T.prim_func
    def bad_cg_8b(A: T.Tensor((16, 4), "float16"), B: T.Tensor((16, 4), "float16")):
        with T.Kernel(1, threads=32):
            s = T.alloc_shared((16, 4), "float16")
            tl_ppu.async_copy(A, s, load_cache_policy="cg")
            T.ptx_wait_group(0)
            T.copy(s, B)

    with pytest.raises(Exception, match='load_cache_policy="cg" requires 16-byte transfers'):
        _lower_source(bad_cg_8b)


def test_cached_load_preserved_when_lower_ldgstg_enabled(sdk_tools, tmp_path):
    @T.prim_func
    def main(X: T.Tensor((256,), "bfloat16"), Y: T.Tensor((256,), "bfloat16")):
        with T.Kernel(1, threads=32):
            for i in T.Parallel(256):
                Y[i] = tl_ppu.__ldcv(X[i]) + tl_ppu.__ldg(X[i])

    src = _lower_source(main, {"tl.enable_lower_ldgstg": True})
    assert "tl::load_global_cached<tl::LoadCachePolicy::kCV>" in src
    assert "tl::load_global_cached<tl::LoadCachePolicy::kCR>" in src
    assert "tl::load_global_cached<tl::LoadCachePolicy::kCV>(&(tl::load_global_" not in src
    _, sass = _assemble(src, tmp_path, sdk_tools)
    assert any("vmem.ld.b32x4.kp3" in line for line in sass.splitlines())
    assert any("vmem.ld.b32x4.kp1" in line for line in sass.splitlines())


def test_lower_ldgstg_preserves_if_guard_for_cached_load():
    @T.prim_func
    def guarded_cached_load(X: T.Tensor((301,), "float32"), Y: T.Tensor((301,), "float32")):
        with T.Kernel(T.ceildiv(301, 32), threads=32) as bx:
            tx = T.get_thread_binding(0)
            idx = bx * 32 + tx
            if idx < 301:
                Y[idx] = tl_ppu.__ldcv(X[idx])

    src = _lower_source(
        guarded_cached_load,
        {
            "tl.enable_lower_ldgstg_predicated": True,
            "tl.disable_safe_memory_legalize": True,
        },
    )
    assert "tl::load_global_cached<tl::LoadCachePolicy::kCV>" in src
    assert "store_global_32_conditional" not in src
    assert "if (" in src


def test_scalar_copy_with_cache_policy_and_scalar_async_rejected():
    @T.prim_func
    def scalar_cached(A: T.Tensor((32,), "float32"), B: T.Tensor((32,), "float32")):
        with T.Kernel(1, threads=32):
            tx = T.get_thread_binding(0)
            tl_ppu.copy(A[tx], B[tx], load_cache_policy="cv", store_cache_policy="wt")

    src = _lower_source(scalar_cached)
    assert "tl::load_global_cached<tl::LoadCachePolicy::kCV>" in src
    assert "tl::store_global_cached<tl::StoreCachePolicy::kWT" in src
    assert "threadIdx.x == 0" not in src

    @T.prim_func
    def scalar_disable_tma(A: T.Tensor((32,), "float32"), B: T.Tensor((32,), "float32")):
        with T.Kernel(1, threads=32):
            tx = T.get_thread_binding(0)
            T.copy(A[tx], B[tx], disable_tma=True)

    src_tma = _lower_source(scalar_disable_tma)
    assert "threadIdx.x == 0" not in src_tma

    # Scalar async_copy with a cache policy must be rejected rather than silently
    # lowering to a synchronous cached load.
    with pytest.raises(ValueError, match="does not support scalar BufferLoad->BufferLoad copies with cache policies"):

        @T.prim_func
        def bad_scalar_async(A: T.Tensor((32,), "float32"), B: T.Tensor((32,), "float32")):
            with T.Kernel(1, threads=32):
                tx = T.get_thread_binding(0)
                tl_ppu.async_copy(A[tx], B[tx], load_cache_policy="cg")

        _ = bad_scalar_async

    # Unannotated scalar T.async_copy preserves legacy behavior.
    @T.prim_func
    def legacy_scalar_async(A: T.Tensor((32,), "float32"), B: T.Tensor((32,), "float32")):
        with T.Kernel(1, threads=32):
            tx = T.get_thread_binding(0)
            T.async_copy(A[tx], B[tx])

    src_legacy = _lower_source(legacy_scalar_async)
    assert "threadIdx.x == 0" not in src_legacy


def test_cached_load_store_reject_sub_byte_and_bool():
    for bad_dtype in ("int4", "uint4", "float4_e2m1fn", "bool"):
        with pytest.raises(ValueError, match="byte-addressable non-bool dtype"):

            @T.prim_func
            def bad_load(X: T.Tensor((32,), bad_dtype), Y: T.Tensor((32,), "float32")):
                with T.Kernel(1, threads=32):
                    tx = T.get_thread_binding(0)
                    _ = tl_ppu.__ldcv(X[tx])

            _ = bad_load

        with pytest.raises(ValueError, match="byte-addressable non-bool dtype"):

            @T.prim_func
            def bad_load_slice(X: T.Tensor((32,), bad_dtype), Y: T.Tensor((32,), "float32")):
                with T.Kernel(1, threads=32):
                    _ = tl_ppu.__ldcv(X[0:8])

            _ = bad_load_slice

        with pytest.raises(ValueError, match="byte-addressable non-bool dtype"):

            @T.prim_func
            def bad_store(Y: T.Tensor((32,), bad_dtype)):
                with T.Kernel(1, threads=32):
                    tx = T.get_thread_binding(0)
                    tl_ppu.__stwt(Y[tx], 0)

            _ = bad_store


def test_cached_store_nonzero_elem_offset_view_codegen():
    @T.prim_func
    def offset_view_kernel(X: T.Tensor((96,), "float32"), Y: T.Tensor((96,), "float32")):
        X_view = T.decl_buffer((64,), "float32", data=X.data, elem_offset=32)
        Y_view = T.decl_buffer((64,), "float32", data=Y.data, elem_offset=32)
        with T.Kernel(1, threads=16):
            tx = T.get_thread_binding(0)
            v = tl_ppu.__ldcv(X_view[tx * 4 : tx * 4 + 4])
            tl_ppu.__stwt(Y_view[tx * 4 : tx * 4 + 4], v)

    src = _lower_source(offset_view_kernel)
    assert "32" in src
    assert "tl::load_global_cached<tl::LoadCachePolicy::kCV>" in src
    assert "tl::store_global_cached<tl::StoreCachePolicy::kWT" in src


def test_cached_load_store_region_validation_and_strides():
    with pytest.raises(ValueError, match="single unit-stride axis"):

        @T.prim_func
        def bad_2d_load(X: T.Tensor((2, 8), "float32"), Y: T.Tensor((4,), "float32")):
            with T.Kernel(1, threads=32):
                Y[0:4] = tl_ppu.__ldcv(X[0:2, 0:2])

        _ = bad_2d_load

    with pytest.raises(ValueError, match="single unit-stride axis"):

        @T.prim_func
        def bad_2d_store(X: T.Tensor((4,), "float32"), Y: T.Tensor((2, 8), "float32")):
            with T.Kernel(1, threads=32):
                v = tl_ppu.__ldcv(X[0:4])
                tl_ppu.__stwt(Y[0:2, 0:2], v)

        _ = bad_2d_store

    with pytest.raises(ValueError, match="does not match value size"):

        @T.prim_func
        def bad_store_size(X: T.Tensor((4,), "float32"), Y: T.Tensor((8,), "float32")):
            with T.Kernel(1, threads=32):
                v = tl_ppu.__ldcv(X[0:4])
                tl_ppu.__stwt(Y[0:2], v)

        _ = bad_store_size

    with pytest.raises(ValueError, match="unit physical stride"):

        @T.prim_func
        def bad_strided_load(
            X: T.StridedTensor((4, 8), (16, 2), "float32"),
            Y: T.Tensor((4,), "float32"),
        ):
            with T.Kernel(1, threads=32):
                Y[0:4] = tl_ppu.__ldcv(X[0, 0:4])

        _ = bad_strided_load

    @T.prim_func
    def strided_row_ok(
        X: T.StridedTensor((4, 8), (16, 1), "float32"),
        Y: T.StridedTensor((4, 8), (16, 1), "float32"),
    ):
        with T.Kernel(1, threads=32):
            v = tl_ppu.__ldcv(X[1, 0:4])
            tl_ppu.__stwt(Y[1, 0:4], v)

    src_strided = _lower_source(strided_row_ok)
    assert "X + 16" in src_strided or "X[16]" in src_strided
    assert "Y + 16" in src_strided or "Y[16]" in src_strided

    @T.prim_func
    def scalar_cast_region_and_buf(X: T.Tensor((4,), "float32"), Y: T.Tensor((8,), "float16")):
        with T.Kernel(1, threads=32):
            tl_ppu.__stwt(Y[0:1], 1.0)
            tl_ppu.__stwt(Y[1:2], X[0])
            tl_ppu.__stwt(Y, 2.0)

    src_cast = _lower_source(scalar_cast_region_and_buf)
    assert "tl::store_global_cached<tl::StoreCachePolicy::kWT, half_t>" in src_cast
    assert "tl::store_global_cached<tl::StoreCachePolicy::kWT, float>" not in src_cast


def test_cached_load_store_tail_safe_memory_codegen(sdk_tools, tmp_path):
    @T.prim_func
    def tail_scalar_and_vec(X: T.Tensor((301,), "float32"), Y: T.Tensor((301,), "float32")):
        with T.Kernel(T.ceildiv(301, 128), threads=32) as bx:
            tx = T.get_thread_binding(0)
            base = bx * 128 + tx * 4
            v = tl_ppu.__ldcv(X[base : base + 4])
            tl_ppu.__stwt(Y[base : base + 4], v)

    src = _lower_source(tail_scalar_and_vec)
    assert "tl::load_global_cached_tail<tl::LoadCachePolicy::kCV" in src
    assert "tl::store_global_cached_tail<tl::StoreCachePolicy::kWT" in src
    _, sass = _assemble(src, tmp_path, sdk_tools)
    assert any("vmem.ld.b32x4.kp3" in line for line in sass.splitlines())
    assert any("vmem.st.b32x4.kp3" in line for line in sass.splitlines())

    @T.prim_func
    def tail_scalar_eval(X: T.Tensor((301,), "float32"), Y: T.Tensor((301,), "float32")):
        with T.Kernel(T.ceildiv(301, 32), threads=32) as bx:
            tx = T.get_thread_binding(0)
            idx = bx * 32 + tx
            tl_ppu.__stwt(Y[idx], tl_ppu.__ldcv(X[idx]))

    src_scalar = _lower_source(tail_scalar_eval)
    assert "< 301" in src_scalar

    @T.prim_func
    def tail_packed_store(X: T.Tensor((152,), "uint32"), Y: T.Tensor((301,), "bfloat16")):
        with T.Kernel(T.ceildiv(301, 256), threads=32) as bx:
            tx = T.get_thread_binding(0)
            x_base = bx * 128 + tx * 4
            y_base = bx * 256 + tx * 8
            packed = tl_ppu.__ldcv(X[x_base : x_base + 4])
            tl_ppu.__stwt(Y[y_base : y_base + 8], packed)

    src_packed = _lower_source(tail_packed_store)
    assert "tl::store_global_cached_tail<tl::StoreCachePolicy::kWT, uint4, bfloat16_t>" in src_packed
    d_packed = tmp_path / "packed_tail"
    d_packed.mkdir()
    _, sass_packed = _assemble(src_packed, d_packed, sdk_tools)
    assert any("vmem.st.b32x4.kp3" in line for line in sass_packed.splitlines())
    assert any("vmem.st.b16.kp3" in line for line in sass_packed.splitlines())

    @T.prim_func
    def tail_raw_global_region_val(X: T.Tensor((301,), "float32"), Y: T.Tensor((301,), "float32")):
        with T.Kernel(T.ceildiv(301, 128), threads=32) as bx:
            tx = T.get_thread_binding(0)
            base = bx * 128 + tx * 4
            tl_ppu.__stwt(Y[base : base + 4], X[base : base + 4])

    src_raw_val = _lower_source(tail_raw_global_region_val)
    assert "tl::load_global_cached_tail<tl::LoadCachePolicy::kCA, float4, float>" in src_raw_val
    assert "tl::store_global_cached_tail<tl::StoreCachePolicy::kWT, float4, float>" in src_raw_val


def test_scalar_packed_int4_rejects_cache_policy():
    @T.prim_func
    def bad_int4_load(A: T.Tensor((32,), "int4"), B: T.Tensor((32,), "int4")):
        with T.Kernel(1, threads=32):
            tx = T.get_thread_binding(0)
            tl_ppu.copy(A[tx], B[tx], load_cache_policy="cv")

    with pytest.raises(Exception, match="not supported for scalar packed int4/uint4"):
        _lower_source(bad_int4_load)

    @T.prim_func
    def bad_int4_store(A: T.Tensor((32,), "int4"), B: T.Tensor((32,), "int4")):
        with T.Kernel(1, threads=32):
            tx = T.get_thread_binding(0)
            tl_ppu.copy(A[tx], B[tx], store_cache_policy="wt")

    with pytest.raises(Exception, match="not supported for scalar packed int4/uint4"):
        _lower_source(bad_int4_store)
