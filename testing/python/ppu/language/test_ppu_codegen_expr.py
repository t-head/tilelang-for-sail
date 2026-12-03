import pytest

import tilelang
import tilelang.ppu.language as T
from tilelang import tvm
from tilelang.contrib.hgcc import compile_ppu, have_pdl
from tvm import tirx


PPU_TARGET = tvm.target.Target({"kind": "ppu", "arch": "ppu_15"})


def _build_expr_source(expr, params, target=PPU_TARGET):
    build = tvm.get_global_func("target.build.tilelang_ppu_without_compile", allow_missing=True)
    if build is None:
        pytest.skip("TileLang was built without the PPU code generator")
    func = tirx.PrimFunc(params, tirx.Evaluate(expr))
    func = func.with_attr("global_symbol", "ppu_codegen_expr")
    func = func.with_attr("calling_conv", tvm.ir.CallingConv.DEVICE_KERNEL_LAUNCH)
    return build(tvm.IRModule({"main": func}), target).inspect_source()


def _kernel_body(source):
    return source[source.rindex("__global__") :]


@pytest.mark.parametrize("arch", ["ppu_10", "ppu_15"])
def test_ppu_pdl_capability(arch):
    target = tvm.target.Target({"kind": "ppu", "arch": arch})
    assert not have_pdl(target)


@pytest.mark.parametrize(
    ("pdl_op", "expected"),
    [
        ("pdl_trigger", "hggcTriggerProgrammaticLaunchCompletion"),
        ("pdl_sync", "hggcGridDependencySynchronize"),
    ],
)
def test_ppu_pdl_codegen_follows_have_pdl(pdl_op, expected, monkeypatch):
    with pytest.raises(ValueError, match="PDL is not supported on PPU backend"):
        _build_expr_source(getattr(T, pdl_op)(), [])

    monkeypatch.setattr("tilelang.ppu.backend.hgcc._PPU_PDL_SUPPORTED_ARCHS", frozenset({15}))
    assert expected in _build_expr_source(getattr(T, pdl_op)(), [])


def test_ppu_clamp_survives_lowering():
    # tl.clamp keeps no ppu.FLowerIntrinsic registration: like the CUDA
    # backend, the op survives LowerIntrin and the PPU codegen emits the
    # NaN-propagating tl::clamp / tl::clamp2 calls.
    value = T.Var("value", "float32x4")
    func = tirx.PrimFunc([value], tirx.Evaluate(T.clamp(value, -1.0, 1.0)))
    func = func.with_attr("target", PPU_TARGET)
    lowered = tilelang.transform.LowerIntrin()(tvm.IRModule({"main": func}))

    calls = []
    tirx.stmt_functor.post_order_visit(
        lowered["main"].body,
        lambda node: calls.append(node) if isinstance(node, tirx.Call) else None,
    )
    clamp_op = tirx.op.Op.get("tl.clamp")
    isnan_op = tirx.op.Op.get("tirx.isnan")
    assert any(call.op.same_as(clamp_op) for call in calls)
    assert not any(call.op.same_as(isnan_op) for call in calls)


def test_ppu_python_assert_uses_device_helper():
    if tvm.get_global_func("target.build.tilelang_ppu_without_compile", allow_missing=True) is None:
        pytest.skip("TileLang was built without the PPU code generator")

    @T.prim_func
    def main(A: T.Tensor((32,), "float32"), B: T.Tensor((32,), "float32")):
        with T.Kernel(1, threads=32):
            tid = T.get_thread_binding()
            assert tid < 32, 'bad "thread"'
            B[tid] = A[tid]

    with PPU_TARGET:
        source = tilelang.lower(main, target=PPU_TARGET, enable_device_compile=False).kernel_source
    body = _kernel_body(source)
    assert "device_assert_with_msg" in body
    assert 'bad \\"thread\\"' in body
    assert "TVMFFIErrorSetRaisedFromCStrParts" not in body
    assert "return -1" not in body


@pytest.mark.parametrize(
    ("dtype", "expected", "count"),
    [("bool", "!", 1), ("boolx4", "!bool(", 4), ("int32x4", "^", 4)],
)
def test_ppu_bitwise_not_codegen(dtype, expected, count):
    value = tirx.Var("value", dtype)
    body = _kernel_body(_build_expr_source(~value, [value]))
    assert body.count(expected) >= count
    assert "~value" not in body


@pytest.mark.parametrize("dtype", ["int4", "uint4"])
@pytest.mark.parametrize(
    ("lanes", "carrier"),
    [(4, "int16_t)"), (8, "int)"), (16, "int2"), (32, "int4")],
)
def test_ppu_nonconstant_int4_broadcast(dtype, lanes, carrier):
    value = tirx.Var("value", "int32")
    scalar = tirx.Cast(dtype, value)
    body = _kernel_body(_build_expr_source(tirx.Broadcast(scalar, lanes), [value]))
    if dtype == "uint4":
        carrier = "u" + carrier
    if lanes >= 16:
        assert f"tl::broadcast<{carrier}>(" in body
    else:
        assert carrier in body
    assert "static_cast<unsigned int>" in body
    assert "make_int16_t" not in body


@pytest.mark.parametrize(
    ("dtype", "carrier"),
    [("int8", "longlong4"), ("uint8", "ulonglong4")],
)
def test_ppu_int8x32_broadcast_compiles(dtype, carrier):
    value = tirx.Var("value", dtype)
    source = _build_expr_source(tirx.Broadcast(value, 32), [value])
    assert f"tl::broadcast<{carrier}>(" in source
    assert f"make_{carrier}(" not in source
    with PPU_TARGET:
        compile_ppu(source, target=PPU_TARGET)


@pytest.mark.parametrize(
    ("dtype", "lanes", "expected"),
    [
        ("float8_e4m3", 32, "tl::broadcast<fp8_e4_32_t>"),
        ("float8_e5m2", 32, "tl::broadcast<fp8_e5_32_t>"),
        ("float8_e8m0fnu", 32, "tl::broadcast<fp8_e8_32_t>"),
        ("float4_e2m1fn", 64, "tl::broadcast<fp4_e2_64_t>(tl::make_fp4_vec<fp4_e2_2_t>"),
    ],
)
def test_ppu_narrow_broadcast_compiles(dtype, lanes, expected):
    value = tirx.Var("value", dtype)
    source = _build_expr_source(tirx.Broadcast(value, lanes), [value])
    assert expected in source
    with PPU_TARGET:
        compile_ppu(source, target=PPU_TARGET)


@pytest.mark.parametrize(
    ("lanes", "expected"),
    [(1, "__tl_cvt_e2m1_to_e4m3"), (2, "__tl_cvt_e2m1x2_to_e4m3x2"), (4, "__tl_cvt_e2m1x4_to_e4m3x4")],
)
def test_ppu_fp4_to_fp8_cast_compiles(lanes, expected):
    suffix = "" if lanes == 1 else f"x{lanes}"
    value = tirx.Var("value", f"float4_e2m1fn{suffix}")
    source = _build_expr_source(tirx.Cast(f"float8_e4m3{suffix}", value), [value])
    assert f"{expected}(" in source
    with PPU_TARGET:
        compile_ppu(source, target=PPU_TARGET)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize(
    ("operation", "expected"),
    [("add", "add2"), ("sub", "sub2"), ("mul", "mul2"), ("fma", "fma2")],
)
def test_ppu_f16x2_binary_ops_use_packed_helpers(dtype, operation, expected):
    value = tirx.Var("value", f"{dtype}x2")
    expr = {
        "add": value + value,
        "sub": value - value,
        "mul": value * value,
        "fma": value * value + value,
    }[operation]
    source = _build_expr_source(expr, [value])
    assert f"tl::{expected}(" in _kernel_body(source)
    with PPU_TARGET:
        compile_ppu(source, target=PPU_TARGET)


@pytest.mark.parametrize(
    ("operation", "packed"),
    [("add", "add2"), ("sub", "sub2"), ("mul", "mul2"), ("fma", "fma2")],
)
@pytest.mark.parametrize(("arch", "uses_packed"), [("ppu_15", True), ("ppu_10", False)])
def test_ppu_f32x2_binary_ops_use_packed_helpers_only_on_ppu0015(arch, uses_packed, operation, packed):
    value = tirx.Var("value", "float32x2")
    expr = {
        "add": value + value,
        "sub": value - value,
        "mul": value * value,
        "fma": value * value + value,
    }[operation]
    target = tvm.target.Target({"kind": "ppu", "arch": arch})
    source = _build_expr_source(expr, [value], target)
    assert (f"tl::{packed}(" in _kernel_body(source)) is uses_packed
