"""Scoped atomic IR and target validation; no accelerator required."""

import pytest

import tilelang
import tilelang.language as common
import tilelang.ppu.language as T
from tilelang.backend.device_codegen import DeviceCodegen
from tilelang.backend.pass_pipeline.pipeline import PassPipeline
from tilelang.testing.ir import collect_calls, collect_nodes
from tvm import IRModule, tirx
from tvm.error import InternalError
from tvm.ir import assert_structural_equal
from tvm.target import Target


_OPERATIONS = ("add", "add_ret", "load", "store")
_PPU_SCOPES = ("block", "system")


def _atomic_call(operation, buffer, index=0, *, dialect=T, **kwargs):
    if operation == "load":
        return dialect.atomic_load(buffer[index], memory_order="acquire", **kwargs)
    if operation == "store":
        return dialect.atomic_store(buffer[index], 1, memory_order="release", **kwargs)
    return dialect.atomic_add(buffer[index], 1, memory_order="release", return_prev=operation == "add_ret", **kwargs)


def _module(buffer, body):
    return IRModule({"main": tirx.PrimFunc([buffer.data], body, buffer_map={buffer.data: buffer})})


@pytest.mark.parametrize("operation", _OPERATIONS)
def test_device_scope_reuses_common_atomic(operation):
    buffer = tirx.decl_buffer((4,), "int32")
    call = _atomic_call(operation, buffer, dialect=common)
    assert call.op.name == f"tl.atomic_{operation}_elem_op"
    assert len(call.args) == (2 if operation == "load" else 3)
    assert call.op.num_inputs == (-1 if operation in ("add", "add_ret") else len(call.args))
    assert_structural_equal(_atomic_call(operation, buffer), call)
    assert_structural_equal(_atomic_call(operation, buffer, scope="device"), call)
    with pytest.raises(TypeError, match="unexpected keyword argument 'scope'"):
        _atomic_call(operation, buffer, dialect=common, scope="block")


@pytest.mark.parametrize("operation", _OPERATIONS)
@pytest.mark.parametrize("scope", _PPU_SCOPES)
def test_ppu_scoped_atomic_uses_private_op(operation, scope):
    buffer = tirx.decl_buffer((4,), "int32")
    call = _atomic_call(operation, buffer, scope=scope)
    common_call = _atomic_call(operation, buffer, dialect=common)
    assert call.op.name == f"tl.ppu_atomic_{operation}_elem_op"
    assert call.dtype == common_call.dtype
    assert len(call.args) == call.op.num_inputs == len(common_call.args) + 1
    for arg, common_arg in zip(call.args[:-1], common_call.args):
        assert_structural_equal(arg, common_arg)
    assert isinstance(call.args[-1], tirx.StringImm)
    assert call.args[-1].value == scope


_NATIVE_BACKENDS = {
    "ppu": ("target.build.tilelang_ppu_without_compile", {"kind": "ppu", "arch": "ppu_15"}),
    "cuda": ("target.build.tilelang_cuda_without_compile", {"kind": "cuda", "arch": "sm_80"}),
    "hip": ("target.build.tilelang_hip_without_compile", {"kind": "hip", "mcpu": "gfx90a"}),
    "cutedsl": ("target.build.tilelang_cutedsl_without_compile", {"kind": "cuda", "arch": "sm_80"}),
    "c": ("target.build.tilelang_c", "c"),
    "metal": ("target.build.tilelang_metal", "metal"),
    "llvm": ("target.build.llvm", "llvm"),
}


def _native_codegen(backend, buffer, call):
    builder_name, target_config = _NATIVE_BACKENDS[backend]
    builder = tilelang.tvm.ffi.get_global_func(builder_name, allow_missing=True)
    if builder is None:
        pytest.skip(f"{backend} codegen is not enabled in this build")
    target = Target(target_config)
    # Native codegen receives a lowered pointer rather than tl.access_ptr.
    if call.args:
        call = tirx.Call(call.dtype, call.op, [tirx.address_of(buffer[0]), *call.args[1:]])
    params = [buffer.data, *[arg for arg in call.args[1:] if isinstance(arg, tirx.Var)]]
    func = tirx.PrimFunc(params, tirx.Evaluate(call), buffer_map={buffer.data: buffer}).with_attr(
        {"global_symbol": "main", "calling_conv": 2, "target": target, "tirx.kernel_launch_params": []}
    )
    with target:
        return builder(IRModule({"main": func}), target)


@pytest.mark.parametrize("scope", ["block", "system"])
@pytest.mark.parametrize("entry", ["pipeline", "codegen", "codegen_without_compile"])
def test_backend_wrappers_delegate_scope_validation(scope, entry):
    buffer = tirx.decl_buffer((4,), "int32")
    mod = _module(buffer, tirx.Evaluate(_atomic_call("add", buffer, scope=scope)))
    target = Target("c")
    visited = []

    def lower(mod, target):
        visited.append((mod, target))
        return mod

    if entry == "pipeline":
        result = PassPipeline("test", lower).lower(mod, target)
    else:
        result = DeviceCodegen("test", lower, lower).lower(mod, target, compile_device=entry == "codegen")
    assert result is mod
    assert len(visited) == 1
    assert visited[0][0] is mod
    assert visited[0][1] is target


@pytest.mark.parametrize("operation", _OPERATIONS)
@pytest.mark.parametrize("scope", _PPU_SCOPES)
@pytest.mark.parametrize("backend", ["cuda", "hip", "cutedsl", "c", "metal", "llvm"])
def test_native_codegen_rejects_ppu_atomic_op(operation, scope, backend):
    buffer = tirx.decl_buffer((4,), "int32", name="data")
    call = _atomic_call(operation, buffer, scope=scope)
    with pytest.raises(InternalError, match=rf"tl\.ppu_atomic_{operation}_elem_op"):
        _native_codegen(backend, buffer, call)


@pytest.mark.parametrize("operation", _OPERATIONS)
@pytest.mark.parametrize("backend", ["ppu", "cuda", "hip", "cutedsl"])
def test_native_codegen_device_scope(operation, backend):
    buffer = tirx.decl_buffer((4,), "int32", name="data")
    call = _atomic_call(operation, buffer, dialect=common)
    source = _native_codegen(backend, buffer, call).inspect_source()
    if backend == "cutedsl":
        expected = "AtomicAdd(" if operation in ("add", "add_ret") else f"Atomic{operation.capitalize()}("
    else:
        expected = f"Atomic{'AddRet' if operation == 'add_ret' else operation.capitalize()}("
    assert expected in source


@pytest.mark.parametrize("return_prev", [False, True])
def test_native_codegen_legacy_atomic_add_without_order(return_prev):
    buffer = tirx.decl_buffer((4,), "int32", name="data")
    call = T.atomic_add(buffer[0], 1, return_prev=return_prev)
    assert len(call.args) == 2
    source = _native_codegen("ppu", buffer, call).inspect_source()
    assert ("AtomicAddRet(" if return_prev else "AtomicAdd(") in source


@pytest.mark.parametrize("operation", _OPERATIONS)
@pytest.mark.parametrize("scope", ["device", "rank", 1, "dynamic"])
def test_raw_ppu_atomic_scope_validation(operation, scope):
    buffer = tirx.decl_buffer((4,), "int32")
    call = _atomic_call(operation, buffer, scope="block")
    value = tirx.Var("scope", "int32") if scope == "dynamic" else scope
    raw = T.call_intrin(call.dtype, call.op, *call.args[:-1], value)
    with pytest.raises(InternalError, match="scope must be a constant string: block or system"):
        _native_codegen("ppu", buffer, raw)


@pytest.mark.parametrize("operation", _OPERATIONS)
@pytest.mark.parametrize("case", ["empty", "too_few", "too_many"])
def test_raw_ppu_atomic_arity_validation(operation, case):
    buffer = tirx.decl_buffer((4,), "int32")
    call = _atomic_call(operation, buffer, scope="system")
    args = [] if case == "empty" else [*call.args, 0] if case == "too_many" else list(call.args[:-1])
    raw = tirx.Call(call.dtype, call.op, args)
    with pytest.raises(InternalError, match=f"expects {len(call.args)} arguments"):
        _native_codegen("ppu", buffer, raw)


@pytest.mark.parametrize("operation", _OPERATIONS)
def test_ppu_codegen_rejects_scope_on_common_atomic_op(operation):
    buffer = tirx.decl_buffer((4,), "int32")
    call = _atomic_call(operation, buffer, dialect=common)
    raw = T.call_intrin(call.dtype, call.op, *call.args, "system")
    with pytest.raises(InternalError, match="expects .* arguments"):
        _native_codegen("ppu", buffer, raw)


@pytest.mark.parametrize("operation", ["add", "add_ret", "load", "store"])
def test_device_scope_preserves_unknown_order_error(operation):
    buffer = tirx.decl_buffer((4,), "int32")
    atomic = getattr(T, f"atomic_{'add' if operation == 'add_ret' else operation}")
    args = [buffer[0]] if operation == "load" else [buffer[0], 1]
    # Upstream validates load/store orders, but atomic_add still indexes the raw order map.
    error, match = (KeyError, None) if operation in ("add", "add_ret") else (ValueError, f"^atomic_{operation} does not support")
    with pytest.raises(error, match=match):
        atomic(*args, memory_order="unknown")


@pytest.mark.parametrize("operation", _OPERATIONS)
@pytest.mark.parametrize("scope", _PPU_SCOPES)
@pytest.mark.parametrize("invariant", [False, True], ids=["indexed", "invariant"])
def test_vectorization_preserves_atomic_scope(operation, scope, invariant):
    buffer = tirx.decl_buffer((4,), "int32")
    index = tirx.Var("i", "int32")
    call = _atomic_call(operation, buffer, 0 if invariant else index, scope=scope)
    loop = tirx.For(index, 0, 4, tirx.ForKind.VECTORIZED, tirx.Evaluate(call))
    mod = tilelang.transform.VectorizeLoop()(_module(buffer, loop))
    body = mod["main"].body
    loops = collect_nodes(body, tirx.For)
    assert len(loops) == 1
    assert loops[0].kind == tirx.ForKind.SERIAL
    assert int(loops[0].extent) == 4
    calls = collect_calls(loops[0].body, op=call.op.name)
    assert len(calls) == 1
    assert calls[0].args[-1].value == scope
    assert int(calls[0].args[-2]) == (2 if operation == "load" else 3)
    pointer_index = calls[0].args[0].args[0].indices[0]
    assert_structural_equal(pointer_index, tirx.IntImm("int32", 0) if invariant else loops[0].loop_var)


@pytest.mark.parametrize("scope", _PPU_SCOPES)
def test_atomic_width_planner_keeps_invariant_call_scalar(scope):
    @T.prim_func
    def kernel(data: T.Tensor((1,), "int32"), out: T.Tensor((4,), "int32")):
        for i in T.vectorized(4):
            out[i] = T.atomic_add(data[0], 1, return_prev=True, scope=scope)

    with Target(_NATIVE_BACKENDS["ppu"][1]):
        mod = tilelang.transform.LegalizeVectorizedLoop()(IRModule.from_expr(kernel))
    loops = collect_nodes(mod["kernel"].body, tirx.For)
    assert len(loops) == 1
    assert loops[0].kind == tirx.ForKind.SERIAL
    assert int(loops[0].extent) == 4
    assert len(collect_calls(loops[0].body, op="tl.ppu_atomic_add_ret_elem_op")) == 1


@pytest.mark.parametrize("operation", _OPERATIONS)
def test_safe_memory_guards_ppu_atomic(operation):
    data = tirx.decl_buffer((4,), "int32", name="data")
    out = tirx.decl_buffer((4,), "int32", name="out")
    index = tirx.Var("i", "int32")
    atomic = _atomic_call(operation, data, index + 2, scope="block")
    returns_value = operation in ("load", "add_ret")
    stmt = tirx.BufferStore(out, atomic, [index]) if returns_value else tirx.Evaluate(atomic)
    loop = tirx.For(index, 0, 4, tirx.ForKind.SERIAL, stmt)
    func = tirx.PrimFunc([data.data, out.data], loop, buffer_map={data.data: data, out.data: out})
    mod = tilelang.transform.LegalizeSafeMemoryAccess()(IRModule({"main": func}))
    body = mod["main"].body
    calls = collect_calls(body, op=atomic.op.name)
    assert len(calls) == 1
    if returns_value:
        guards = collect_calls(body, op="tirx.if_then_else")
        assert any(guard.args[1].same_as(calls[0]) and int(guard.args[2]) == 0 for guard in guards)
    else:
        guards = collect_nodes(body, tirx.IfThenElse)
        assert any(collect_calls(guard.then_case, op=atomic.op.name) for guard in guards)


@pytest.mark.parametrize("read_value", [False, True], ids=["atomic_only", "ordinary_value_read"])
def test_thread_sync_distinguishes_atomic_pointer_from_value(read_value):
    @T.prim_func
    def kernel():
        shared = T.alloc_buffer((1,), "int32", scope="shared")
        tx = T.launch_thread("threadIdx.x", 32)
        T.atomic_add(shared[0], tx, scope="block")
        if read_value:
            T.atomic_add(shared[0], shared[0], scope="block")
        else:
            T.atomic_add(shared[0], 1, scope="block")

    mod = tilelang.transform.LowerAccessPtr()(IRModule({"main": kernel}))
    mod = tilelang.transform.ThreadSync("shared")(mod)
    body = mod["main"].body
    assert len(collect_calls(body, op="tl.ppu_atomic_add_elem_op")) == 2
    assert len(collect_calls(body, op="tirx.tvm_storage_sync")) == int(read_value)


@pytest.mark.parametrize("return_prev", [False, True])
@pytest.mark.parametrize("scope", _PPU_SCOPES)
@pytest.mark.parametrize("dtype", ["int32", "uint32", "int64", "uint64", "float32", "float64"])
def test_scoped_atomic_add_defaults_and_return_value(return_prev, scope, dtype):
    buffer = tirx.decl_buffer((4,), dtype)
    call = T.atomic_add(buffer[0], 1, scope=scope, return_prev=return_prev)
    assert call.op.name == ("tl.ppu_atomic_add_ret_elem_op" if return_prev else "tl.ppu_atomic_add_elem_op")
    assert str(call.dtype) == (dtype if return_prev else "handle")
    assert int(call.args[2]) == 0
    assert call.args[3].value == scope
    source = _native_codegen("ppu", buffer, call).inspect_source()
    assert ("PPUBlockAtomicAdd(" if scope == "block" else "PPUSystemAtomicAdd(") in source


@pytest.mark.parametrize("scope", ["block", "system"])
def test_scoped_atomic_add_rejects_unsupported_arguments(scope):
    buffer = tirx.decl_buffer((4,), "int32")
    with pytest.raises(NotImplementedError, match="only for scalar"):
        T.atomic_add(buffer, 1, scope=scope)
    with pytest.raises(NotImplementedError, match="use_tma"):
        T.atomic_add(buffer[0], 1, scope=scope, use_tma=True)
    with pytest.raises(ValueError, match="memory_order"):
        T.atomic_add(buffer[0], 1, scope=scope, memory_order="invalid")


@pytest.mark.parametrize("dtype", ["int8", "int16", "float16", "bfloat16", "bool"])
def test_block_atomic_add_rejects_subword_types(dtype):
    buffer = tirx.decl_buffer((4,), dtype)
    with pytest.raises(TypeError, match="32/64-bit"):
        T.atomic_add(buffer[0], 1, scope="block")


@pytest.mark.parametrize("scope", ["block", "system"])
def test_scoped_atomic_add_return_value_vectorization(scope):
    buffer = tirx.decl_buffer((4,), "int32")
    index = tirx.Var("i", "int32")
    call = T.atomic_add(buffer[index], 1, memory_order="acq_rel", scope=scope, return_prev=True)
    loop = tirx.For(index, 0, 4, tirx.ForKind.VECTORIZED, tirx.Evaluate(call))
    mod = tilelang.transform.VectorizeLoop()(_module(buffer, loop))
    loops, calls = [], []

    def visit(node):
        if isinstance(node, tirx.For):
            loops.append(node)
        if isinstance(node, tirx.Call) and node.op == call.op:
            calls.append(node)

    tirx.stmt_functor.post_order_visit(mod["main"].body, visit)
    assert len(loops) == len(calls) == 1
    assert loops[0].kind == tirx.ForKind.SERIAL
    assert int(loops[0].extent) == 4
    assert calls[0].args[-1].value == scope
    assert int(calls[0].args[-2]) == 4
    assert calls[0].args[0].args[0].indices[0].same_as(loops[0].loop_var)


@pytest.mark.parametrize("operation", ["add", "add_ret", "load", "store"])
@pytest.mark.parametrize("dtype", ["int8", "uint8", "int16", "uint16", "float16", "bfloat16", "bool"])
def test_system_atomic_rejects_subword_types(operation, dtype):
    buffer = tirx.decl_buffer((4,), dtype)
    with pytest.raises(TypeError, match="does not support dtype"):
        _atomic_call(operation, buffer, scope="system")


@pytest.mark.parametrize("operation", ["add", "add_ret", "load", "store"])
@pytest.mark.parametrize("dtype", ["int32", "uint32", "int64", "uint64", "float32", "float64"])
def test_system_atomic_accepts_supported_types(operation, dtype):
    buffer = tirx.decl_buffer((4,), dtype)
    call = _atomic_call(operation, buffer, scope="system")
    source = _native_codegen("ppu", buffer, call).inspect_source()
    assert "PPUSystemAtomic" in source
    if operation in ("add_ret", "load"):
        assert str(call.dtype) == dtype


@pytest.mark.parametrize("scope", ["block", "system"])
@pytest.mark.parametrize("operation", ["add", "add_ret", "load", "store"])
@pytest.mark.parametrize("memory_order", ["relaxed", "consume", "acquire", "release", "acq_rel", "seq_cst", "invalid", 6])
def test_scoped_atomic_operation_orders(scope, operation, memory_order):
    valid_orders = {
        "add": {"relaxed", "consume", "acquire", "release", "acq_rel", "seq_cst"},
        "add_ret": {"relaxed", "consume", "acquire", "release", "acq_rel", "seq_cst"},
        "load": {"relaxed", "consume", "acquire", "seq_cst"},
        "store": {"relaxed", "release", "seq_cst"},
    }
    buffer = tirx.decl_buffer((1,), "int32")
    atomic = getattr(T, f"atomic_{'add' if operation == 'add_ret' else operation}")
    args = [buffer[0]] if operation == "load" else [buffer[0], 1]
    kwargs = {"return_prev": operation == "add_ret"} if operation in ("add", "add_ret") else {}
    if memory_order in valid_orders[operation]:
        call = atomic(*args, memory_order=memory_order, scope=scope, **kwargs)
        expected_id = ["relaxed", "consume", "acquire", "release", "acq_rel", "seq_cst"].index(memory_order)
        assert int(call.args[-2]) == expected_id
        assert call.args[-1].value == scope
    else:
        with pytest.raises(ValueError, match=f"{scope}-scope atomic_.* does not support memory_order"):
            atomic(*args, memory_order=memory_order, scope=scope, **kwargs)


@pytest.mark.parametrize("operation", ["load", "store"])
@pytest.mark.parametrize("dtype", ["int8", "int16", "float16"])
def test_block_atomic_load_store_preserves_type_acceptance(operation, dtype):
    buffer = tirx.decl_buffer((1,), dtype)
    call = _atomic_call(operation, buffer, scope="block")
    assert call.args[-1].value == "block"
    if operation == "load":
        assert str(call.dtype) == dtype
