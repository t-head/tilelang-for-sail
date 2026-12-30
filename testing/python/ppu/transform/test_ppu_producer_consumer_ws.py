"""Source-only IR tests for automatic PPU producer/consumer specialization."""

import pytest

import tilelang
import tilelang.ppu._ffi_api as ppu_ffi
import tilelang.ppu.language as T
from tilelang import tvm
from tilelang.layout import Layout
from tilelang.testing.ir import assert_call_count, collect_calls, collect_nodes
from tvm import tirx


PPU_TARGET = tvm.target.Target({"kind": "ppu", "arch": "ppu_15"})
THREADS = 128
STAGES = 2


def _matmul(
    prefer_a=None,
    prefer_b=None,
    *,
    manual=False,
    raw_barrier=False,
    pipeline_loops=1,
    conditional_consumer=False,
    nested_pipeline_body=False,
    persistent=False,
    touch_destination_before=False,
    threads=THREADS,
    alias_mode=None,
    producer_pattern=None,
    invalid_layout=False,
    num_stages=STAGES,
):
    @T.prim_func
    def main(
        A: T.Tensor((256, 256), T.float16),
        B: T.Tensor((256, 256), T.float16),
        C: T.Tensor((256, 256), T.float32),
        offsets: T.Tensor((256,), T.int32),
    ):
        with T.Kernel(4, 4, threads=threads) as (bx, by):
            tx = T.get_thread_binding()
            A_shared = T.alloc_shared((64, 64), T.float16)
            B_shared = T.alloc_shared((64, 64), T.float16)
            C_local = T.alloc_fragment((64, 64), T.float32)
            if alias_mode is not None:
                A_alias = T.decl_buffer((64, 64), T.float16, data=A_shared.data, scope="shared")
            if invalid_layout:
                T.annotate_layout({A_shared: Layout((64,), lambda i: i)})
            if touch_destination_before:
                T.clear(A_shared)
            T.clear(C_local)
            if manual:
                with T.ws(0, 1):
                    for ko in T.Pipelined(4, num_stages=num_stages):
                        T.copy(A[by * 64, ko * 64], A_shared, prefer_instruction=prefer_a)
                        T.copy(B[ko * 64, bx * 64], B_shared, prefer_instruction=prefer_b)
                        T.gemm(A_shared, B_shared, C_local)
            elif persistent:
                for _ in T.serial(2):
                    for ko in T.Pipelined(4, num_stages=num_stages):
                        T.copy(A[by * 64, ko * 64], A_shared, prefer_instruction=prefer_a)
                        T.copy(B[ko * 64, bx * 64], B_shared, prefer_instruction=prefer_b)
                        T.gemm(A_shared, B_shared, C_local)
            elif nested_pipeline_body:
                for ko in T.Pipelined(4, num_stages=num_stages):
                    for _ in T.serial(1):
                        T.copy(A[by * 64, ko * 64], A_shared, prefer_instruction=prefer_a)
                        T.copy(B[ko * 64, bx * 64], B_shared, prefer_instruction=prefer_b)
                        T.gemm(A_shared, B_shared, C_local)
            else:
                for ko in T.Pipelined(4, num_stages=num_stages):
                    if alias_mode == "producer":
                        T.copy(A[by * 64, ko * 64], A_alias, prefer_instruction=prefer_a)
                    elif producer_pattern == "thread_index":
                        T.copy(
                            A[tx // 64, ko * 64],
                            A_shared,
                            prefer_instruction=prefer_a,
                        )
                    elif producer_pattern == "source_address":
                        T.copy(
                            A[offsets[ko], ko * 64],
                            A_shared,
                            prefer_instruction=prefer_a,
                        )
                    elif producer_pattern == "destination_address":
                        T.copy(
                            A[by * 64, ko * 64],
                            A_shared[offsets[ko], 0],
                            prefer_instruction=prefer_a,
                        )
                    else:
                        T.copy(A[by * 64, ko * 64], A_shared, prefer_instruction=prefer_a)
                    if producer_pattern == "pcp":
                        T.clear(C_local)
                    if producer_pattern == "duplicate":
                        T.copy(B[ko * 64, bx * 64], A_shared, prefer_instruction=prefer_b)
                    else:
                        T.copy(B[ko * 64, bx * 64], B_shared, prefer_instruction=prefer_b)
                    if alias_mode == "consumer":
                        T.gemm(A_alias, B_shared, C_local)
                    elif conditional_consumer:
                        if ko >= 0:
                            T.gemm(A_shared, B_shared, C_local)
                    else:
                        T.gemm(A_shared, B_shared, C_local)
                if pipeline_loops == 2:
                    for ko in T.Pipelined(4, num_stages=num_stages):
                        T.copy(A[by * 64, ko * 64], A_shared, prefer_instruction=prefer_a)
                        T.copy(B[ko * 64, bx * 64], B_shared, prefer_instruction=prefer_b)
                        T.gemm(A_shared, B_shared, C_local)
            T.copy(C_local, C[by * 64, bx * 64])
            C[0, tx] = 0.0
            if raw_barrier:
                barrier = T.alloc_barrier(THREADS)
                T.mbarrier_wait_parity(barrier, 0)

    return main


def _copy_pipeline(
    dtype="float16",
    width=64,
    consumer_kind="tile_copy",
    num_stages=STAGES,
    threads=THREADS,
    prefer=None,
    coalesced_width=None,
):
    @T.prim_func
    def main(A: T.Tensor((3, width), dtype), B: T.Tensor((3, width), dtype)):
        with T.Kernel(1, threads=threads):
            shared = T.alloc_shared((width,), dtype)
            for k in T.Pipelined(3, num_stages=num_stages):
                if coalesced_width is None:
                    T.copy(A[k, :], shared, prefer_instruction=prefer)
                else:
                    T.copy(
                        A[k, :],
                        shared,
                        prefer_instruction=prefer,
                        coalesced_width=coalesced_width,
                    )
                if consumer_kind == "tile_copy":
                    T.copy(shared, B[k, :])
                elif consumer_kind == "Parallel":
                    for i in T.Parallel(width):
                        B[k, i] = shared[i]
                elif consumer_kind == "serial":
                    for i in T.serial(width):
                        B[k, i] = shared[i]
                else:
                    for i in T.unroll(width):
                        B[k, i] = shared[i]

    return main


def _source_pointer(buffer, pointer_kind):
    if pointer_kind == "data":
        return buffer.data
    if pointer_kind == "access_ptr":
        return buffer.access_ptr("w")
    return T.address_of(buffer[0, 0])


def _warp_query_pipeline(warp_query, location):
    @T.prim_func
    def main(
        A: T.Tensor((3, 64), T.float16),
        B: T.Tensor((3, 64), T.float16),
        Flag: T.Tensor((1,), T.int32),
    ):
        with T.Kernel(1, threads=THREADS):
            shared = T.alloc_shared((64,), T.float16)
            if location == "prelude" and warp_query() == 0:
                Flag[0] = 7
            for k in T.Pipelined(3, num_stages=STAGES):
                T.copy(A[k, :], shared)
                T.copy(shared, B[k, :])
                if location == "loop":
                    for _ in T.serial(1):
                        if warp_query() == 0:
                            Flag[0] = 7
            if location == "postlude" and warp_query() == 0:
                Flag[0] = 7

    return main


def _repeated_read_pipeline():
    @T.prim_func
    def main(
        A: T.Tensor((3, 64), T.float16),
        B: T.Tensor((3, 64), T.float16),
        C: T.Tensor((3, 64), T.float16),
        D: T.Tensor((3, 64), T.float16),
        E: T.Tensor((3, 64), T.float16),
    ):
        with T.Kernel(1, threads=THREADS):
            A_shared = T.alloc_shared((64,), T.float16)
            B_shared = T.alloc_shared((64,), T.float16)
            for k in T.Pipelined(3, num_stages=STAGES):
                T.copy(A[k, :], A_shared)
                T.copy(B[k, :], B_shared)
                T.copy(A_shared, C[k, :])
                T.copy(B_shared, D[k, :])
                T.copy(A_shared, E[k, :])

    return main


def _materialize(func, target=PPU_TARGET):
    mod = tvm.IRModule.from_expr(func.with_attr("global_symbol", "main"))
    mod = tvm.tirx.transform.BindTarget(target)(mod)
    return tilelang.transform.MaterializeKernelLaunch()(mod)


def _apply(func, config=None, target=PPU_TARGET):
    original_mod = _materialize(func, target)
    with tvm.transform.PassContext(config=config or {}):
        transformed_mod = ppu_ffi.ProducerConsumerWarpSpecialized()(original_mod)
    return original_mod["main"], transformed_mod["main"]


def _buffer(func, name):
    buffers = [buffer for block in collect_nodes(func, tirx.SBlock) for buffer in block.alloc_buffers if buffer.name == name]
    assert len(buffers) == 1, f"expected one {name}, got {len(buffers)}"
    return buffers[0]


def _single_loop(stmt):
    loops = collect_nodes(stmt, tirx.For)
    assert len(loops) == 1
    return loops[0]


def _split(func, producer_threads=THREADS, consumer_threads=THREADS):
    scopes = [node for node in collect_nodes(func, tirx.AttrStmt) if node.attr_key == "kWarpSpecializationScope"]
    assert len(scopes) == 1
    assert [int(value) for value in scopes[0].node] == [producer_threads, consumer_threads]
    split = scopes[0].body
    assert isinstance(split, tirx.IfThenElse)
    return split.then_case, split.else_case


def _seq_calls(loop):
    assert isinstance(loop.body, tirx.SeqStmt)
    return [stmt.value for stmt in loop.body if isinstance(stmt, tirx.Evaluate)]


def _op_names(loop):
    return [call.op.name for call in _seq_calls(loop)]


def _barrier_index(call):
    assert isinstance(call.args[0], tirx.BufferLoad)
    return call.args[0].indices[0]


def _assert_common_ws(func, producer_threads=THREADS, consumer_threads=THREADS):
    total_threads = producer_threads + consumer_threads
    assert int(func.attrs["tl.ppu_ws_applied"]) == 1
    thread_extents = [
        node
        for node in collect_nodes(func, tirx.AttrStmt)
        if node.attr_key == "thread_extent" and isinstance(node.node, tirx.IterVar) and node.node.thread_tag == "threadIdx.x"
    ]
    assert len(thread_extents) == 1
    assert int(thread_extents[0].value) == total_threads
    assert int(thread_extents[0].node.dom.extent) == total_threads

    for name in ("A_shared", "B_shared"):
        buffer = _buffer(func, name)
        assert int(buffer.shape[0]) == STAGES

    barriers = _buffer(func, "mbarrier")
    assert barriers.scope() == "shared.barrier"
    assert [int(extent) for extent in barriers.shape] == [2 * STAGES]
    initializers = [
        block.annotations["barrier_init"][barriers.data]
        for block in collect_nodes(func, tirx.SBlock)
        if "barrier_init" in block.annotations and barriers.data in block.annotations["barrier_init"]
    ]
    assert len(initializers) == 1
    assert [int(value) for value in initializers[0]] == [producer_threads] * STAGES + [consumer_threads] * STAGES

    producer, consumer = _split(func, producer_threads, consumer_threads)
    producer_loop = _single_loop(producer)
    consumer_loop = _single_loop(consumer)
    assert "num_stages" not in producer_loop.annotations
    assert "num_stages" not in consumer_loop.annotations

    stage = producer_loop.loop_var % STAGES
    parity = (producer_loop.loop_var // STAGES) % 2
    producer_wait = collect_calls(producer_loop, op="tl.mbarrier_wait_parity")
    consumer_wait = collect_calls(consumer_loop, op="tl.mbarrier_wait_parity")
    assert len(producer_wait) == len(consumer_wait) == 1
    tvm.ir.assert_structural_equal(_barrier_index(producer_wait[0]), STAGES + stage)
    tvm.ir.assert_structural_equal(producer_wait[0].args[1], parity ^ 1)
    tvm.ir.assert_structural_equal(_barrier_index(consumer_wait[0]), stage)
    tvm.ir.assert_structural_equal(consumer_wait[0].args[1], parity)

    consumer_tx_subtractions = [
        node for node in collect_nodes(consumer, tirx.Sub) if isinstance(node.b, tirx.IntImm) and int(node.b.value) == producer_threads
    ]
    assert consumer_tx_subtractions
    assert not collect_calls(producer, op="tl.tileop.gemm")
    assert_call_count(consumer_loop, op="tl.tileop.gemm", count=1)
    c_local = _buffer(func, "C_local")
    assert all(not load.buffer.data.same_as(c_local.data) for load in collect_nodes(producer, tirx.BufferLoad))
    assert not collect_nodes(producer, tirx.BufferStore)

    script = func.script()
    assert "mvb_stage_index" not in script
    assert "setmaxnreg" not in script
    assert "expect_tx" not in script
    assert "tma" not in script.lower()
    return producer_loop, consumer_loop


def _assert_producer_copies(producer, kind, automatic):
    copies = collect_calls(producer, op="tl.tileop.copy")
    assert len(copies) == 2
    for copy in copies:
        if automatic:
            assert "prefer_instruction" not in copy.annotations
        else:
            assert copy.annotations["prefer_instruction"].value == kind
        assert int(copy.annotations["no_implicit_async_commit_wait"]) == 1
        if kind == "cp_async":
            assert int(copy.annotations["tl.ppu_ws_require_async"]) == 1
            assert "tl.ppu_ws_aiu_fallback_commit" not in copy.annotations
        else:
            assert "tl.ppu_ws_require_async" not in copy.annotations
            if automatic:
                assert int(copy.annotations["tl.ppu_ws_aiu_fallback_commit"]) == 1
            else:
                assert "tl.ppu_ws_aiu_fallback_commit" not in copy.annotations


def _assert_consumer_release(consumer):
    assert _op_names(consumer) == [
        "tl.mbarrier_wait_parity",
        "tl.tileop.gemm",
        "tirx.ptx_arrive_barrier",
    ]
    release = collect_calls(consumer, op="tirx.ptx_arrive_barrier")[0]
    tvm.ir.assert_structural_equal(_barrier_index(release), STAGES + consumer.loop_var % STAGES)


def _assert_cp_async(func, producer_threads=THREADS, consumer_threads=THREADS, automatic=True):
    producer, consumer = _assert_common_ws(func, producer_threads, consumer_threads)
    _assert_producer_copies(producer, "cp_async", automatic)
    assert _op_names(producer) == [
        "tl.mbarrier_wait_parity",
        "tl.tileop.copy",
        "tl.tileop.copy",
        "tirx.ptx_commit_group",
        "tl.ptx_cp_async_barrier_noinc",
    ]
    _assert_consumer_release(consumer)
    assert_call_count(producer, op="tirx.ptx_arrive_barrier", count=0)
    arrive = collect_calls(producer, op="tl.ptx_cp_async_barrier_noinc")[0]
    tvm.ir.assert_structural_equal(_barrier_index(arrive), producer.loop_var % STAGES)


def _assert_aiu(func, producer_threads=THREADS, consumer_threads=THREADS, automatic=True):
    producer, consumer = _assert_common_ws(func, producer_threads, consumer_threads)
    _assert_producer_copies(producer, "aiu", automatic)
    assert _op_names(producer) == [
        "tl.mbarrier_wait_parity",
        "tl.tileop.copy",
        "tl.tileop.copy",
        "tl.ptx_cp_async_barrier_noinc",
    ]
    _assert_consumer_release(consumer)
    assert_call_count(producer, op="tirx.ptx_commit_group", count=0)
    assert_call_count(producer, op="tirx.ptx_arrive_barrier", count=0)
    assert_call_count(producer, op="tirx.ptx_wait_group", count=0)
    full_arrive = collect_calls(producer, op="tl.ptx_cp_async_barrier_noinc")[0]
    tvm.ir.assert_structural_equal(_barrier_index(full_arrive), producer.loop_var % STAGES)


def _assert_fallback(original, transformed, expected_pipelines=1):
    tvm.ir.assert_structural_equal(transformed, original)
    pipelines = [loop for loop in collect_nodes(original, tirx.For) if "num_stages" in loop.annotations]
    assert len(pipelines) == expected_pipelines
    assert "tl.ppu_ws_applied" not in transformed.attrs


def test_automatic_subbyte_pipeline_falls_back_transactionally():
    dtype = "float4_e2m1fn"

    @T.prim_func
    def main(
        A: T.Tensor((3, 16, 1024), dtype),
        B: T.Tensor((3, 16, 512), dtype),
    ):
        with T.Kernel(1, threads=THREADS):
            shared = T.alloc_shared((16, 512), dtype)
            for k in T.Pipelined(3, num_stages=STAGES):
                T.copy(A[k, :, 512:], shared)
                T.copy(shared, B[k, :, :])

    original, transformed = _apply(main, config={"tl.disable_aiu_lower": False})
    _assert_fallback(original, transformed)


@pytest.mark.parametrize("dtype", ["uint8", "uint16", "float16"])
def test_unaligned_subword_pipeline_falls_back_and_lowers(dtype):
    main = _copy_pipeline(dtype=dtype, width=65)
    original, transformed = _apply(main, config={"tl.disable_aiu_lower": False})
    _assert_fallback(original, transformed)
    with PPU_TARGET, tvm.transform.PassContext(config={"tl.disable_aiu_lower": False}):
        artifact = tilelang.lower(main, target=PPU_TARGET, enable_device_compile=False)
    assert artifact.kernel_source


def test_explicit_scalar_width_subword_pipeline_falls_back_and_lowers():
    main = _copy_pipeline(dtype="uint8", width=65, coalesced_width=1)
    config = {"tl.disable_aiu_lower": True}
    original, transformed = _apply(main, config=config)
    _assert_fallback(original, transformed)
    with PPU_TARGET, tvm.transform.PassContext(config=config):
        artifact = tilelang.lower(main, target=PPU_TARGET, enable_device_compile=False)
    assert artifact.kernel_source


def test_sync_pipeline_ignores_asymmetric_producer_configuration():
    main = _copy_pipeline(threads=64, prefer="sync")
    config = {
        "tl.disable_aiu_lower": False,
        tilelang.ppu.PassConfigKey.TL_PPU_WS_PRODUCER_THREADS: 32,
    }
    original, transformed = _apply(main, config=config)
    _assert_fallback(original, transformed)
    with PPU_TARGET, tvm.transform.PassContext(config=config):
        artifact = tilelang.lower(main, target=PPU_TARGET, enable_device_compile=False)
    assert artifact.kernel_source


@pytest.mark.parametrize("dtype", ["uint8", "uint16", "float16"])
@pytest.mark.parametrize("consumer_kind", ["tile_copy", "Parallel", "serial", "unroll"])
def test_aligned_pure_copy_and_consumer_loop_protocol(dtype, consumer_kind):
    _, transformed = _apply(
        _copy_pipeline(dtype=dtype, consumer_kind=consumer_kind),
        config={"tl.disable_aiu_lower": True},
    )
    assert int(transformed.attrs["tl.ppu_ws_applied"]) == 1
    assert int(_buffer(transformed, "shared").shape[0]) == STAGES
    producer, consumer = _split(transformed)
    assert isinstance(producer, tirx.For)
    assert isinstance(consumer, tirx.For)
    assert _op_names(producer) == [
        "tl.mbarrier_wait_parity",
        "tl.tileop.copy",
        "tirx.ptx_commit_group",
        "tl.ptx_cp_async_barrier_noinc",
    ]
    assert isinstance(consumer.body, tirx.SeqStmt)
    assert len(consumer.body.seq) == 3
    first, _, last = consumer.body.seq
    assert first.value.op.name == "tl.mbarrier_wait_parity"
    assert last.value.op.name == "tirx.ptx_arrive_barrier"


def test_multiple_producers_release_after_last_repeated_read():
    _, transformed = _apply(_repeated_read_pipeline(), config={"tl.disable_aiu_lower": True})
    assert int(transformed.attrs["tl.ppu_ws_applied"]) == 1
    producer, consumer = _split(transformed)
    assert _op_names(producer) == [
        "tl.mbarrier_wait_parity",
        "tl.tileop.copy",
        "tl.tileop.copy",
        "tirx.ptx_commit_group",
        "tl.ptx_cp_async_barrier_noinc",
    ]
    assert _op_names(consumer) == [
        "tl.mbarrier_wait_parity",
        "tl.tileop.copy",
        "tl.tileop.copy",
        "tl.tileop.copy",
        "tirx.ptx_arrive_barrier",
    ]


def test_nested_seq_pipeline_versions_every_producer_destination():
    original = _materialize(_repeated_read_pipeline())["main"]

    def nest_pipeline_body(node):
        if not isinstance(node, tirx.For) or "num_stages" not in node.annotations:
            return None
        assert isinstance(node.body, tirx.SeqStmt)
        statements = list(node.body.seq)
        nested = tirx.SeqStmt(
            [
                tirx.SeqStmt(statements[:2]),
                tirx.SeqStmt(statements[2:]),
            ]
        )
        return tirx.For(
            node.loop_var,
            node.min,
            node.extent,
            node.kind,
            nested,
            annotations=node.annotations,
        )

    nested = original.with_body(tirx.stmt_functor.ir_transform(original.body, None, nest_pipeline_body, ["tirx.For"]))
    with tvm.transform.PassContext(config={"tl.disable_aiu_lower": True}):
        transformed = ppu_ffi.ProducerConsumerWarpSpecialized()(tvm.IRModule.from_expr(nested))["main"]
    assert int(transformed.attrs["tl.ppu_ws_applied"]) == 1
    producer, _ = _split(transformed)
    stage = producer.loop_var % STAGES
    for name in ("A_shared", "B_shared"):
        buffer = _buffer(transformed, name)
        assert int(buffer.shape[0]) == STAGES
        loads = [load for load in collect_nodes(transformed, tirx.BufferLoad) if load.buffer.data.same_as(buffer.data)]
        assert loads
        for load in loads:
            assert len(load.indices) == 2
            tvm.ir.assert_structural_equal(load.indices[0], stage)


def test_tileop_scalar_read_delays_empty_release():
    @T.prim_func
    def main(
        A: T.Tensor((3, 64), T.float16),
        B: T.Tensor((3, 64), T.float16),
        C: T.Tensor((3, 64), T.float16),
    ):
        with T.Kernel(1, threads=THREADS):
            shared = T.alloc_shared((64,), T.float16)
            for k in T.Pipelined(3, num_stages=STAGES):
                T.copy(A[k, :], shared)
                T.copy(shared, B[k, :])
                T.fill(C[k, :], shared[0])

    _, transformed = _apply(main, config={"tl.disable_aiu_lower": True})
    _, consumer = _split(transformed)
    assert _op_names(consumer) == [
        "tl.mbarrier_wait_parity",
        "tl.tileop.copy",
        "tl.tileop.fill",
        "tirx.ptx_arrive_barrier",
    ]


def test_cp_async_pipeline_protocol_and_consumer_remap():
    _, transformed = _apply(_matmul(), config={"tl.disable_aiu_lower": True})
    _assert_cp_async(transformed)


def test_pipeline_protocol_preserves_explicit_preferences():
    _, aiu = _apply(_matmul(), config={"tl.disable_aiu_lower": False})
    _assert_aiu(aiu)

    _, cp_async = _apply(
        _matmul(prefer_a="cp_async", prefer_b="cp_async"),
        config={"tl.disable_aiu_lower": False},
    )
    _assert_cp_async(cp_async, automatic=False)

    _, explicit_aiu = _apply(
        _matmul(prefer_a="aiu", prefer_b="aiu"),
        config={"tl.disable_aiu_lower": False},
    )
    _assert_aiu(explicit_aiu, automatic=False)


@pytest.mark.parametrize("prefer", [None, "cp_async"], ids=["automatic", "cp_async"])
def test_async_copy_opt_out_excludes_cp_async_ws(prefer):
    original, transformed = _apply(
        _matmul(prefer_a=prefer, prefer_b=prefer),
        config={"tl.disable_aiu_lower": True, "tl.enable_async_copy": False},
    )
    _assert_fallback(original, transformed)


def test_async_copy_opt_out_preserves_explicit_aiu():
    _, transformed = _apply(
        _matmul(prefer_a="aiu", prefer_b="aiu"),
        config={"tl.disable_aiu_lower": False, "tl.enable_async_copy": False},
    )
    _assert_aiu(transformed, automatic=False)


def test_async_copy_opt_out_preserves_explicit_async_copy():
    @T.prim_func
    def main(A: T.Tensor((3, 64), T.float16), B: T.Tensor((3, 64), T.float16)):
        with T.Kernel(1, threads=THREADS):
            shared = T.alloc_shared((64,), T.float16)
            for k in T.Pipelined(3, num_stages=STAGES):
                T.copy(A[k, :], shared, annotations={"is_async_copy": 1})
                T.copy(shared, B[k, :])

    _, transformed = _apply(
        main,
        config={"tl.disable_aiu_lower": True, "tl.enable_async_copy": False},
    )
    producer, _ = _split(transformed)
    assert _op_names(producer) == [
        "tl.mbarrier_wait_parity",
        "tl.tileop.copy",
        "tirx.ptx_commit_group",
        "tl.ptx_cp_async_barrier_noinc",
    ]


@pytest.mark.parametrize("producer_kind", ["cp_async", "aiu"])
@pytest.mark.parametrize("producer_threads", [32, 64])
@pytest.mark.parametrize("consumer_threads", [128, 256])
def test_asymmetric_pipeline_protocol(producer_kind, producer_threads, consumer_threads):
    _, transformed = _apply(
        _matmul(threads=consumer_threads),
        config={
            "tl.disable_aiu_lower": producer_kind != "aiu",
            tilelang.ppu.PassConfigKey.TL_PPU_WS_PRODUCER_THREADS: producer_threads,
        },
    )
    assertion = _assert_aiu if producer_kind == "aiu" else _assert_cp_async
    assertion(transformed, producer_threads, consumer_threads)


@pytest.mark.parametrize(
    "warp_query",
    [T.get_warp_idx, T.get_warp_idx_sync, T.get_warp_group_idx],
    ids=["warp", "warp_sync", "warp_group"],
)
@pytest.mark.parametrize("producer_threads", [0, 32])
@pytest.mark.parametrize("location", ["prelude", "loop", "postlude"])
def test_implicit_warp_query_falls_back_transactionally(warp_query, producer_threads, location):
    original, transformed = _apply(
        _warp_query_pipeline(warp_query, location),
        config={
            "tl.disable_aiu_lower": True,
            tilelang.ppu.PassConfigKey.TL_PPU_WS_PRODUCER_THREADS: producer_threads,
        },
    )
    _assert_fallback(original, transformed)


def test_warp_zero_store_generates_source_after_fallback():
    config = {
        "tl.disable_aiu_lower": True,
        tilelang.ppu.PassConfigKey.TL_PPU_WS_PRODUCER_THREADS: 32,
    }
    main = _warp_query_pipeline(T.get_warp_idx, "postlude")
    with PPU_TARGET, tvm.transform.PassContext(config=config):
        artifact = tilelang.lower(main, target=PPU_TARGET, enable_device_compile=False)
    assert artifact.kernel_source


@pytest.mark.parametrize("producer_threads", [32, 64])
def test_asymmetric_rejects_unsupported_consumer_extent(producer_threads):
    with pytest.raises(tvm.error.InternalError, match="requires 128 or 256 consumer"):
        _apply(
            _matmul(threads=64),
            config={
                "tl.disable_aiu_lower": False,
                tilelang.ppu.PassConfigKey.TL_PPU_WS_PRODUCER_THREADS: producer_threads,
            },
        )


@pytest.mark.parametrize("producer_threads", [-1, 16, 96, 128])
def test_invalid_asymmetric_producer_extent(producer_threads):
    with pytest.raises(tvm.error.InternalError, match="tl.ppu_ws_producer_threads"):
        _apply(
            _matmul(),
            config={
                "tl.disable_aiu_lower": False,
                tilelang.ppu.PassConfigKey.TL_PPU_WS_PRODUCER_THREADS: producer_threads,
            },
        )


@pytest.mark.parametrize(
    ("kwargs", "config", "pipeline_loops"),
    [
        ({}, {"tl.disable_warp_specialized": True}, 1),
        ({"manual": True}, {"tl.disable_aiu_lower": False}, 1),
        ({"raw_barrier": True}, {"tl.disable_aiu_lower": False}, 1),
        (
            {"prefer_a": "cp_async", "prefer_b": "aiu"},
            {"tl.disable_aiu_lower": False},
            1,
        ),
        (
            {"prefer_a": "aiu", "prefer_b": "aiu"},
            {"tl.disable_aiu_lower": True},
            1,
        ),
        (
            {"prefer_a": "sync", "prefer_b": "sync"},
            {"tl.disable_aiu_lower": False},
            1,
        ),
        ({"pipeline_loops": 2}, {"tl.disable_aiu_lower": False}, 2),
        ({"conditional_consumer": True}, {"tl.disable_aiu_lower": False}, 1),
        ({"nested_pipeline_body": True}, {"tl.disable_aiu_lower": False}, 1),
        ({"persistent": True}, {"tl.disable_aiu_lower": False}, 1),
        ({"touch_destination_before": True}, {"tl.disable_aiu_lower": False}, 1),
        ({"num_stages": 1}, {"tl.disable_aiu_lower": False}, 1),
    ],
)
def test_fallback_is_transactional(kwargs, config, pipeline_loops):
    original, transformed = _apply(_matmul(**kwargs), config=config)
    _assert_fallback(original, transformed, pipeline_loops)


def test_function_non_restrict_params_fall_back_transactionally():
    main = _copy_pipeline()
    main = main.with_attr("tl.non_restrict_params", [main.params[0]])
    original, transformed = _apply(main, config={"tl.disable_aiu_lower": False})
    _assert_fallback(original, transformed)


def test_block_non_restrict_params_fall_back_transactionally():
    @T.prim_func
    def main(A: T.Tensor((3, 64), T.float16), B: T.Tensor((3, 64), T.float16)):
        with T.Kernel(1, threads=THREADS):
            T.annotate_restrict_buffers(A, B)
            shared = T.alloc_shared((64,), T.float16)
            for k in T.Pipelined(3, num_stages=STAGES):
                T.copy(A[k, :], shared)
                T.copy(shared, B[k, :])

    original, transformed = _apply(main, config={"tl.disable_aiu_lower": False})
    _assert_fallback(original, transformed)


def test_nested_pipeline_block_does_not_expand_outer_thread_scope():
    @T.prim_func
    def main(
        A: T.Tensor((3, 64), T.float16),
        B: T.Tensor((3, 64), T.float16),
        D: T.Tensor((256,), T.float16),
    ):
        with T.Kernel(1, threads=THREADS):
            tx = T.get_thread_binding()
            shared = T.alloc_shared((64,), T.float16)
            with T.sblock("nested"):
                for k in T.Pipelined(3, num_stages=STAGES):
                    T.copy(A[k, :], shared)
                    T.copy(shared, B[k, :])
            D[tx] = 1.0

    original, transformed = _apply(main, config={"tl.disable_aiu_lower": False})
    _assert_fallback(original, transformed)


@pytest.mark.parametrize("pointer_kind", ["data", "address_of"])
def test_opaque_destination_pointer_falls_back_transactionally(pointer_kind):
    @T.prim_func
    def main(A: T.Tensor((3, 64), T.float16), B: T.Tensor((3, 64), T.float16)):
        with T.Kernel(1, threads=THREADS):
            shared = T.alloc_shared((64,), T.float16)
            for k in T.Pipelined(3, num_stages=STAGES):
                T.copy(A[k, :], shared)
                T.copy(shared, B[k, :])
                pointer = shared.data if pointer_kind == "data" else T.address_of(shared[0])
                T.evaluate(T.call_extern("handle", "opaque_consume", pointer))

    original, transformed = _apply(main, config={"tl.disable_aiu_lower": False})
    _assert_fallback(original, transformed)


def test_unrelated_address_of_does_not_block_ws():
    @T.prim_func
    def main(A: T.Tensor((3, 64), T.float16), B: T.Tensor((3, 64), T.float16)):
        with T.Kernel(1, threads=THREADS):
            shared = T.alloc_shared((64,), T.float16)
            for k in T.Pipelined(3, num_stages=STAGES):
                T.copy(A[k, :], shared)
                T.copy(shared, B[k, :])
                T.evaluate(T.call_extern("handle", "opaque_consume", T.address_of(B[k, 0])))

    _, transformed = _apply(main, config={"tl.disable_aiu_lower": True})
    assert int(transformed.attrs["tl.ppu_ws_applied"]) == 1


@pytest.mark.parametrize("location", ["prelude", "consumer", "postlude"])
@pytest.mark.parametrize("pointer_kind", ["data", "access_ptr", "address_of"])
def test_source_pointer_write_falls_back_transactionally(location, pointer_kind):
    @T.prim_func
    def main(A: T.Tensor((3, 64), T.float16), B: T.Tensor((3, 64), T.float16)):
        with T.Kernel(1, threads=THREADS):
            shared = T.alloc_shared((64,), T.float16)
            if location == "prelude":
                pointer = _source_pointer(A, pointer_kind)
                T.evaluate(T.call_extern("handle", "update_input", pointer))
            for k in T.Pipelined(3, num_stages=STAGES):
                T.copy(A[k, :], shared)
                T.copy(shared, B[k, :])
                if location == "consumer":
                    pointer = _source_pointer(A, pointer_kind)
                    T.evaluate(T.call_extern("handle", "update_input", pointer))
            if location == "postlude":
                pointer = _source_pointer(A, pointer_kind)
                T.evaluate(T.call_extern("handle", "update_input", pointer))

    original, transformed = _apply(main, config={"tl.disable_aiu_lower": False})
    _assert_fallback(original, transformed)


def test_explicit_destination_access_ptr_keeps_stage_and_release_protocol():
    @T.prim_func
    def main(A: T.Tensor((3, 64), T.float16)):
        with T.Kernel(1, threads=THREADS):
            shared = T.alloc_shared((64,), T.float16)
            for k in T.Pipelined(3, num_stages=STAGES):
                T.copy(A[k, :], shared)
                T.evaluate(T.call_extern("handle", "typed_consume", shared.access_ptr("r")))

    _, transformed = _apply(main, config={"tl.disable_aiu_lower": True})
    assert int(transformed.attrs["tl.ppu_ws_applied"]) == 1
    producer, consumer = _split(transformed)
    assert isinstance(producer, tirx.For)
    assert isinstance(consumer, tirx.For)
    assert _op_names(consumer)[0] == "tl.mbarrier_wait_parity"
    assert _op_names(consumer)[-1] == "tirx.ptx_arrive_barrier"
    access_ptrs = [
        call for call in collect_nodes(consumer, tirx.Call) if isinstance(call.op, tvm.ir.Op) and call.op.name == "tirx.tvm_access_ptr"
    ]
    assert len(access_ptrs) == 1
    access = access_ptrs[0]
    assert access.args[1].same_as(_buffer(transformed, "shared").data)
    tvm.ir.assert_structural_equal(access.args[2], (consumer.loop_var % STAGES) * 64)
    assert int(access.args[3].value) == 64
    assert int(access.args[4].value) == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"alias_mode": "producer"},
        {"alias_mode": "consumer"},
        {"alias_mode": "unused"},
        {"producer_pattern": "pcp"},
        {"producer_pattern": "duplicate"},
        {"producer_pattern": "source_address"},
        {"producer_pattern": "destination_address"},
    ],
)
def test_alias_and_producer_dependency_guards(kwargs):
    original, transformed = _apply(_matmul(**kwargs), config={"tl.disable_aiu_lower": False})
    _assert_fallback(original, transformed)


@pytest.mark.parametrize(("strides", "applied"), [((1, 2), False), ((32, 1), True)])
def test_explicit_stride_multi_versioning_requires_compact_row_major(strides, applied):
    @T.prim_func
    def main(
        A: T.Tensor((3, 2, 32), T.float16),
        B: T.Tensor((3, 2, 32), T.float16),
    ):
        with T.Kernel(1, threads=THREADS):
            shared = T.sblock_alloc_buffer(
                (2, 32),
                T.float16,
                strides=strides,
                scope="shared",
                align=128,
            )
            for k in T.Pipelined(3, num_stages=STAGES):
                T.copy(A[k, :, :], shared)
                T.copy(shared, B[k, :, :])

    original, transformed = _apply(main, config={"tl.disable_aiu_lower": True})
    if applied:
        assert int(transformed.attrs["tl.ppu_ws_applied"]) == 1
        assert [int(value) for value in _buffer(transformed, "shared").shape] == [
            STAGES,
            2,
            32,
        ]
    else:
        _assert_fallback(original, transformed)


def test_asymmetric_producer_thread_dependency_falls_back():
    _, symmetric = _apply(
        _matmul(producer_pattern="thread_index"),
        config={"tl.disable_aiu_lower": False},
    )
    _assert_aiu(symmetric)

    original, transformed = _apply(
        _matmul(producer_pattern="thread_index"),
        config={
            "tl.disable_aiu_lower": False,
            tilelang.ppu.PassConfigKey.TL_PPU_WS_PRODUCER_THREADS: 32,
        },
    )
    _assert_fallback(original, transformed)


@pytest.mark.parametrize("threads", [(THREADS, 2), (THREADS, 1, 2)])
def test_multidimensional_launch_falls_back(threads):
    original, transformed = _apply(_matmul(threads=threads), config={"tl.disable_aiu_lower": False})
    _assert_fallback(original, transformed)


def test_ppu10_without_mbarrier_falls_back_transactionally():
    target = tvm.target.Target({"kind": "ppu", "arch": "ppu_10"})
    original, transformed = _apply(
        _matmul(),
        config={"tl.disable_aiu_lower": False},
        target=target,
    )
    _assert_fallback(original, transformed)


def test_unit_yz_launch_dimensions_remain_supported():
    _, transformed = _apply(
        _matmul(threads=(THREADS, 1, 1)),
        config={"tl.disable_aiu_lower": False},
    )
    _assert_aiu(transformed)


@pytest.mark.parametrize(
    ("target_attrs", "applied"),
    [
        ({"max_threads_per_block": 255}, False),
        ({"max_threads_per_block": 256}, True),
        ({"max_num_threads": 255}, False),
        ({"max_threads_per_block": 256, "max_num_threads": 255}, True),
    ],
)
def test_expanded_thread_count_respects_target_limit(target_attrs, applied):
    target = tvm.target.Target({"kind": "ppu", "arch": "ppu_15", **target_attrs})
    original, transformed = _apply(_matmul(), config={"tl.disable_aiu_lower": False}, target=target)
    if applied:
        _assert_aiu(transformed)
    else:
        _assert_fallback(original, transformed)


@pytest.mark.parametrize(
    ("consumer_threads", "producer_threads", "max_threads", "applied"),
    [
        (128, 64, 191, False),
        (128, 64, 192, True),
        (256, 64, 319, False),
        (256, 64, 320, True),
    ],
)
def test_asymmetric_thread_count_respects_target_limit(consumer_threads, producer_threads, max_threads, applied):
    target = tvm.target.Target({"kind": "ppu", "arch": "ppu_15", "max_threads_per_block": max_threads})
    original, transformed = _apply(
        _matmul(threads=consumer_threads),
        config={
            "tl.disable_aiu_lower": False,
            tilelang.ppu.PassConfigKey.TL_PPU_WS_PRODUCER_THREADS: producer_threads,
        },
        target=target,
    )
    if applied:
        _assert_aiu(transformed, producer_threads, consumer_threads)
    else:
        _assert_fallback(original, transformed)


def test_mvb_layout_failure_restores_original_function():
    original_mod = _materialize(_matmul(invalid_layout=True))
    snapshot = original_mod["main"].script()
    with tvm.transform.PassContext(config={"tl.disable_aiu_lower": False}):
        transformed_mod = ppu_ffi.ProducerConsumerWarpSpecialized()(original_mod)
    assert original_mod["main"].script() == snapshot
    assert transformed_mod["main"].script() == snapshot
    _assert_fallback(original_mod["main"], transformed_mod["main"])
