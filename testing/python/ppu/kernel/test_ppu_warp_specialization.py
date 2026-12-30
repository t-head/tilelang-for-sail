import math
import statistics

import pytest
import torch

import tilelang
import tilelang.ppu.language as T
import tilelang.testing
from tilelang import tvm


PPU_TARGET = tvm.target.Target({"kind": "ppu", "arch": "ppu_15"})


def _matmul(
    num_stages,
    dtype,
    prefer_instruction,
    threads=128,
    m=64,
    n=64,
    k=256,
    block_m=64,
    block_n=64,
    block_k=32,
):
    @T.prim_func
    def main(
        A: T.Tensor((m, k), dtype),
        B: T.Tensor((k, n), dtype),
        C: T.Tensor((m, n), T.float32),
    ):
        with T.Kernel(n // block_n, m // block_m, threads=threads) as (bx, by):
            a_shared = T.alloc_shared((block_m, block_k), dtype)
            b_shared = T.alloc_shared((block_k, block_n), dtype)
            acc = T.alloc_fragment((block_m, block_n), T.float32)
            T.clear(acc)
            for ko in T.Pipelined(k // block_k, num_stages=num_stages):
                T.copy(
                    A[
                        by * block_m : (by + 1) * block_m,
                        ko * block_k : (ko + 1) * block_k,
                    ],
                    a_shared,
                    prefer_instruction=prefer_instruction,
                )
                T.copy(
                    B[
                        ko * block_k : (ko + 1) * block_k,
                        bx * block_n : (bx + 1) * block_n,
                    ],
                    b_shared,
                    prefer_instruction=prefer_instruction,
                )
                T.gemm(a_shared, b_shared, acc)
            T.copy(
                acc,
                C[
                    by * block_m : (by + 1) * block_m,
                    bx * block_n : (bx + 1) * block_n,
                ],
            )

    return main


def _copy(consumer_kind, threads=128):
    iterations = 7
    width = 128

    @T.prim_func
    def main(
        A: T.Tensor((iterations, width), T.float16),
        B: T.Tensor((iterations, width), T.float16),
    ):
        with T.Kernel(1, threads=threads):
            shared = T.alloc_shared((width,), T.float16)
            for k in T.Pipelined(iterations, num_stages=3):
                T.copy(A[k, :], shared)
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


def _externally_updated_copy():
    @T.prim_func
    def main(A: T.Tensor((3, 64), T.float32), B: T.Tensor((3, 64), T.float32)):
        with T.Kernel(1, threads=128):
            T.import_source("__device__ void update_input(float* A) {\n  for (int i = 0; i < 192; ++i) A[i] = 7.0f;\n}\n")
            shared = T.alloc_shared((64,), T.float32)
            T.evaluate(T.call_extern("handle", "update_input", A.data))
            for k in T.Pipelined(3, num_stages=3):
                T.copy(A[k, :], shared, prefer_instruction="cp_async")
                T.copy(shared, B[k, :])

    return main


def _ws_applied(kernel, total_threads):
    source = kernel.get_kernel_source()
    return f"__launch_bounds__({total_threads}, 1)" in source and "uint64_t mbarrier_mem[" in source


def _assert_no_ws(kernel, original_threads):
    source = kernel.get_kernel_source()
    assert f"__launch_bounds__({original_threads}, 1)" in source
    assert "uint64_t mbarrier_mem[" not in source


def _compile_gemm_pair(program, prefer_instruction, producer_threads=None):
    common_config = {"tl.disable_aiu_lower": prefer_instruction != "aiu"}
    pass_configs = dict(common_config)
    if producer_threads is not None:
        pass_configs[tilelang.ppu.PassConfigKey.TL_PPU_WS_PRODUCER_THREADS] = producer_threads
    kernel = tilelang.compile(program, out_idx=[2], target=PPU_TARGET, pass_configs=pass_configs)
    baseline = tilelang.compile(
        program,
        out_idx=[2],
        target=PPU_TARGET,
        pass_configs={**common_config, "tl.disable_warp_specialized": True},
    )
    return kernel, baseline


def _assert_gemm_ws_protocol(kernel, baseline, prefer_instruction, total_threads, original_threads):
    source = kernel.get_kernel_source()
    assert _ws_applied(kernel, total_threads)
    _assert_no_ws(baseline, original_threads)
    assert "setmaxnreg" not in source
    assert "expect_tx" not in source
    if prefer_instruction == "cp_async":
        assert "tl::cp_async_gs<" in source
        assert "mbarrier_cp_async_arrive_noinc" in source
    else:
        assert "tl::aiu_load(" in source
        assert "tl::cp_async_commit()" not in source
        assert "mbarrier_cp_async_arrive_noinc" in source
        assert "tl::cp_async_wait<0>()" not in source


@tilelang.testing.requires_ppu_compute_version_ge(1, 5)
@pytest.mark.parametrize("consumer_kind", ["tile_copy", "Parallel", "serial", "unroll"])
@pytest.mark.parametrize("enable_aiu", [False, True])
def test_ppu_auto_ws_copy_consumer(consumer_kind, enable_aiu):
    program = _copy(consumer_kind)
    pass_configs = {"tl.disable_aiu_lower": not enable_aiu}
    kernel = tilelang.compile(
        program,
        out_idx=[1],
        target=PPU_TARGET,
        pass_configs=pass_configs,
    )
    baseline = tilelang.compile(
        program,
        out_idx=[1],
        target=PPU_TARGET,
        pass_configs={**pass_configs, "tl.disable_warp_specialized": True},
    )
    assert _ws_applied(kernel, 256)
    _assert_no_ws(baseline, 128)
    source = kernel.get_kernel_source()
    assert "tl::cp_async_gs<" in source
    assert "tl::cp_async_commit()" in source
    assert "mbarrier_cp_async_arrive_noinc" in source

    generator = torch.Generator(device="cuda").manual_seed(53)
    a = torch.randint(-2, 3, (7, 128), device="cuda", dtype=torch.int16, generator=generator).to(torch.float16)
    for _ in range(3):
        actual = kernel(a)
        torch.testing.assert_close(actual, a, rtol=0, atol=0)
        torch.testing.assert_close(actual, baseline(a), rtol=0, atol=0)


@tilelang.testing.requires_ppu_compute_version_ge(1, 5)
def test_ppu_auto_ws_opaque_source_update_falls_back_and_matches_baseline():
    program = _externally_updated_copy()
    pass_configs = {"tl.disable_aiu_lower": True}
    baseline = tilelang.compile(
        program,
        out_idx=[1],
        target=PPU_TARGET,
        pass_configs={**pass_configs, "tl.disable_warp_specialized": True},
    )
    kernel = tilelang.compile(program, out_idx=[1], target=PPU_TARGET, pass_configs=pass_configs)

    expected = torch.full((3, 64), 7.0, device="cuda", dtype=torch.float32)
    for compiled in (baseline, kernel):
        a = torch.ones((3, 64), device="cuda", dtype=torch.float32)
        torch.testing.assert_close(compiled(a), expected, rtol=0, atol=0)
    _assert_no_ws(baseline, 128)
    _assert_no_ws(kernel, 128)


@tilelang.testing.requires_ppu_compute_version_ge(1, 5)
@pytest.mark.parametrize("prefer_instruction", ["cp_async", "aiu"])
@pytest.mark.parametrize("num_stages", [2, 3])
@pytest.mark.parametrize("dtype", [T.float16, T.bfloat16])
def test_ppu_auto_ws_gemm(prefer_instruction, num_stages, dtype):
    kernel, baseline = _compile_gemm_pair(_matmul(num_stages, dtype, prefer_instruction), prefer_instruction)
    _assert_gemm_ws_protocol(kernel, baseline, prefer_instruction, 256, 128)

    torch_dtype = dtype.as_torch()
    for seed in (17, 29):
        generator = torch.Generator(device="cuda").manual_seed(seed)
        a = torch.randint(-2, 3, (64, 256), device="cuda", dtype=torch.int16, generator=generator).to(torch_dtype)
        b = torch.randint(-2, 3, (256, 64), device="cuda", dtype=torch.int16, generator=generator).to(torch_dtype)
        expected = a.float() @ b.float()
        for _ in range(3):
            actual = kernel(a, b)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            torch.testing.assert_close(actual, baseline(a, b), rtol=0, atol=0)


@tilelang.testing.requires_ppu_compute_version_ge(1, 5)
@pytest.mark.parametrize("prefer_instruction", ["cp_async", "aiu"])
@pytest.mark.parametrize("num_stages", [2, 3])
@pytest.mark.parametrize("producer_threads", [32, 64])
@pytest.mark.parametrize("consumer_threads", [128, 256])
def test_ppu_auto_ws_asymmetric_gemm(prefer_instruction, num_stages, producer_threads, consumer_threads):
    program = _matmul(
        num_stages,
        T.float16,
        prefer_instruction,
        threads=consumer_threads,
    )
    kernel, baseline = _compile_gemm_pair(program, prefer_instruction, producer_threads=producer_threads)
    _assert_gemm_ws_protocol(
        kernel,
        baseline,
        prefer_instruction,
        producer_threads + consumer_threads,
        consumer_threads,
    )

    generator = torch.Generator(device="cuda").manual_seed(37)
    a = torch.randint(-2, 3, (64, 256), device="cuda", dtype=torch.int16, generator=generator).to(torch.float16)
    b = torch.randint(-2, 3, (256, 64), device="cuda", dtype=torch.int16, generator=generator).to(torch.float16)
    expected = a.float() @ b.float()
    for _ in range(3):
        actual = kernel(a, b)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(actual, baseline(a, b), rtol=0, atol=0)


@tilelang.testing.requires_ppu_compute_version_ge(1, 5)
@pytest.mark.perf
@pytest.mark.parametrize("prefer_instruction", ["cp_async", "aiu"])
@pytest.mark.parametrize("consumer_threads", [128, 256])
def test_ppu_auto_ws_asymmetric_performance(prefer_instruction, consumer_threads):
    program = _matmul(
        3,
        T.float16,
        prefer_instruction,
        threads=consumer_threads,
        m=512,
        n=512,
        k=512,
    )
    common_config = {"tl.disable_aiu_lower": prefer_instruction != "aiu"}
    variant_configs = {
        "no_ws": {**common_config, "tl.disable_warp_specialized": True},
        "symmetric": common_config,
        "producer_32": {**common_config, tilelang.ppu.PassConfigKey.TL_PPU_WS_PRODUCER_THREADS: 32},
        "producer_64": {**common_config, tilelang.ppu.PassConfigKey.TL_PPU_WS_PRODUCER_THREADS: 64},
    }
    kernels = {
        name: tilelang.compile(
            program,
            out_idx=[2],
            target=PPU_TARGET,
            pass_configs=config,
        )
        for name, config in variant_configs.items()
    }
    _assert_no_ws(kernels["no_ws"], consumer_threads)
    assert _ws_applied(kernels["symmetric"], 2 * consumer_threads)
    assert _ws_applied(kernels["producer_32"], consumer_threads + 32)
    assert _ws_applied(kernels["producer_64"], consumer_threads + 64)

    generator = torch.Generator(device="cuda").manual_seed(43)
    a = torch.randint(-2, 3, (512, 512), device="cuda", dtype=torch.int16, generator=generator).to(torch.float16)
    b = torch.randint(-2, 3, (512, 512), device="cuda", dtype=torch.int16, generator=generator).to(torch.float16)
    expected = kernels["no_ws"](a, b)
    for name in ("symmetric", "producer_32", "producer_64"):
        torch.testing.assert_close(kernels[name](a, b), expected, rtol=0, atol=0)

    variant_names = list(kernels)
    samples = {name: [] for name in variant_names}
    for round_index in range(3):
        order = variant_names[round_index:] + variant_names[:round_index]
        for name in order:
            kernel = kernels[name]
            samples[name].append(
                kernel.get_profiler().do_bench(
                    func=kernel,
                    input_tensors=[a, b],
                    n_warmup=5,
                    n_repeat=20,
                    backend="event",
                    return_mode="median",
                )
            )
    latencies = {name: statistics.median(values) for name, values in samples.items()}
    assert all(math.isfinite(latency) and latency > 0 for latency in latencies.values())
    baseline_ms = latencies["no_ws"]
    symmetric_ms = latencies["symmetric"]
    measurements = ", ".join(
        f"{name}={latency:.4f}ms [{min(samples[name]):.4f}, {max(samples[name]):.4f}] "
        f"(vs no-WS {latency / baseline_ms:.3f}x, vs symmetric {latency / symmetric_ms:.3f}x)"
        for name, latency in latencies.items()
    )
    assert all(latency < 1.0 for latency in latencies.values()), measurements
    print(f"PPU auto WS {prefer_instruction}, consumer={consumer_threads}: {measurements}")


if __name__ == "__main__":
    tilelang.testing.main()
