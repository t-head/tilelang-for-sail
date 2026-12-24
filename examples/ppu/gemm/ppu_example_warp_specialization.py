import torch

import tilelang
import tilelang.ppu.language as T
from tilelang import tvm


PPU_TARGET = tvm.target.Target({"kind": "ppu", "arch": "ppu_15"})


@T.prim_func
def matmul(
    A: T.Tensor((64, 256), T.float16),
    B: T.Tensor((256, 64), T.float16),
    C: T.Tensor((64, 64), T.float32),
):
    with T.Kernel(1, threads=128):
        A_shared = T.alloc_shared((64, 32), T.float16)
        B_shared = T.alloc_shared((32, 64), T.float16)
        C_local = T.alloc_fragment((64, 64), T.float32)
        T.clear(C_local)
        for k in T.Pipelined(8, num_stages=3):
            T.copy(A[:, k * 32 : (k + 1) * 32], A_shared)
            T.copy(B[k * 32 : (k + 1) * 32, :], B_shared)
            T.gemm(A_shared, B_shared, C_local)
        T.copy(C_local, C)


def _compile(producer_threads=None, disable_ws=False):
    pass_configs = {
        "tl.disable_aiu_lower": False,
        "tl.disable_warp_specialized": disable_ws,
    }
    if producer_threads is not None:
        pass_configs[tilelang.ppu.PassConfigKey.TL_PPU_WS_PRODUCER_THREADS] = producer_threads
    return tilelang.compile(
        matmul,
        out_idx=[2],
        target=PPU_TARGET,
        pass_configs=pass_configs,
    )


def main():
    kernels = {
        "no_ws": _compile(disable_ws=True),
        "symmetric": _compile(),
        "producer_64": _compile(producer_threads=64),
    }
    expected_threads = {"no_ws": 128, "symmetric": 256, "producer_64": 192}
    for name, kernel in kernels.items():
        source = kernel.get_kernel_source()
        assert f"__launch_bounds__({expected_threads[name]}, 1)" in source
        assert ("uint64_t mbarrier_mem[" in source) == (name != "no_ws")

    generator = torch.Generator(device="cuda").manual_seed(59)
    a = torch.randint(-2, 3, (64, 256), device="cuda", dtype=torch.int16, generator=generator).to(torch.float16)
    b = torch.randint(-2, 3, (256, 64), device="cuda", dtype=torch.int16, generator=generator).to(torch.float16)
    expected = a.float() @ b.float()
    for name, kernel in kernels.items():
        for _ in range(2):
            torch.testing.assert_close(kernel(a, b), expected, rtol=0, atol=0)
        print(f"{name}: passed with {expected_threads[name]} threads")


if __name__ == "__main__":
    main()
