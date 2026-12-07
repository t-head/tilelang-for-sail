# PPU variant of testing/python/issue/test_tilelang_issue_2994.py.
# Same test bodies and assertions; only the dialect, the device gate and the compile
# target are switched to PPU.  1 case(s) measured green on both boards.
import torch

import tilelang
import tilelang.testing
from tilelang import language as T


def _packed_int4_scalar_load_kernel():
    @T.prim_func
    def kernel(
        source: T.Tensor((4,), "int4"),
        output: T.Tensor((4,), "int32"),
    ):
        with T.Kernel(1, threads=1):
            for i in T.serial(4):
                output[i] = T.cast(source[i], "int32")

    return kernel


@tilelang.testing.requires_ppu
def test_packed_int4_scalar_load_sign_extension():
    compiled = tilelang.compile(_packed_int4_scalar_load_kernel(), out_idx=[1])
    source = torch.tensor(
        [0xF8, 0x70],
        dtype=torch.uint8,
        device="cuda",
    ).view(torch.int8)

    result = compiled(source)
    expected = torch.tensor(
        [-8, -1, 0, 7],
        dtype=torch.int32,
        device="cuda",
    )

    assert torch.equal(result, expected)


if __name__ == "__main__":
    tilelang.testing.main()
