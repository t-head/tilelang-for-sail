# type: ignore
# PPU variant of testing/python/debug/test_device_assert.py.
# Same test bodies and assertions; only the dialect, the device gate and the compile
# target are switched to PPU.  2 case(s) measured green on both boards.
import tilelang
import tilelang.testing
import tilelang.ppu.language as T


@tilelang.testing.requires_ppu
def test_kernel_body_assert_compiles_and_runs():
    """A plain ``assert`` in a kernel body must lower to a device-legal check.

    The TVMScript parser turns it into a ``tirx.AssertStmt``. The CUDA codegen used
    to fall through to the inherited host visitor for that node, which streams a
    ``TVMFFIErrorSetRaisedFromCStrParts`` call, a host-only symbol, plus
    ``return -1`` into the ``__global__`` kernel, so the kernel failed to build.
    """
    import torch

    @T.prim_func
    def program(A: T.Tensor((128,), "float32"), B: T.Tensor((128,), "float32")):
        with T.Kernel(1, threads=128):
            tid = T.get_thread_binding()
            assert tid < 128, "oob thread"
            B[tid] = A[tid] + T.float32(1)

    jit_kernel = tilelang.compile(program, out_idx=[1])
    a = torch.arange(128, dtype=torch.float32, device="cuda")
    b = jit_kernel(a)
    assert torch.equal(b, a + 1)


@tilelang.testing.requires_ppu
def test_kernel_body_assert_without_message_compiles():
    """The message-less form takes the same ``AssertStmt`` path.

    The parser attaches a default message part, so it does not reach the
    message-less branch of the base visitor either.
    """
    import torch

    @T.prim_func
    def program(A: T.Tensor((128,), "float32"), B: T.Tensor((128,), "float32")):
        with T.Kernel(1, threads=128):
            tid = T.get_thread_binding()
            assert tid < 128
            B[tid] = A[tid] + T.float32(2)

    jit_kernel = tilelang.compile(program, out_idx=[1])
    a = torch.arange(128, dtype=torch.float32, device="cuda")
    b = jit_kernel(a)
    assert torch.equal(b, a + 2)


if __name__ == "__main__":
    tilelang.testing.main()
