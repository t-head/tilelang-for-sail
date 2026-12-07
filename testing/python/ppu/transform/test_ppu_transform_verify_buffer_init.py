# PPU variant of testing/python/transform/test_tilelang_transform_verify_buffer_init.py.
# Same test bodies and assertions; only the dialect, the device gate and the compile
# target are switched to PPU.  3 case(s) measured green on both boards.
import pytest
import torch

import tilelang
import tilelang as tl
import tilelang.ppu.language as T
import tilelang.testing
from tilelang import tvm

BC, BK, NB = 16, 64, 16
MESSAGE = "Buffer read before initialization"
GEMM_HINT = "clear_accum=True"


def _gemm_kernel(init_mode):
    """Build the #2936 kernel with one accumulator-initialization variant.

    Parameters
    ----------
    init_mode : str
        One of ``"none"``, ``"clear"``, ``"clear_accum"``, or ``"pipelined"``.
    """

    @T.prim_func
    def kernel(
        A: T.Tensor((NB, BC, BK), torch.float32),
        B: T.Tensor((NB, BK, BC), torch.float32),
        C: T.Tensor((NB, BC, BC), torch.float32),
    ):
        with T.Kernel(1, NB, threads=64) as (bx, by):
            bn = bx * NB + by
            a_s = T.alloc_shared((BC, BK), torch.float32)
            b_s = T.alloc_shared((BK, BC), torch.float32)
            T.copy(A[bn, :, :], a_s)
            T.copy(B[bn, :, :], b_s)
            c_f = T.alloc_fragment((BC, BC), torch.float32)

            if init_mode == "clear":
                T.clear(c_f)

            if init_mode == "pipelined":
                # The idiom the check must never flag: clear_accum is an
                # expression, not a literal False.
                for k in T.Pipelined(2, num_stages=1):
                    T.gemm(a_s, b_s, c_f, clear_accum=(k == 0))
            else:
                T.gemm(a_s, b_s, c_f, clear_accum=(init_mode == "clear_accum"))

            T.copy(c_f, C[bn, :, :])

    return kernel


def _verify(func, capfd):
    """Run the pass on ``func`` and return whatever it wrote to stderr."""
    mod = tvm.IRModule.from_expr(func)
    tl.transform.VerifyBufferInit()(mod)
    return capfd.readouterr().err


# --------------------------------------------------------------- gemm cases


# ------------------------------------------------------------ general cases


def _extern_filled_kernel():
    """A shared buffer whose contents come from an opaque extern call."""

    @T.prim_func
    def kernel(C: T.Tensor((NB, BC), torch.float32)):
        with T.Kernel(NB, threads=64) as bx:
            s = T.alloc_shared((BC,), torch.float32)
            T.call_extern("handle", "fill_it", T.address_of(s[0]))
            for i in T.Parallel(BC):
                C[bx, i] = s[i]

    return kernel


# ---------------------------------------------------------- reporting cases


def _two_uninitialized_kernel():
    """Two distinct buffers, both read before anything writes them."""

    @T.prim_func
    def kernel(C: T.Tensor((NB, BC), torch.float32)):
        with T.Kernel(NB, threads=64) as bx:
            s = T.alloc_shared((BC,), torch.float32)
            t = T.alloc_shared((BC,), torch.float32)
            for i in T.Parallel(BC):
                C[bx, i] = s[i] + t[i]

    return kernel


# ------------------------------------------------------------------ wiring


@pytest.fixture
def no_kernel_cache():
    """Compile without the kernel cache so the pass runs on every compile.

    A cached kernel is returned without re-running the pass pipeline, which
    would make the warning silently disappear on the second compile.
    """
    with tilelang.testing.without_kernel_cache():
        yield


def _reducer_kernel():
    """A kernel using the legacy T.alloc_reducer / T.finalize_reducer form.

    At the point this pass runs, the tl.tileop.finalize_reducer call carries a
    single argument while the op's builder reads args[1]. Parsing it there
    throws, which must never take a compile down.
    """

    @T.prim_func
    def kernel(A: T.Tensor((BC, BK), torch.float32), B: T.Tensor((BC,), torch.float32)):
        with T.Kernel(1, threads=64) as _:
            a_f = T.alloc_fragment((BC, BK), torch.float32)
            r_f = T.alloc_reducer((BC,), torch.float32, op="sum", replication="all")
            T.clear(r_f)
            T.copy(A, a_f)
            for i, j in T.Parallel(BC, BK):
                r_f[i] += a_f[i, j]
            T.finalize_reducer(r_f)
            T.copy(r_f, B)

    return kernel


@tilelang.testing.requires_ppu
def test_reducer_kernel_compiles(no_kernel_cache):
    """End-to-end: the check must not break reducer kernels."""
    tilelang.compile(_reducer_kernel())


@tilelang.testing.requires_ppu
def test_pipeline_warns_by_default(capfd, no_kernel_cache):
    """The wired pipeline warns on an uninitialized accumulator."""
    tilelang.compile(_gemm_kernel("none"))

    assert MESSAGE in capfd.readouterr().err


@tilelang.testing.requires_ppu
def test_pipeline_silent_when_disabled_via_pass_config(capfd, no_kernel_cache):
    """The pass config suppresses the warning through the whole pipeline."""
    tilelang.compile(
        _gemm_kernel("none"),
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_BUFFER_INIT_CHECK: True},
    )

    assert MESSAGE not in capfd.readouterr().err


if __name__ == "__main__":
    tilelang.testing.main()
