"""PPU mirror of test_codegen_unwraps_scope_spanning_entire_loop_body of
testing/python/transform/test_tilelang_transform_lexical_alloc_scope.py.

Only the dialect import, the device gate and target="ppu" differ from upstream."""

import tilelang
import tilelang.ppu.language as T
import tilelang.testing


@tilelang.testing.requires_ppu
def test_codegen_unwraps_scope_spanning_entire_loop_body():
    """A lexical scope that spans the entire loop body must not emit `{ {`:
    the loop's own braces already delimit the same C scope."""

    @T.prim_func
    def func(
        A: T.Tensor((128, 4), T.float32),
        B: T.Tensor((128, 4), T.float32),
    ):
        with T.Kernel(1, threads=128):
            for k in T.serial(4):
                with T.sblock():
                    T.sblock_attr({"lexical_alloc_scope": 1})
                    S = T.alloc_buffer((128,), dtype=T.float32, scope="local")
                    S[T.get_thread_binding()] = A[T.get_thread_binding(), k]
                    B[T.get_thread_binding(), k] = S[T.get_thread_binding()]

    kernel = tilelang.compile(func, out_idx=[1], target="ppu")
    src = kernel.get_kernel_source()
    import re

    assert not re.search(r"\{\s*\n\s*\{", src), f"Redundant `{{ {{` emitted for loop-spanning lexical scope:\n{src}"
    # The local alloc must still be declared inside the loop body, not hoisted
    # to the kernel entry.
    loop_pos = src.find("for (")
    decl_pos = src.find("float S[")
    assert loop_pos >= 0 and decl_pos > loop_pos, f"Expected S declared inside the loop body:\n{src}"
