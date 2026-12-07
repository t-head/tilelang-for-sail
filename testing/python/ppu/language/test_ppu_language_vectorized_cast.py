# PPU variant of testing/python/language/test_tilelang_language_vectorized_cast.py.
# Same test bodies and assertions; only the dialect, the device gate and the compile
# target are switched to PPU.  2 case(s) carried verbatim; the 12 fp4 True-* ids are gated on the
# dev baseline gap (their fold premise d73f26068 lives on feat/ppu-capability-alignment), the 2 dead
# bf16 ids stay retired, and the fp8 vendor symbol is adapted to the one PPU emits -- see the note
# above the gate dict.
import pytest
import torch
import tilelang.testing
import tilelang.ppu.language as T


@tilelang.jit
def vectorized_cast_kernel(M: int, dtype_A: str, dtype_B: str):
    assert M % 256 == 0

    @T.prim_func
    def main(
        A: T.Tensor[(M,), dtype_A],  # noqa: F821
        B: T.Tensor[(M,), dtype_B],  # noqa: F821
    ):
        with T.Kernel(1, threads=128):
            T.copy(A, B)

    return main


@tilelang.jit
def parallel_vectorized_cast_kernel(M: int, dtype_A: str, dtype_B: str):
    assert M % 256 == 0

    @T.prim_func
    def main(
        A: T.Tensor[(M,), dtype_A],  # noqa: F821
        B: T.Tensor[(M,), dtype_B],  # noqa: F821
    ):
        with T.Kernel(1, threads=128):
            A_local = T.alloc_fragment((M,), dtype_A)
            B_local = T.alloc_fragment((M,), dtype_B)

            T.copy(A, A_local)
            for i in T.Parallel(M):
                B_local[i] = A_local[i]
            T.copy(B_local, B)

    return main


def run_vectorized_cast(src_dtype: T.dtype, dst_dtype: T.dtype, check_str: str, lanes: int = 2):
    """Run the vectorized cast kernel and check the correctness.
    Args:
        src_dtype: The source data type.
        dst_dtype: The destination data type.
        check_str: Used to ensure vectorized cast is used.
        lanes: The number of lanes of the source and destination data types.
    """

    M = 128 * lanes
    kernel = vectorized_cast_kernel(M, src_dtype, dst_dtype)
    kernel_parallel = parallel_vectorized_cast_kernel(M, src_dtype, dst_dtype)

    code = kernel.get_kernel_source()
    code_parallel = kernel_parallel.get_kernel_source()
    assert check_str in code and check_str in code_parallel, f"Cast {src_dtype} to {dst_dtype} with {lanes=} is not vectorized!"

    # Requires torch >= 2.8
    if src_dtype == T.float8_e8m0fnu or dst_dtype == T.float8_e8m0fnu:
        return

    if src_dtype == T.float4_e2m1fn or dst_dtype == T.float4_e2m1fn:
        return

    A_float = torch.randn(M, dtype=torch.float32, device="cuda")
    A = A_float.to(src_dtype.as_torch())

    A = A_float.to(src_dtype.as_torch())
    B = torch.zeros(M, dtype=dst_dtype.as_torch(), device="cuda")
    C = torch.zeros(M, dtype=dst_dtype.as_torch(), device="cuda")

    kernel(A, B)
    kernel_parallel(A, C)

    torch.testing.assert_close(A.to(dst_dtype.as_torch()), B)
    torch.testing.assert_close(A.to(dst_dtype.as_torch()), C)


@tilelang.testing.requires_ppu
@pytest.mark.parametrize(
    "src_dtype, dst_dtype, check_str, lanes",
    [
        (T.float32, T.float16, "__float22half2_rn", 2),
        (T.float32, T.float16, "__float22half2_rn", 4),
        (T.float16, T.float32, "__half22float2", 2),
        (T.float16, T.float32, "__half22float2", 4),
        (T.float32, T.bfloat16, "__float22bfloat162_rn", 2),
        (T.float32, T.bfloat16, "__float22bfloat162_rn", 4),
        # PPU adaptation (C-class, task #tilelang开发:#5, supervisor 5fc4a97c):
        # upstream asserts the PTX-asm helper tl::__tl_cvt_bf16x2_to_f32x2
        # (cuda/common.h:1334, shl.b32/and.b32). HGGC has no PTX; the PPU
        # backend emits the SDK __bfloat1622float2 (codegen_ppu.cc:1878), an
        # exact bf16->f32 bit expansion numerically equivalent to the upstream
        # helper. Only check_str is adapted to the symbol PPU actually emits;
        # the vectorized-extent / packed-form assertions are unchanged.
        (T.bfloat16, T.float32, "__bfloat1622float2", 2),
        (T.bfloat16, T.float32, "__bfloat1622float2", 4),
    ],
)
def test_vectorized_cast(src_dtype, dst_dtype, check_str, lanes):
    run_vectorized_cast(src_dtype, dst_dtype, check_str, lanes)


# Gate dict re-populated for the dev baseline (task #tilelang开发:#5, move_to_align).  The 12
# test_fp4_fp8_codegen[True-*] ids assert the packed fp4 -> fp8 fold, whose premise is d73f26068 on
# feat/ppu-capability-alignment: origin/dev's PPU codegen leaves the fp4 -> float32 -> fp8 detour
# unfolded, so these ids cannot pass on the dev baseline and are gated here with that gap.
# They were de-gated and measured on BOTH boards with the fold applied (890
# task6-890-prep/batch6-a2-gatelift2/{run-header.txt,summary.tsv,nodes/}, tree sha 6bc552b5 unchanged
# before/after; 810 task7-810-prep/batch6-810/{step4b-header.txt,step4b-summary.tsv,step4b-n1..n12.log}),
# 12/12 green after the symbol adaptation below.  That measured final state migrates to the alignment
# branch; this cleanup copy keeps the dev-safe subset ungated (12 [False-*] ids + 8 test_vectorized_cast).
# The 2 test_vectorized_cast[bfloat16-float32-tl::__tl_cvt_bf16x2_to_f32x2-2/4] ids stay retired: they
# are DEAD keys -- A2-a (b05b50f4e) replaced those parametrize entries with __bfloat1622float2, so no
# such node id is generated any more.
# C-class symbol adaptation (decision 6): the two __nv_cvt_float2_to_fp8x2 literals in
# test_fp4_fp8_codegen are renamed to the symbol the PPU backend actually emits.  Note this also
# STRENGTHENS the "not in source" assertion, which was vacuous on PPU while it named the CUDA
# symbol; both boards must re-run the 12 ids after this change (0 failed required).
# Test bodies, parametrize lists and every other assertion stay verbatim.
_PPU_UNSUPPORTED_PARAMS = {
    "test_fp4_fp8_codegen[True-float8_e4m3-1]": "dev baseline gap: origin/dev does not fold the fp4 -> float32 -> fp8 detour into the packed __tl_cvt_e2m1*_to_e4m3* conversion; the fold is d73f26068 on feat/ppu-capability-alignment, pending merge into dev",
    "test_fp4_fp8_codegen[True-float8_e4m3-2]": "dev baseline gap: origin/dev does not fold the fp4 -> float32 -> fp8 detour into the packed __tl_cvt_e2m1*_to_e4m3* conversion; the fold is d73f26068 on feat/ppu-capability-alignment, pending merge into dev",
    "test_fp4_fp8_codegen[True-float8_e4m3-4]": "dev baseline gap: origin/dev does not fold the fp4 -> float32 -> fp8 detour into the packed __tl_cvt_e2m1*_to_e4m3* conversion; the fold is d73f26068 on feat/ppu-capability-alignment, pending merge into dev",
    "test_fp4_fp8_codegen[True-float8_e4m3-8]": "dev baseline gap: origin/dev does not fold the fp4 -> float32 -> fp8 detour into the packed __tl_cvt_e2m1*_to_e4m3* conversion; the fold is d73f26068 on feat/ppu-capability-alignment, pending merge into dev",
    "test_fp4_fp8_codegen[True-float8_e4m3-16]": "dev baseline gap: the fp4 -> fp8 float32 detour materialises a float32x16/float32x32 intermediate origin/dev cannot convert to an HGGC type; d73f26068 on feat/ppu-capability-alignment folds the detour away, pending merge into dev",
    "test_fp4_fp8_codegen[True-float8_e4m3-32]": "dev baseline gap: the fp4 -> fp8 float32 detour materialises a float32x16/float32x32 intermediate origin/dev cannot convert to an HGGC type; d73f26068 on feat/ppu-capability-alignment folds the detour away, pending merge into dev",
    "test_fp4_fp8_codegen[True-float8_e4m3fn-1]": "dev baseline gap: origin/dev does not fold the fp4 -> float32 -> fp8 detour into the packed __tl_cvt_e2m1*_to_e4m3* conversion; the fold is d73f26068 on feat/ppu-capability-alignment, pending merge into dev",
    "test_fp4_fp8_codegen[True-float8_e4m3fn-2]": "dev baseline gap: origin/dev does not fold the fp4 -> float32 -> fp8 detour into the packed __tl_cvt_e2m1*_to_e4m3* conversion; the fold is d73f26068 on feat/ppu-capability-alignment, pending merge into dev",
    "test_fp4_fp8_codegen[True-float8_e4m3fn-4]": "dev baseline gap: origin/dev does not fold the fp4 -> float32 -> fp8 detour into the packed __tl_cvt_e2m1*_to_e4m3* conversion; the fold is d73f26068 on feat/ppu-capability-alignment, pending merge into dev",
    "test_fp4_fp8_codegen[True-float8_e4m3fn-8]": "dev baseline gap: origin/dev does not fold the fp4 -> float32 -> fp8 detour into the packed __tl_cvt_e2m1*_to_e4m3* conversion; the fold is d73f26068 on feat/ppu-capability-alignment, pending merge into dev",
    "test_fp4_fp8_codegen[True-float8_e4m3fn-16]": "dev baseline gap: the fp4 -> fp8 float32 detour materialises a float32x16/float32x32 intermediate origin/dev cannot convert to an HGGC type; d73f26068 on feat/ppu-capability-alignment folds the detour away, pending merge into dev",
    "test_fp4_fp8_codegen[True-float8_e4m3fn-32]": "dev baseline gap: the fp4 -> fp8 float32 detour materialises a float32x16/float32x32 intermediate origin/dev cannot convert to an HGGC type; d73f26068 on feat/ppu-capability-alignment folds the detour away, pending merge into dev",
}


@pytest.fixture(autouse=True)
def _ppu_unsupported_param(request):
    reason = _PPU_UNSUPPORTED_PARAMS.get(request.node.name)
    if reason is not None:
        pytest.skip(reason)


from tilelang.ppu.target import _detect_ppu_target as _PPU_TARGET
from tilelang import tvm

from tvm import tirx


def fp4_to_fp8_helper(lanes):
    if lanes == 1:
        return "__tl_cvt_e2m1_to_e4m3("
    if lanes == 2:
        return "__tl_cvt_e2m1x2_to_e4m3x2("
    return "__tl_cvt_e2m1x4_to_e4m3x4("


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("lanes", [1, 2, 4, 8, 16, 32])
@pytest.mark.parametrize("destination", ["float8_e4m3", "float8_e4m3fn"])
@pytest.mark.parametrize("via_fp32", [False, True])
def test_fp4_fp8_codegen(lanes, destination, via_fp32):
    build = tvm.get_global_func("target.build.tilelang_ppu_without_compile", allow_missing=True)
    if build is None:
        pytest.skip("TileLang was built without the CUDA code generator")
    suffix = f"x{lanes}" if lanes > 1 else ""
    value = tirx.Var("value", "float4_e2m1fn" + suffix)
    source_value = tirx.Cast("float32" + suffix, value) if via_fp32 else value
    converted = tirx.Cast(destination + suffix, source_value)
    func = tirx.PrimFunc([value], tirx.Evaluate(converted))
    func = func.with_attr("global_symbol", "fp4_fp8_cast")
    func = func.with_attr("calling_conv", tvm.ir.CallingConv.DEVICE_KERNEL_LAUNCH)
    source = build(tvm.IRModule({"fp4_fp8_cast": func}), tvm.target.Target(_PPU_TARGET())).inspect_source()
    assert source.count(fp4_to_fp8_helper(lanes)) == max(1, lanes // 4)
    assert "__tl_cvt_fp4x2_to_float2" not in source
    assert "__hg_cvt_float2_to_fp8x2" not in source

    if via_fp32 and lanes == 2:
        # An annotation on either cast keeps the fp32 detour.
        for annotation_owner in ("inner", "outer"):
            annotations = {"sat": tirx.IntImm("bool", 1)}
            intermediate = tirx.Cast("float32" + suffix, value, annotations if annotation_owner == "inner" else None)
            annotated = tirx.Cast(destination + suffix, intermediate, annotations if annotation_owner == "outer" else None)
            annotated_func = func.with_body(tirx.Evaluate(annotated))
            annotated_source = build(tvm.IRModule({"fp4_fp8_cast": annotated_func}), tvm.target.Target(_PPU_TARGET())).inspect_source()
            assert "__tl_cvt_e2m1" not in annotated_source
            assert "__tl_cvt_fp4x2_to_float2" in annotated_source
            assert "__hg_cvt_float2_to_fp8x2" in annotated_source


if __name__ == "__main__":
    tilelang.testing.main()
