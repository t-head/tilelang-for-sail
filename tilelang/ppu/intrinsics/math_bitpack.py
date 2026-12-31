"""PPU-isolated fast math, NaN-propagating min/max, and bit-packing intrinsics."""

from __future__ import annotations

from tvm import tirx
from tvm.tirx import PrimExpr

_SUPPORTED_MAX_MIN_NAN_HALF_LANES = (1, 2, 4, 6, 8, 12, 16)
_SUPPORTED_MAX_MIN_NAN_DTYPES = frozenset(
    {"float32"}
    | {base if lanes == 1 else f"{base}x{lanes}" for base in ("float16", "bfloat16") for lanes in _SUPPORTED_MAX_MIN_NAN_HALF_LANES}
)


def _reject_bool_or_str(value: object, api_name: str, expected: str, label: str = "") -> None:
    prefix = f"{api_name} {label}".strip()
    if isinstance(value, bool):
        raise TypeError(f"{prefix} does not accept bool, got {value!r}")
    if isinstance(value, (str, bytes)):
        raise TypeError(f"{prefix} expected {expected}, got {type(value)}")


def _as_uint32_arg(value: int | PrimExpr, api_name: str, arg_name: str) -> PrimExpr:
    label = f"argument '{arg_name}'"
    _reject_bool_or_str(value, api_name, "int or PrimExpr", label)
    if isinstance(value, int):
        if value < -0x80000000 or value > 0xFFFFFFFF:
            raise ValueError(f"{api_name} {label} integer out of 32-bit range: {value}")
        return tirx.const(value & 0xFFFFFFFF, "uint32")
    expr = tirx.convert(value)
    if not isinstance(expr, PrimExpr):
        raise TypeError(f"{api_name} {label} expected int or PrimExpr, got {type(value)}")
    if str(expr.dtype) not in ("int32", "uint32"):
        raise ValueError(f"{api_name} {label} requires a 32-bit scalar integer dtype, got '{expr.dtype}'")
    return expr


def _validate_scalar_f32_arg(x: PrimExpr | float | int, api_name: str) -> PrimExpr:
    _reject_bool_or_str(x, api_name, "PrimExpr or numeric scalar")
    if isinstance(x, (int, float)):
        return tirx.const(float(x), "float32")
    expr = tirx.convert(x)
    if not isinstance(expr, PrimExpr):
        raise TypeError(f"{api_name} expected PrimExpr, got {type(x)}")
    if str(expr.dtype) != "float32":
        raise ValueError(f"{api_name} requires scalar 'float32', got '{expr.dtype}'")
    return expr


def _validate_max_min_nan_dtype(dtype_str: str, api_name: str) -> None:
    if dtype_str in _SUPPORTED_MAX_MIN_NAN_DTYPES:
        return
    raise ValueError(
        f"{api_name} does not support dtype '{dtype_str}' on PPU "
        f"(supported: scalar float32/float16/bfloat16 and packed float16/bfloat16 with lanes in "
        f"{list(_SUPPORTED_MAX_MIN_NAN_HALF_LANES)})"
    )


def _normalize_max_min_nan_args(
    x: PrimExpr | float | int,
    y: PrimExpr | float | int,
    api_name: str,
) -> tuple[PrimExpr, PrimExpr]:
    for arg in (x, y):
        _reject_bool_or_str(arg, api_name, "PrimExpr or numeric scalar")
    if isinstance(x, (int, float)) and isinstance(y, (int, float)):
        return tirx.const(float(x), "float32"), tirx.const(float(y), "float32")
    if isinstance(x, PrimExpr) and isinstance(y, (int, float)):
        _validate_max_min_nan_dtype(str(x.dtype), api_name)
        return x, tirx.const(y, x.dtype)
    if isinstance(y, PrimExpr) and isinstance(x, (int, float)):
        _validate_max_min_nan_dtype(str(y.dtype), api_name)
        return tirx.const(x, y.dtype), y
    x = tirx.convert(x)
    y = tirx.convert(y)
    if not isinstance(x, PrimExpr) or not isinstance(y, PrimExpr):
        raise TypeError(f"{api_name} expected PrimExpr or numeric scalar, got ({type(x)}, {type(y)})")
    if x.dtype != y.dtype:
        raise ValueError(f"Mismatched operand dtypes: {x.dtype} vs {y.dtype}")
    _validate_max_min_nan_dtype(str(x.dtype), api_name)
    return x, y


def fast_exp2(x: PrimExpr | float | int) -> PrimExpr:
    """PPU approximate base-2 exponential (``__exp2f`` -> ``v.exp2.f32``)."""
    x = _validate_scalar_f32_arg(x, "tl_ppu.fast_exp2")
    return tirx.call_intrin(x.dtype, tirx.op.Op.get("tl.ppu.fast_exp2"), x)


def fast_tanh(x: PrimExpr | float | int) -> PrimExpr:
    """PPU approximate hyperbolic tangent (``__ppu_tanhf``)."""
    x = _validate_scalar_f32_arg(x, "tl_ppu.fast_tanh")
    return tirx.call_intrin(x.dtype, tirx.op.Op.get("tl.ppu.fast_tanh"), x)


def max_nan(x: PrimExpr | float | int, y: PrimExpr | float | int) -> PrimExpr:
    """Element-wise maximum propagating NaN (``__hmax_nan`` / ``__hmax2_nan`` on fp16/bf16)."""
    x, y = _normalize_max_min_nan_args(x, y, "tl_ppu.max_nan")
    return tirx.call_intrin(x.dtype, tirx.op.Op.get("tl.max_nan"), x, y)


def min_nan(x: PrimExpr | float | int, y: PrimExpr | float | int) -> PrimExpr:
    """Element-wise minimum propagating NaN (``__hmin_nan`` / ``__hmin2_nan`` on fp16/bf16)."""
    x, y = _normalize_max_min_nan_args(x, y, "tl_ppu.min_nan")
    return tirx.call_intrin(x.dtype, tirx.op.Op.get("tl.min_nan"), x, y)


def byte_perm(a: int | PrimExpr, b: int | PrimExpr, sel: int | PrimExpr) -> PrimExpr:
    """Permute bytes from two 32-bit integers on PPU (``__byte_perm``)."""
    return tirx.call_intrin(
        "uint32",
        tirx.op.Op.get("tl.ppu.byte_perm"),
        _as_uint32_arg(a, "tl_ppu.byte_perm", "a"),
        _as_uint32_arg(b, "tl_ppu.byte_perm", "b"),
        _as_uint32_arg(sel, "tl_ppu.byte_perm", "sel"),
    )


def vmaxu2(a: int | PrimExpr, b: int | PrimExpr) -> PrimExpr:
    """Packed 16-bit unsigned integer lane-wise maximum on PPU (``__vmaxu2``)."""
    return tirx.call_intrin(
        "uint32",
        tirx.op.Op.get("tl.ppu.vmaxu2"),
        _as_uint32_arg(a, "tl_ppu.vmaxu2", "a"),
        _as_uint32_arg(b, "tl_ppu.vmaxu2", "b"),
    )


__all__ = [
    "byte_perm",
    "fast_exp2",
    "fast_tanh",
    "max_nan",
    "min_nan",
    "vmaxu2",
]
