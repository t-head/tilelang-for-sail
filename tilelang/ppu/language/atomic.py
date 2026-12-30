from __future__ import annotations

from tvm.ir import Op

from tilelang import language as T
from tilelang.language import atomic as common_atomic
from tilelang.language.utils import _normalize_annotations, get_extent

_PPU_ATOMIC_DTYPES = frozenset(("int32", "uint32", "int64", "uint64", "float32", "float64"))
_PPU_ATOMIC_MEMORY_ORDERS = {
    "atomic_add": frozenset(common_atomic._MEMORY_ORDER_ID_MAP),
    "atomic_load": common_atomic._ATOMIC_LOAD_MEMORY_ORDERS,
    "atomic_store": common_atomic._ATOMIC_STORE_MEMORY_ORDERS,
}

__all__ = ["atomic_add", "atomic_load", "atomic_store"]


def _get_ppu_atomic_order_id(operation: str, dtype: object, memory_order: str, scope: str) -> int:
    if scope not in ("block", "system"):
        raise ValueError(f"Unsupported memory scope {scope!r}; expected one of: block, device, system")

    dtype_name = str(dtype)
    if (operation == "atomic_add" or scope == "system") and dtype_name not in _PPU_ATOMIC_DTYPES:
        supported = ", ".join(sorted(_PPU_ATOMIC_DTYPES))
        raise TypeError(
            f"PPU {scope}-scope {operation} does not support dtype {dtype_name!r}; expected 32/64-bit integers or floats: {supported}"
        )

    supported_orders = _PPU_ATOMIC_MEMORY_ORDERS[operation]
    if not isinstance(memory_order, str) or memory_order not in supported_orders:
        supported = ", ".join(sorted(supported_orders))
        raise ValueError(f"PPU {scope}-scope {operation} does not support memory_order={memory_order!r}; expected one of: {supported}")
    return common_atomic._MEMORY_ORDER_ID_MAP[memory_order]


def atomic_add(dst, value, memory_order=None, return_prev=False, annotations=None, scope="device", **kwargs):
    """For block scope, initialize global 64-bit integer counters before launch or with atomic_store."""
    if kwargs:
        raise NotImplementedError(f"Unsupported PPU atomic_add keyword arguments: {', '.join(kwargs)}")
    if scope == "device":
        return common_atomic.atomic_add(dst, value, memory_order, return_prev, annotations)
    memory_order_id = _get_ppu_atomic_order_id("atomic_add", dst.dtype, "relaxed" if memory_order is None else memory_order, scope)
    if get_extent(value) is not None or get_extent(dst) is not None:
        raise NotImplementedError(f"{scope} scope is supported only for scalar atomic_add")
    return T.call_intrin(
        dst.dtype if return_prev else "handle",
        Op.get("tl.ppu_atomic_add_ret_elem_op" if return_prev else "tl.ppu_atomic_add_elem_op"),
        T.access_ptr(dst, "rw"),
        value,
        memory_order_id,
        scope,
        annotations=_normalize_annotations(annotations),
    )


def atomic_load(src, memory_order="seq_cst", scope="device"):
    if scope == "device":
        return common_atomic.atomic_load(src, memory_order)
    memory_order_id = _get_ppu_atomic_order_id("atomic_load", src.dtype, memory_order, scope)
    return T.call_intrin(
        src.dtype,
        Op.get("tl.ppu_atomic_load_elem_op"),
        T.access_ptr(src, "r"),
        memory_order_id,
        scope,
    )


def atomic_store(dst, src, memory_order="seq_cst", scope="device"):
    if scope == "device":
        return common_atomic.atomic_store(dst, src, memory_order)
    memory_order_id = _get_ppu_atomic_order_id("atomic_store", dst.dtype, memory_order, scope)
    return T.call_intrin(
        "handle",
        Op.get("tl.ppu_atomic_store_elem_op"),
        T.access_ptr(dst, "w"),
        src,
        memory_order_id,
        scope,
    )
