"""PPU-specific language primitives for cache policies and AIU prefetch."""

from __future__ import annotations

import contextlib
from typing import Any, Literal

from tvm import DataType, tirx
from tvm.runtime import convert
from tvm.script.ir_builder import IRBuilder
from tvm.script.ir_builder import tirx as tirx_builder
from tvm.tirx import BufferLoad, BufferRegion, PrimExpr

from tilelang._typing import BufferLikeType, BufferLikeTypeTuple
from tilelang.language import async_copy as _common_async_copy
from tilelang.language import copy as _common_copy
from tilelang.language.utils import get_extent

_CACHED_ACCESS_BYTES = (1, 2, 4, 8, 16, 32)
_PPU_LOAD_CACHE_POLICIES = ("ca", "cr", "cg", "rt", "cs", "cv", "bl", "ba")
_PPU_ASYNC_LOAD_CACHE_POLICIES = ("ca", "cg")
_PPU_STORE_CACHE_POLICIES = ("wb", "cg", "wt", "cs", "bl", "ba")
_PPU_AIU_CACHE_OPS = ("cg", "rt", "cs", "bl", "ba")
_PPU_AIU_PREFETCH_BYTES = (0, 64, 128, 256)


def _get_physical_strides(buf: tirx.Buffer) -> list[PrimExpr | int]:
    """Return physical strides of *buf*, falling back to dense row-major strides."""
    if len(buf.strides) == len(buf.shape) and len(buf.strides) > 0:
        return list(buf.strides)
    strides: list[PrimExpr | int] = []
    acc: PrimExpr | int = 1
    for dim in reversed(buf.shape):
        strides.insert(0, acc)
        acc = acc * dim
    return strides


def _is_const_one(expr: PrimExpr | int) -> bool:
    return (isinstance(expr, int) and not isinstance(expr, bool) and expr == 1) or (isinstance(expr, tirx.IntImm) and int(expr.value) == 1)


def _validate_byte_addressable_elem_dtype(dtype_str: str, api_name: str, role: str) -> DataType:
    dt = DataType(dtype_str)
    if dt.lanes != 1:
        raise ValueError(f"{api_name} {role} requires a scalar element dtype, got {dtype_str}")
    if str(dt) == "bool" or dt.bits < 8 or dt.bits % 8 != 0:
        raise ValueError(f"{api_name} {role} requires a byte-addressable non-bool dtype (bits >= 8, multiple of 8), got {dtype_str}")
    return dt


def _validate_global_scope(buf: tirx.Buffer, api_name: str, role: str) -> None:
    if buf.scope() != "global":
        raise ValueError(f"{api_name} requires a global {role} buffer, got {buf.name} (scope={buf.scope()}).")


def _validate_and_to_vector_load(region: BufferRegion, api_name: str) -> tuple[BufferLoad, int, int]:
    """Validate physical contiguity of *region* and build a BufferLoad with Ramp."""
    if not region.region:
        raise ValueError(f"{api_name} received an empty BufferRegion.")
    elem_dt = _validate_byte_addressable_elem_dtype(str(region.buffer.dtype), api_name, "buffer")

    extents: list[int] = []
    for r in region.region:
        if not isinstance(r.extent, tirx.IntImm) or int(r.extent.value) <= 0:
            raise ValueError(f"{api_name} slice requires positive constant extents, got {r.extent}")
        extents.append(int(r.extent.value))

    phys_strides = _get_physical_strides(region.buffer)
    if len(phys_strides) != len(extents):
        raise ValueError(f"{api_name} region rank ({len(extents)}) does not match buffer rank ({len(phys_strides)}).")

    active_axes = [i for i, ext in enumerate(extents) if ext > 1]
    if len(active_axes) > 1:
        raise ValueError(f"{api_name} slice must be contiguous along a single unit-stride axis, got extents {extents}")
    if len(active_axes) == 1:
        axis = active_axes[0]
        if not _is_const_one(phys_strides[axis]):
            raise ValueError(f"{api_name} slice axis {axis} requires unit physical stride (1), got stride {phys_strides[axis]}")

    indices = [tirx.Ramp(r.min, 1, ext) if ext > 1 else r.min for r, ext in zip(region.region, extents)]
    total_elems = extents[active_axes[0]] if active_axes else 1
    total_bits = total_elems * elem_dt.bits * elem_dt.lanes
    if total_bits % 8 != 0:
        raise ValueError(f"{api_name} slice size must be whole bytes, got {total_bits} bits")
    return BufferLoad(region.buffer, indices), total_elems, total_bits // 8


def _cached_load(
    op_name: str,
    api_name: str,
    load_or_buf: BufferLikeType,
    index: PrimExpr | int | tuple | list | None = None,
) -> PrimExpr:
    if isinstance(load_or_buf, BufferLoad):
        _validate_global_scope(load_or_buf.buffer, api_name, "source")
        _validate_byte_addressable_elem_dtype(str(load_or_buf.buffer.dtype), api_name, "source")
        val_dt = DataType(load_or_buf.dtype)
        total_bits = val_dt.bits * val_dt.lanes
        if total_bits % 8 != 0 or (total_bits // 8) not in _CACHED_ACCESS_BYTES:
            raise ValueError(f"{api_name} load size must be 1, 2, 4, 8, 16, or 32 bytes, got {total_bits} bits")
        arg: PrimExpr = load_or_buf
        if val_dt.lanes > 1:
            arg = tirx.call_intrin(
                "handle",
                tirx.op.Op.get("tl.access_ptr"),
                load_or_buf,
                tirx.IntImm("int32", val_dt.lanes),
                tirx.IntImm("int32", 1),
            )
        return tirx.call_intrin(str(load_or_buf.dtype), tirx.op.Op.get(op_name), arg)
    if isinstance(load_or_buf, BufferRegion):
        _validate_global_scope(load_or_buf.buffer, api_name, "source")
        bl, total_elems, total_bytes = _validate_and_to_vector_load(load_or_buf, api_name)
        if total_bytes not in _CACHED_ACCESS_BYTES:
            raise ValueError(f"{api_name} slice size must be 1, 2, 4, 8, 16, or 32 bytes, got {total_bytes} bytes")
        arg = bl
        if total_elems > 1:
            arg = tirx.call_intrin(
                "handle",
                tirx.op.Op.get("tl.access_ptr"),
                bl,
                tirx.IntImm("int32", total_elems),
                tirx.IntImm("int32", 1),
            )
        return tirx.call_intrin(str(bl.dtype), tirx.op.Op.get(op_name), arg)
    if isinstance(load_or_buf, tirx.Buffer):
        if index is None:
            raise ValueError(f"{api_name}(Buffer, index) requires an index when passing a Buffer.")
        _validate_global_scope(load_or_buf, api_name, "source")
        elem_dt = _validate_byte_addressable_elem_dtype(str(load_or_buf.dtype), api_name, "source")
        if (elem_dt.bits // 8) not in _CACHED_ACCESS_BYTES:
            raise ValueError(f"{api_name} element size must be 1, 2, 4, 8, 16, or 32 bytes, got {elem_dt.bits} bits")
        indices = list(index) if isinstance(index, (list, tuple)) else [index]
        bl = BufferLoad(load_or_buf, indices)
        return tirx.call_intrin(str(load_or_buf.dtype), tirx.op.Op.get(op_name), bl)
    raise TypeError(f"{api_name} expects a BufferLoad, BufferRegion, or Buffer.")


def _cached_store(
    op_name: str,
    api_name: str,
    dst: BufferLikeType,
    value: PrimExpr | BufferRegion | int | float,
) -> PrimExpr:
    if not isinstance(dst, BufferLikeTypeTuple):
        raise TypeError(f"{api_name} expects a Buffer, BufferRegion, or BufferLoad. Got {type(dst)}: {dst}")

    dst_buf = dst if isinstance(dst, tirx.Buffer) else dst.buffer
    _validate_global_scope(dst_buf, api_name, "destination")
    dst_elem_dt = _validate_byte_addressable_elem_dtype(str(dst_buf.dtype), api_name, "destination")
    dst_elem_bits = dst_elem_dt.bits * dst_elem_dt.lanes

    region_info: tuple[BufferLoad, int, int] | None = None
    if isinstance(dst, BufferRegion):
        region_info = _validate_and_to_vector_load(dst, api_name)
        is_single_scalar_dst = region_info[1] == 1
    else:
        is_single_scalar_dst = True

    if isinstance(value, BufferRegion):
        val_expr, _, _ = _validate_and_to_vector_load(value, api_name)
    elif isinstance(value, PrimExpr):
        val_expr = value
    elif isinstance(value, (bool, int, float)):
        if is_single_scalar_dst and dst_elem_dt.lanes == 1:
            val_expr = tirx.const(value, str(dst_elem_dt))
        else:
            val_expr = tirx.const(value)
    else:
        converted = convert(value)
        if isinstance(converted, PrimExpr):
            val_expr = converted
        elif isinstance(converted, (bool, int, float)):
            if is_single_scalar_dst and dst_elem_dt.lanes == 1:
                val_expr = tirx.const(converted, str(dst_elem_dt))
            else:
                val_expr = tirx.const(converted)
        else:
            raise TypeError(f"{api_name} value must be a PrimExpr, BufferRegion, int, or float. Got {type(value)}: {value}")

    val_dt = DataType(val_expr.dtype)
    if str(val_dt).startswith("bool") or val_dt.bits < 8 or val_dt.bits % 8 != 0:
        raise ValueError(f"{api_name} value requires a byte-addressable non-bool dtype (bits >= 8, multiple of 8), got {val_expr.dtype}")
    if is_single_scalar_dst and dst_elem_dt.lanes == 1 and val_dt.lanes == 1 and str(dst_elem_dt) != str(val_expr.dtype):
        val_expr = tirx.Cast(str(dst_elem_dt), val_expr)
        val_dt = DataType(val_expr.dtype)

    total_bits = val_dt.bits * val_dt.lanes
    if total_bits % 8 != 0 or (total_bits // 8) not in _CACHED_ACCESS_BYTES:
        raise ValueError(f"{api_name} value size must be 1, 2, 4, 8, 16, or 32 bytes, got {total_bits} bits")
    val_bytes = total_bits // 8

    if region_info is not None:
        base_load, store_elems, dst_bytes = region_info
        if dst_bytes != val_bytes:
            raise ValueError(f"{api_name} destination slice size ({dst_bytes} bytes) does not match value size ({val_bytes} bytes).")
    elif isinstance(dst, BufferLoad):
        if total_bits == dst_elem_bits:
            base_load = dst
            store_elems = 1
        elif total_bits > dst_elem_bits and total_bits % dst_elem_bits == 0:
            store_elems = total_bits // dst_elem_bits
            phys_strides = _get_physical_strides(dst_buf)
            if not phys_strides or not _is_const_one(phys_strides[-1]):
                raise ValueError(
                    f"{api_name} multi-element store from BufferLoad requires unit innermost "
                    f"physical stride (1), got {phys_strides[-1] if phys_strides else None}."
                )
            indices = list(dst.indices)
            indices[-1] = tirx.Ramp(indices[-1], 1, store_elems)
            base_load = BufferLoad(dst_buf, indices)
        else:
            raise ValueError(f"{api_name} value size ({val_bytes} bytes) is incompatible with destination element dtype {dst_buf.dtype}.")
    else:
        if total_bits < dst_elem_bits or total_bits % dst_elem_bits != 0:
            raise ValueError(f"{api_name} value size ({val_bytes} bytes) is incompatible with destination element dtype {dst_buf.dtype}.")
        store_elems = total_bits // dst_elem_bits
        idx_dtype = str(dst_buf.shape[0].dtype) if len(dst_buf.shape) > 0 else "int32"
        indices = [tirx.IntImm(idx_dtype, 0) for _ in dst_buf.shape]
        if store_elems > 1:
            phys_strides = _get_physical_strides(dst_buf)
            if not phys_strides or not _is_const_one(phys_strides[-1]):
                raise ValueError(
                    f"{api_name} multi-element store to Buffer requires unit innermost "
                    f"physical stride (1), got {phys_strides[-1] if phys_strides else None}."
                )
            if isinstance(dst_buf.shape[-1], tirx.IntImm) and int(dst_buf.shape[-1].value) < store_elems:
                raise ValueError(f"{api_name} store of {store_elems} elements exceeds destination innermost dimension {dst_buf.shape[-1]}.")
            indices[-1] = tirx.Ramp(indices[-1], 1, store_elems)
        base_load = BufferLoad(dst_buf, indices)

    ptr = tirx.call_intrin(
        "handle",
        tirx.op.Op.get("tl.access_ptr"),
        base_load,
        tirx.IntImm("int32", store_elems),
        tirx.IntImm("int32", 2),
    )
    return tirx.call_intrin("handle", tirx.op.Op.get(op_name), ptr, val_expr)


def __ldg(load_or_buf: BufferLikeType, index: PrimExpr | int | None = None) -> PrimExpr:
    """PPU explicit global load with `.cr` read-only cache policy (`kp1`)."""
    return _cached_load("tl.ppu.__ldg", "tl_ppu.__ldg", load_or_buf, index)


def __ldcv(load_or_buf: BufferLikeType, index: PrimExpr | int | None = None) -> PrimExpr:
    """PPU explicit global load with `.cv` cache policy (`kp3`)."""
    return _cached_load("tl.ppu.__ldcv", "tl_ppu.__ldcv", load_or_buf, index)


def __ldcg(load_or_buf: BufferLikeType, index: PrimExpr | int | None = None) -> PrimExpr:
    """PPU explicit global load with `.cg` cache policy (`kp2`)."""
    return _cached_load("tl.ppu.__ldcg", "tl_ppu.__ldcg", load_or_buf, index)


def __ldcs(load_or_buf: BufferLikeType, index: PrimExpr | int | None = None) -> PrimExpr:
    """PPU explicit global load with `.cs` streaming cache policy (`kp4`)."""
    return _cached_load("tl.ppu.__ldcs", "tl_ppu.__ldcs", load_or_buf, index)


def __ldca(load_or_buf: BufferLikeType, index: PrimExpr | int | None = None) -> PrimExpr:
    """PPU explicit global load with `.ca` cache-all policy (`kp0`)."""
    return _cached_load("tl.ppu.__ldca", "tl_ppu.__ldca", load_or_buf, index)


def __stwt(dst: BufferLikeType, value: PrimExpr | BufferRegion | int | float) -> PrimExpr:
    """PPU explicit global store with `.wt` write-through policy (`kp3`)."""
    return _cached_store("tl.ppu.__stwt", "tl_ppu.__stwt", dst, value)


def __stcg(dst: BufferLikeType, value: PrimExpr | BufferRegion | int | float) -> PrimExpr:
    """PPU explicit global store with `.cg` global-cache policy (`kp2`)."""
    return _cached_store("tl.ppu.__stcg", "tl_ppu.__stcg", dst, value)


def __stcs(dst: BufferLikeType, value: PrimExpr | BufferRegion | int | float) -> PrimExpr:
    """PPU explicit global store with `.cs` streaming policy (`kp4`)."""
    return _cached_store("tl.ppu.__stcs", "tl_ppu.__stcs", dst, value)


def __stwb(dst: BufferLikeType, value: PrimExpr | BufferRegion | int | float) -> PrimExpr:
    """PPU explicit global store with `.wb` write-back policy (`kp0`)."""
    return _cached_store("tl.ppu.__stwb", "tl_ppu.__stwb", dst, value)


def _is_scalar_buffer_load(arg: BufferLikeType) -> bool:
    return get_extent(arg) is None and isinstance(arg, tirx.BufferLoad)


def _normalize_string_annotation(val: Any, name: str) -> tirx.StringImm:
    if isinstance(val, tirx.StringImm):
        return val
    if isinstance(val, str):
        return tirx.StringImm(val)
    raise TypeError(f"{name} annotation must be a string, got {val!r}")


def _lower_scalar_ppu_copy(
    src: tirx.BufferLoad,
    dst: tirx.BufferLoad,
    ann: dict[str, Any],
) -> tirx.Stmt | None:
    """Keep scalar BufferLoad->BufferLoad copies per-thread while honoring PPU cache policies."""
    if "aiu_prefetch" in ann:
        raise ValueError("tl_ppu.copy aiu_prefetch is not supported for scalar element copies.")

    store_pol = ann.get("store_cache_policy")
    if store_pol is not None:
        store_pol = _normalize_string_annotation(store_pol, "store_cache_policy")
        pol_str = str(store_pol.value)
        if pol_str not in _PPU_STORE_CACHE_POLICIES:
            raise ValueError(f'Unsupported store_cache_policy="{pol_str}". Expected one of: "wb", "cg", "wt", "cs", "bl", "ba".')
        if dst.buffer.scope() != "global":
            raise ValueError(
                f'store_cache_policy="{pol_str}" requires a global destination buffer, '
                f"got dst={dst.buffer.name} (scope={dst.buffer.scope()})."
            )

    load_pol = ann.get("load_cache_policy")
    if load_pol is not None:
        load_pol = _normalize_string_annotation(load_pol, "load_cache_policy")
        pol_str = str(load_pol.value)
        if pol_str not in _PPU_LOAD_CACHE_POLICIES:
            raise ValueError(f'Unsupported load_cache_policy="{pol_str}". Expected one of: "ca", "cr", "cg", "rt", "cs", "cv", "bl", "ba".')
        if src.buffer.scope() != "global":
            raise ValueError(
                f'load_cache_policy="{pol_str}" requires a global source buffer, got src={src.buffer.name} (scope={src.buffer.scope()}).'
            )

    if load_pol is None and store_pol is None:
        return tirx.BufferStore(dst.buffer, src, dst.indices)

    if IRBuilder.is_in_scope():
        with contextlib.ExitStack() as stack:
            if load_pol is not None:
                stack.enter_context(tirx_builder.attr(src.buffer.data, "tl.ppu_load_cache_policy", load_pol))
            if store_pol is not None:
                stack.enter_context(tirx_builder.attr(dst.buffer.data, "tl.ppu_store_cache_policy", store_pol))
            tirx_builder.buffer_store(dst.buffer, src, dst.indices)
        return None

    stmt: tirx.Stmt = tirx.BufferStore(dst.buffer, src, dst.indices)
    if store_pol is not None:
        stmt = tirx.AttrStmt(dst.buffer.data, "tl.ppu_store_cache_policy", store_pol, stmt)
    if load_pol is not None:
        stmt = tirx.AttrStmt(src.buffer.data, "tl.ppu_load_cache_policy", load_pol, stmt)
    return stmt


def copy(
    src: BufferLikeType,
    dst: BufferLikeType,
    *,
    coalesced_width: int | None = None,
    disable_tma: bool = False,
    eviction_policy: Literal["evict_normal", "evict_first", "evict_last"] | None = None,
    load_cache_policy: Literal["ca", "cr", "cg", "rt", "cs", "cv", "bl", "ba"] | None = None,
    store_cache_policy: Literal["wb", "cg", "wt", "cs", "bl", "ba"] | None = None,
    aiu_prefetch: Literal[0, 64, 128, 256] | None = None,
    prefer_instruction: str | None = None,
    annotations: dict | None = None,
    loop_layout: Any | None = None,
) -> tirx.PrimExpr | tirx.Stmt | None:
    """PPU-aware wrapper around ``T.copy`` passing PPU cache/prefetch options via annotations."""
    ann = annotations.copy() if annotations else {}

    if "load_cache_policy" not in ann and load_cache_policy is not None:
        ann["load_cache_policy"] = load_cache_policy
    if "load_cache_policy" in ann:
        ann["load_cache_policy"] = _normalize_string_annotation(ann["load_cache_policy"], "load_cache_policy")

    if "store_cache_policy" not in ann and store_cache_policy is not None:
        ann["store_cache_policy"] = store_cache_policy
    if "store_cache_policy" in ann:
        ann["store_cache_policy"] = _normalize_string_annotation(ann["store_cache_policy"], "store_cache_policy")

    if "aiu_prefetch" not in ann and aiu_prefetch is not None:
        ann["aiu_prefetch"] = aiu_prefetch
    if "aiu_prefetch" in ann:
        pref_val = ann["aiu_prefetch"]
        if isinstance(pref_val, tirx.IntImm):
            pref_int = int(pref_val.value)
        elif isinstance(pref_val, int) and not isinstance(pref_val, bool):
            pref_int = pref_val
        else:
            raise TypeError(f"aiu_prefetch must be a compile-time int (0, 64, 128, or 256), got {pref_val!r}")
        if pref_int not in _PPU_AIU_PREFETCH_BYTES:
            raise ValueError(f"aiu_prefetch must be 0, 64, 128, or 256, got {pref_int}")
        ann["aiu_prefetch"] = tirx.IntImm("int32", pref_int)

    if (
        _is_scalar_buffer_load(src)
        and _is_scalar_buffer_load(dst)
        and ("load_cache_policy" in ann or "store_cache_policy" in ann or "aiu_prefetch" in ann)
    ):
        return _lower_scalar_ppu_copy(src, dst, ann)

    return _common_copy(
        src,
        dst,
        coalesced_width=coalesced_width,
        disable_tma=disable_tma,
        eviction_policy=eviction_policy,
        prefer_instruction=prefer_instruction,
        annotations=ann if ann else None,
        loop_layout=loop_layout,
    )


def async_copy(
    src: BufferLikeType,
    dst: BufferLikeType,
    *,
    coalesced_width: int | None = None,
    load_cache_policy: Literal["ca", "cg"] | None = None,
    annotations: dict | None = None,
    loop_layout: Any | None = None,
) -> tirx.PrimExpr | tirx.Stmt | None:
    """PPU-aware wrapper around ``T.async_copy`` passing PPU cache policy via annotations."""
    ann = annotations.copy() if annotations else {}

    if "load_cache_policy" not in ann and load_cache_policy is not None:
        ann["load_cache_policy"] = load_cache_policy
    if "load_cache_policy" in ann:
        ann["load_cache_policy"] = _normalize_string_annotation(ann["load_cache_policy"], "load_cache_policy")
        pol_str = str(ann["load_cache_policy"].value)
        if pol_str not in _PPU_ASYNC_LOAD_CACHE_POLICIES:
            raise ValueError(f'tl_ppu.async_copy only supports load_cache_policy "ca" or "cg", got "{pol_str}".')

    if (
        _is_scalar_buffer_load(src)
        and _is_scalar_buffer_load(dst)
        and ("load_cache_policy" in ann or "store_cache_policy" in ann or "aiu_prefetch" in ann)
    ):
        raise ValueError(
            "tl_ppu.async_copy does not support scalar BufferLoad->BufferLoad copies with cache policies; "
            "use a contiguous >=4-byte region for cp.async or tl_ppu.copy for synchronous scalar cached copies."
        )

    return _common_async_copy(
        src,
        dst,
        coalesced_width=coalesced_width,
        annotations=ann if ann else None,
        loop_layout=loop_layout,
    )


def ppu_aiu_load(
    smem_ptr: PrimExpr,
    gmem_ptr: PrimExpr,
    dim_c: int | PrimExpr,
    dim_w: int | PrimExpr,
    cube_c: int,
    cube_w: int,
    stride_w_bytes: int | PrimExpr,
    start_c: int | PrimExpr,
    start_w: int | PrimExpr,
    swzl_mode: int,
    is_swizzle: bool | int = 1,
    prefetch_bytes: Literal[0, 64, 128, 256] | None = None,
    cache_op: Literal["cg", "rt", "cs", "bl", "ba"] | None = None,
) -> PrimExpr:
    """PPU AIU load intrinsic with optional LLC prefetch and cache operator annotations."""
    ann: dict[str, Any] = {"no_implicit_async_commit_wait": tirx.IntImm("int32", 1)}

    if prefetch_bytes is not None:
        if isinstance(prefetch_bytes, bool) or not isinstance(prefetch_bytes, int):
            raise TypeError(f"ppu_aiu_load prefetch_bytes must be a compile-time int, got {prefetch_bytes!r}")
        if prefetch_bytes not in _PPU_AIU_PREFETCH_BYTES:
            raise ValueError(f"ppu_aiu_load prefetch_bytes must be 0, 64, 128, or 256, got {prefetch_bytes}")
        ann["aiu_prefetch"] = tirx.IntImm("int32", prefetch_bytes)

    if cache_op is not None:
        if not isinstance(cache_op, str):
            raise TypeError(f"ppu_aiu_load cache_op must be a compile-time string, got {cache_op!r}")
        if cache_op not in _PPU_AIU_CACHE_OPS:
            raise ValueError(f'ppu_aiu_load cache_op must be "cg", "rt", "cs", "bl", or "ba", got {cache_op!r}')
        ann["cache_op"] = tirx.StringImm(cache_op)

    return tirx.call_intrin(
        "handle",
        tirx.op.Op.get("tl.ppu_aiu_load"),
        smem_ptr,
        gmem_ptr,
        dim_c,
        dim_w,
        cube_c,
        cube_w,
        stride_w_bytes,
        start_c,
        start_w,
        swzl_mode,
        is_swizzle,
        annotations=ann,
    )


__all__ = [
    "__ldg",
    "__ldcv",
    "__ldcg",
    "__ldcs",
    "__ldca",
    "__stwt",
    "__stcg",
    "__stcs",
    "__stwb",
    "copy",
    "async_copy",
    "ppu_aiu_load",
]
