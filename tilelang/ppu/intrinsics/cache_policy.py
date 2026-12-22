"""PPU-specific global memory cache-policy intrinsics and copy annotation helpers.

Bounds safety guarantees single-access memory safety (no out-of-bounds global
load or store is issued), matching common ``LegalizeSafeMemoryAccess``. For
indirect gathers (e.g. ``tl_ppu.__ldcv(X[idx[tx], 0:4])``), callers that want
the entire gather expression to yield a safe value when ``idx[tx]`` is out of
bounds must wrap the gather in an explicit ``if`` guard rather than relying on
whether the load is passed directly to ``tl_ppu.__st*`` or bound to a local
variable.
"""

from __future__ import annotations

from typing import Any, Literal

from tvm import DataType, tirx
from tvm.runtime import convert
from tvm.tirx import BufferLoad, BufferRegion, PrimExpr

from tilelang._typing import BufferLikeType, BufferLikeTypeTuple

_CACHED_ACCESS_BYTES = (1, 2, 4, 8, 16, 32)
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
    if str(dt) == "bool" or dt.bits not in (8, 16, 32, 64):
        raise ValueError(f"{api_name} {role} requires a byte-addressable non-bool dtype (8/16/32/64-bit), got {dtype_str}")
    return dt


def _validate_cached_access_dtype(dt: DataType, api_name: str, role: str) -> int:
    """Validate that *dt* is a representable PPU cached access type and return its byte size."""
    if str(dt).startswith("bool") or dt.bits not in (8, 16, 32, 64):
        raise ValueError(f"{api_name} {role} requires a byte-addressable non-bool dtype (8/16/32/64-bit), got {dt}")
    if str(dt).startswith(("int16", "uint16")) and dt.lanes > 8:
        raise ValueError(f"{api_name} {role} does not support {dt} (int16/uint16 vectors support at most 8 lanes on PPU)")
    total_bits = dt.bits * dt.lanes
    if total_bits % 8 != 0 or (total_bits // 8) not in _CACHED_ACCESS_BYTES:
        raise ValueError(f"{api_name} {role} size must be 1, 2, 4, 8, 16, or 32 bytes, got {total_bits} bits")
    return total_bits // 8


def _validate_vector_buffer_load(bl: BufferLoad, api_name: str, role: str) -> tuple[int, int]:
    """Validate a multi-lane BufferLoad has a single unit-stride Ramp axis on a unit-stride dimension."""
    val_dt = DataType(bl.dtype)
    total_bytes = _validate_cached_access_dtype(val_dt, api_name, role)
    if val_dt.lanes == 1:
        return 1, total_bytes
    phys_strides = _get_physical_strides(bl.buffer)
    if len(phys_strides) != len(bl.indices):
        raise ValueError(f"{api_name} {role} index rank ({len(bl.indices)}) does not match buffer rank ({len(phys_strides)}).")
    ramp_axes = [i for i, idx in enumerate(bl.indices) if isinstance(idx, tirx.Ramp)]
    if len(ramp_axes) != 1:
        raise ValueError(f"{api_name} {role} vector BufferLoad must have a single Ramp axis, got {bl.indices}")
    axis = ramp_axes[0]
    ramp = bl.indices[axis]
    if not _is_const_one(ramp.stride) or not _is_const_one(phys_strides[axis]):
        raise ValueError(f"{api_name} {role} vector BufferLoad requires unit ramp and physical stride (1), got {ramp}")
    if not isinstance(ramp.lanes, tirx.IntImm) or int(ramp.lanes.value) != val_dt.lanes:
        raise ValueError(f"{api_name} {role} vector BufferLoad requires fixed Ramp lanes matching value lanes ({val_dt.lanes}), got {ramp}")
    for i, idx in enumerate(bl.indices):
        if i == axis:
            continue
        if DataType(idx.dtype).lanes != 1 and not (isinstance(idx, tirx.Broadcast) and DataType(idx.value.dtype).lanes == 1):
            raise ValueError(
                f"{api_name} {role} vector BufferLoad requires scalar or Broadcast indices on non-Ramp axes, got {idx} on axis {i}"
            )
    return val_dt.lanes, total_bytes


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
    if not isinstance(load_or_buf, BufferLikeTypeTuple):
        raise TypeError(f"{api_name} expects a BufferLoad, BufferRegion, or Buffer.")

    src_buf = load_or_buf if isinstance(load_or_buf, tirx.Buffer) else load_or_buf.buffer
    if isinstance(load_or_buf, tirx.Buffer) and index is None:
        raise ValueError(f"{api_name}(Buffer, index) requires an index when passing a Buffer.")
    _validate_global_scope(src_buf, api_name, "source")
    _validate_byte_addressable_elem_dtype(str(src_buf.dtype), api_name, "source")

    if isinstance(load_or_buf, BufferLoad):
        if load_or_buf.predicate is not None:
            raise ValueError(f"{api_name} does not support predicated BufferLoad operands; use an explicit if guard instead.")
        bl = load_or_buf
        total_elems, _ = _validate_vector_buffer_load(bl, api_name, "load")
    elif isinstance(load_or_buf, BufferRegion):
        bl, total_elems, _ = _validate_and_to_vector_load(load_or_buf, api_name)
        _validate_cached_access_dtype(DataType(bl.dtype), api_name, "slice")
    else:
        indices = list(index) if isinstance(index, (list, tuple)) else [index]
        bl = BufferLoad(load_or_buf, indices)
        total_elems, _ = _validate_vector_buffer_load(bl, api_name, "load")

    arg: PrimExpr = bl
    if total_elems > 1:
        arg = tirx.call_intrin(
            "handle",
            tirx.op.Op.get("tl.access_ptr"),
            bl,
            tirx.IntImm("int32", total_elems),
            tirx.IntImm("int32", 1),
        )
    return tirx.call_intrin(str(bl.dtype), tirx.op.Op.get(op_name), arg)


def _cached_store(
    op_name: str,
    api_name: str,
    dst: BufferLikeType,
    value: PrimExpr | BufferRegion | int | float,
) -> PrimExpr:
    if not isinstance(dst, BufferLikeTypeTuple):
        raise TypeError(f"{api_name} expects a Buffer, BufferRegion, or BufferLoad. Got {type(dst)}: {dst}")
    if isinstance(dst, BufferLoad) and dst.predicate is not None:
        raise ValueError(f"{api_name} does not support predicated BufferLoad destinations; use an explicit if guard instead.")

    dst_buf = dst if isinstance(dst, tirx.Buffer) else dst.buffer
    _validate_global_scope(dst_buf, api_name, "destination")
    dst_elem_dt = _validate_byte_addressable_elem_dtype(str(dst_buf.dtype), api_name, "destination")
    dst_elem_bits = dst_elem_dt.bits

    region_info: tuple[BufferLoad, int, int] | None = None
    vec_dst_info: tuple[int, int] | None = None
    if isinstance(dst, BufferRegion):
        region_info = _validate_and_to_vector_load(dst, api_name)
        is_single_scalar_dst = region_info[1] == 1
    elif isinstance(dst, BufferLoad) and DataType(dst.dtype).lanes > 1:
        vec_dst_info = _validate_vector_buffer_load(dst, api_name, "destination")
        is_single_scalar_dst = False
    else:
        is_single_scalar_dst = True

    if isinstance(value, BufferRegion):
        val_expr, _, _ = _validate_and_to_vector_load(value, api_name)
    else:
        raw_val = value if isinstance(value, (PrimExpr, bool, int, float)) else convert(value)
        if isinstance(raw_val, PrimExpr):
            val_expr = raw_val
        elif isinstance(raw_val, bool):
            raise TypeError(f"{api_name} does not accept Python bool literal {raw_val!r} as a store value.")
        elif isinstance(raw_val, (int, float)):
            if not is_single_scalar_dst:
                raise TypeError(
                    f"{api_name} does not accept untyped Python scalar literal {raw_val!r} "
                    "for a multi-element destination; pass an explicitly typed vector expression."
                )
            val_expr = tirx.const(raw_val, str(dst_elem_dt))
        else:
            raise TypeError(f"{api_name} value must be a PrimExpr, BufferRegion, int, or float. Got {type(value)}: {value}")

    val_dt = DataType(val_expr.dtype)
    if str(val_dt).startswith("bool") or val_dt.bits not in (8, 16, 32, 64):
        raise ValueError(f"{api_name} value requires a byte-addressable non-bool dtype (8/16/32/64-bit), got {val_expr.dtype}")
    if is_single_scalar_dst and val_dt.lanes == 1 and str(dst_elem_dt) != str(val_expr.dtype):
        val_expr = tirx.Cast(str(dst_elem_dt), val_expr)
        val_dt = DataType(val_expr.dtype)

    val_bytes = _validate_cached_access_dtype(val_dt, api_name, "value")
    total_bits = val_bytes * 8

    if region_info is not None:
        base_load, store_elems, dst_bytes = region_info
        if dst_bytes != val_bytes:
            raise ValueError(f"{api_name} destination slice size ({dst_bytes} bytes) does not match value size ({val_bytes} bytes).")
    elif vec_dst_info is not None:
        store_elems, dst_bytes = vec_dst_info
        if dst_bytes != val_bytes:
            raise ValueError(f"{api_name} destination vector size ({dst_bytes} bytes) does not match value size ({val_bytes} bytes).")
        base_load = dst
    else:
        if total_bits < dst_elem_bits or total_bits % dst_elem_bits != 0:
            raise ValueError(f"{api_name} value size ({val_bytes} bytes) is incompatible with destination element dtype {dst_buf.dtype}.")
        store_elems = total_bits // dst_elem_bits
        if isinstance(dst, BufferLoad):
            indices = list(dst.indices)
        else:
            idx_dtype = str(dst_buf.shape[0].dtype) if len(dst_buf.shape) > 0 else "int32"
            indices = [tirx.IntImm(idx_dtype, 0) for _ in dst_buf.shape]
        if store_elems > 1:
            phys_strides = _get_physical_strides(dst_buf)
            if not phys_strides or not _is_const_one(phys_strides[-1]):
                raise ValueError(
                    f"{api_name} multi-element store requires unit innermost "
                    f"physical stride (1), got {phys_strides[-1] if phys_strides else None}."
                )
            if isinstance(dst, tirx.Buffer) and isinstance(dst_buf.shape[-1], tirx.IntImm) and int(dst_buf.shape[-1].value) < store_elems:
                raise ValueError(f"{api_name} store of {store_elems} elements exceeds destination innermost dimension {dst_buf.shape[-1]}.")
            indices[-1] = tirx.Ramp(indices[-1], 1, store_elems)
        base_load = dst if (isinstance(dst, BufferLoad) and store_elems == 1) else BufferLoad(dst_buf, indices)

    ptr = tirx.call_intrin(
        "handle",
        tirx.op.Op.get("tl.access_ptr"),
        base_load,
        tirx.IntImm("int32", store_elems),
        tirx.IntImm("int32", 2),
    )
    return tirx.call_intrin("handle", tirx.op.Op.get(op_name), ptr, val_expr)


def __ldg(load_or_buf: BufferLikeType, index: PrimExpr | int | tuple | list | None = None) -> PrimExpr:
    """PPU explicit global load with `.cr` read-only cache policy (`kp1`)."""
    return _cached_load("tl.ppu.__ldg", "tl_ppu.__ldg", load_or_buf, index)


def __ldcv(load_or_buf: BufferLikeType, index: PrimExpr | int | tuple | list | None = None) -> PrimExpr:
    """PPU explicit global load with `.cv` cache policy (`kp3`)."""
    return _cached_load("tl.ppu.__ldcv", "tl_ppu.__ldcv", load_or_buf, index)


def __ldcg(load_or_buf: BufferLikeType, index: PrimExpr | int | tuple | list | None = None) -> PrimExpr:
    """PPU explicit global load with `.cg` cache policy (`kp2`)."""
    return _cached_load("tl.ppu.__ldcg", "tl_ppu.__ldcg", load_or_buf, index)


def __ldcs(load_or_buf: BufferLikeType, index: PrimExpr | int | tuple | list | None = None) -> PrimExpr:
    """PPU explicit global load with `.cs` streaming cache policy (`kp4`)."""
    return _cached_load("tl.ppu.__ldcs", "tl_ppu.__ldcs", load_or_buf, index)


def __ldca(load_or_buf: BufferLikeType, index: PrimExpr | int | tuple | list | None = None) -> PrimExpr:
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


def _normalize_string_annotation(val: Any, name: str) -> tirx.StringImm:
    if isinstance(val, tirx.StringImm):
        return val
    if isinstance(val, str):
        return tirx.StringImm(val)
    raise TypeError(f"{name} annotation must be a string, got {val!r}")


def copy_annotations(
    *,
    load_cache_policy: Literal["ca", "cr", "cg", "rt", "cs", "cv", "bl", "ba"] | None = None,
    store_cache_policy: Literal["wb", "cg", "wt", "cs", "bl", "ba"] | None = None,
    aiu_prefetch: Literal[0, 64, 128, 256] | None = None,
    annotations: dict | None = None,
) -> dict[str, Any]:
    """Build a TIR annotations dict for region/block ``T.copy`` / ``T.async_copy`` with PPU cache/prefetch options.

    Note: Common ``T.copy`` / ``T.async_copy`` ignore ``annotations`` on scalar
    ``BufferLoad -> BufferLoad`` fast paths; use ``tl_ppu.__ld*`` / ``tl_ppu.__st*``
    for per-thread scalar cached global accesses.
    """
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

    return ann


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
    "copy_annotations",
    "ppu_aiu_load",
]
