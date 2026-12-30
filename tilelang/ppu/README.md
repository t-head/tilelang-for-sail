# PPU Backend

The PPU backend is **experimental**. It provides a PPU language dialect, target normalization, a complete pass pipeline, host/device code generation, and shared execution adapters. Source-only lowering and code generation work without a PPU SDK or device. Actual execution requires the HGGC SDK and supported PPU hardware.

## Backend structure

| Area | Implementation |
| --- | --- |
| Language dialect | `tilelang/ppu/language/` |
| Target and manifest | `tilelang/ppu/target.py`, `tilelang/ppu/backend.py` |
| Pass pipeline | `tilelang/ppu/pipeline.py`, `tilelang/ppu/transform/` |
| Native lowering | `src/ppu/op/`, `src/ppu/transform/`, `src/ppu/layout/` |
| PPU-only helpers | `tilelang/ppu/layout.py`, `tilelang/ppu/pass_config.py` |
| Code generation | `src/ppu/codegen/`, `src/tl_templates/ppu/` |
| Runtime | `src/ppu/runtime/`, `tilelang/jit/adapter/hgrtc/` |

`tilelang/ppu/backend.py` registers the `ppu` target kind through `BackendModule`. The pipeline is independent of CUDA and is selected through `BackendContext`; there is no target-specific dispatch in `tilelang/engine/lower.py`.

## Build

PPU is opt-in:

```bash
cmake -S . -B build -DUSE_PPU=ON -DUSE_CUDA=OFF
cmake --build build -j$(nproc)
```

The build has two modes:

- **Source-only**: if no SDK is found, the compiler builds the dialect, lowering, and source code generator without linking `hggc` or `hggcrt1`.
- **Runtime**: when `hggc.h`, `libhggc.so`, and `libhggcrt1.so` are found under `PPU_SDK_ROOT`, the PPU runtime module is also built.

Set an explicit SDK root when needed:

```bash
cmake -S . -B build -DUSE_PPU=ON -DPPU_SDK_ROOT=/opt/PPU_SDK
```

An explicitly provided invalid SDK path fails during configure. The default `/usr/local/PPU_SDK` fallback is used only when no explicit path or `PPU_SDK` environment variable is supplied.

## Target and dialect

Use `tilelang.ppu.language` for PPU-specific operations and typed keywords:

```python
import tilelang.ppu.language as T

kernel = tilelang.compile(func, target={"kind": "ppu", "arch": "ppu_15"}, execution_backend="tvm_ffi")
```

PPU-only layout and pipeline options use `tilelang.ppu.make_ppu_swizzled_layout` and `tilelang.ppu.PassConfigKey`; they are not exported through the common `tilelang.layout` or `tilelang.PassConfigKey` facades.

For kernels with register spills, try
`pass_configs={tilelang.ppu.PassConfigKey.TL_PPU_LOCALIZE_LANE_INDICES: True}`.
The pass uses the hardware lane ID to reconstruct `threadIdx.x` inside serial
loops for global and shared memory addresses. It requires a constant x extent
divisible by 32. It defaults to off because the extra arithmetic can outweigh
the savings from shorter register live ranges.

Architecture aliases are normalized centrally:

- PPU 1.0: `ppu_10`, `ppu001`
- PPU 1.5: `ppu_15`, `ppu0015`

HGCC and HGRTC convert these canonical forms only at their toolchain boundaries.

## Execution backends

| Execution backend | Purpose | Requirements |
| --- | --- | --- |
| `tvm_ffi` | Standard host/device module execution | Compiled PPU runtime and supported device |
| `cython` | Cython wrapper with HGCC host/device linking | Source generator and `hgcc` |
| `hgrtc` | Runtime compilation through HGCC or HGRTC, with HGGC driver launch | `hgcc`, `libhggc.so`, and any compiler-specific HGRTC dependencies |

`execution_backend="auto"` tries `tvm_ffi`, `hgrtc`, then `cython`. Availability is checked at context resolution; source-only lowering still works when no execution runtime is available.

To select HGRTC as the device compiler where supported:

```python
kernel = tilelang.compile(
    func,
    target={"kind": "ppu", "arch": "ppu_15"},
    execution_backend="hgrtc",
    pass_configs={"tl.ppu_compiler": "hgrtc"},
)
```

## Stream and device compatibility

PPU uses `kDLPPU` internally, while Torch exposes PPU tensors as `kDLCUDA`. Passing Torch PPU tensors as buffer parameters or as the allocator anchor of a callee-allocated entry inherits the current Torch stream, even when calling a TVM-FFI entry loaded from an exported library. The launcher selects the stream slot by the validated device tag. A null stream is the default stream, not a reason to try the other slot.

Calls with only native PPU or host tensors use the PPU stream slot. TileLang's adapter binds that slot for signatures containing only host-mapped tensors and no allocator anchor. Direct callers of those signatures can bind it with `tvm.ffi.use_raw_stream` on `tvm.device(target.get_target_device_type(), device_id)`, since CPU tensors do not exchange an accelerator stream.

When upgrading across a PPU ABI change, rebuild from clean pinned TVM, TVM-FFI, and DLPack sources, discard the old PPU JIT cache (or set `TILELANG_CACHE_DIR` to a fresh directory), and recompile and re-export PPU `.so` files built with the old ABI.

HGRTC execution uses the caller's current device and stream. Device changes unload and reload the corresponding module and kernel handles instead of reusing device-0 state.

## Checked-in TVM patches

`cmake/load_tvm.cmake` applies version-controlled patches from `cmake/patches/tvm/` before configuring TVM. `cmake/apply_tvm_patches.py` verifies dependency commits and per-file pre/post SHA256 values, performs preflight checks, and is idempotent. Partial or unexpected source states fail instead of being overwritten. Source distributions without `.git` metadata are supported.

Expected TVM/TVM-FFI/DLPack working-tree differences are limited to files recorded in `cmake/patches/tvm/manifest.json`.

## Validation

Useful source-only checks include:

```bash
python -m pytest testing/python/ppu/language/test_ppu_dialect_hints.py -x
python -m pytest testing/python/ppu/codegen/test_ppu_codegen_aiu_examples.py -x
python -m pytest testing/python/backend/test_tilelang_backend_module.py -k ppu -x
python -m pytest testing/python/ppu/jit/test_ppu_hgrtc_device_contract.py -x
```

These tests do not require a PPU device. Hardware-dependent Build/load/launch, numerical correctness, multi-device, multi-thread, cache/export, and wheel smoke tests must be run separately with the appropriate SDK and boards.
