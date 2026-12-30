# TVM pre-patch policy

`cmake/load_tvm.cmake` runs `cmake/apply_tvm_patches.py` before configuring TVM. The helper applies standard unified diffs from this directory and verifies `manifest.json`.

Manifest requirements:

- exact TVM, TVM-FFI, and DLPack commits when `.git` metadata exists;
- per-file pre/post SHA256 values for every patched file;
- all patches preflight successfully before any file is written;
- repeated configure is a no-op;
- partial, mixed, or unexpected source states fail without `force` or automatic reverse.

`common/` contains target-neutral backports. `ppu/` contains the PPU device ABI patches. Torch stream compatibility is handled at PPU launch, not through a TVM-FFI redirect. Use clean pinned dependency sources when upgrading; the device-type patch does not migrate previously patched headers.

The patch files are included in source distributions through the existing `cmake/**` packaging rule. Builds without `.git` metadata use file hashes rather than repository commit checks.
