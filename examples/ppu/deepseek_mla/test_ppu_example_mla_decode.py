# PPU copy of examples/deepseek_mla/test_example_mla_decode.py. The upstream
# case is gated @requires_cuda + CUDA compute ge 9.0; the decode kernel runs on
# PPU via the m16n8 layout fallback (ppu_arch >= 15), so it is mirrored here
# behind a PPU compute gate. PPU0010 (810) has no fallback and stays skipped.

import tilelang.testing

import example_mla_decode


@tilelang.testing.requires_ppu
@tilelang.testing.requires_ppu_compute_version_ge(1, 5)
def test_example_mla_decode():
    example_mla_decode.main()


if __name__ == "__main__":
    tilelang.testing.main()
