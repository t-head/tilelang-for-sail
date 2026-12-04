"""Tests for auto-tuner cache-key identity."""

import inspect
import threading
from dataclasses import replace

from tilelang.autotuner import AutoTuner
from tilelang.autotuner.param import CompileArgs, ProfileArgs


def _kernel(block_size=128):
    return block_size


def _cache_key(compile_args=None, profile_args=None):
    tuner = AutoTuner(_kernel, configs=[{"block_size": 128}])
    tuner.compile_args = compile_args or CompileArgs()
    tuner.profile_args = profile_args or ProfileArgs()
    return tuner.generate_cache_key(inspect.signature(_kernel).parameters, {})


def test_cache_key_includes_output_indices():
    base_args = CompileArgs(out_idx=[0])

    assert _cache_key(compile_args=base_args) != _cache_key(compile_args=replace(base_args, out_idx=[1]))


def test_cache_key_includes_profile_validation_and_input_behavior():
    base_args = ProfileArgs(skip_check=False, cache_input_tensors=False)

    variants = (
        replace(base_args, skip_check=True),
        replace(base_args, cache_input_tensors=True),
    )

    base_key = _cache_key(profile_args=base_args)
    assert all(base_key != _cache_key(profile_args=variant) for variant in variants)


def test_cache_key_is_disabled_for_profile_callbacks():
    lock = threading.Lock()

    def callback(value):
        with lock:
            return value

    for callback_field in ("ref_prog", "supply_prog", "manual_check_prog"):
        assert _cache_key(profile_args=ProfileArgs(**{callback_field: callback})) is None


def test_cache_key_includes_captured_input_shapes():
    import torch

    from tilelang.autotuner import set_autotune_inputs

    def _key_with_inputs(shape):
        with set_autotune_inputs([torch.empty(*shape, dtype=torch.float16)]):
            tuner = AutoTuner(_kernel, configs=[{"block_size": 128}]).set_profile_args().set_compile_args()
            return tuner.generate_cache_key(inspect.signature(_kernel).parameters, {})

    assert _key_with_inputs((128, 128)) is not None
    assert _key_with_inputs((128, 128)) == _key_with_inputs((128, 128))
    assert _key_with_inputs((128, 128)) != _key_with_inputs((256, 128))


def test_cache_key_ignores_captured_inputs_for_do_not_specialize():
    import torch

    from tilelang.autotuner import set_autotune_inputs

    def _key_with_inputs(shape):
        with set_autotune_inputs([torch.empty(*shape, dtype=torch.float16)]):
            tuner = AutoTuner(_kernel, configs=[{"block_size": 128}]).set_profile_args().set_compile_args()
            tuner.set_kernel_parameters(
                ((), ()),
                inspect.signature(_kernel).parameters,
                do_not_specialize=("N", "K"),
            )
            return tuner.generate_cache_key(inspect.signature(_kernel).parameters, {})

    key = _key_with_inputs((128, 128))
    assert key is not None
    assert key == _key_with_inputs((256, 128))


def test_custom_supply_prog_disables_cache_after_captured_inputs():
    import torch

    from tilelang.autotuner import set_autotune_inputs

    tuner = AutoTuner(_kernel, configs=[{"block_size": 128}])
    with set_autotune_inputs([torch.empty(128, 128, dtype=torch.float16)]):
        tuner.set_profile_args().set_compile_args()
    assert tuner.generate_cache_key(inspect.signature(_kernel).parameters, {}) is not None

    def supply_prog(device):
        return []

    tuner.set_profile_args(supply_prog=supply_prog)
    assert tuner.generate_cache_key(inspect.signature(_kernel).parameters, {}) is None
