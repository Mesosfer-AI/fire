"""Central Wave 14 Python drop-in attachment orchestrator."""

from __future__ import annotations

from typing import Any


def attach_all_wave14(fire_mod: Any, tensor_cls: Any) -> None:
    """Attaches all Wave 14 modules, methods, and sys.modules drop-in paths onto `fire`."""
    from . import (
        _copy_ops_wave14,
        _functional_dist_wave14,
        _tensor_wave14,
        _top_level_wave14,
        compile_wave14,
        dist_store_pp,
        gpu_introspect,
        nn_attention,
        sparse_bsr,
        submodules_wave14,
        utils_bench_hub,
    )

    _top_level_wave14.attach_top_level_wave14(fire_mod)
    _copy_ops_wave14.attach_copy_ops_wave14(fire_mod, tensor_cls)
    _tensor_wave14.attach_tensor_wave14(tensor_cls)
    _functional_dist_wave14.attach_functional_dist_wave14(fire_mod)
    submodules_wave14.attach_submodules_wave14(fire_mod)
    sparse_bsr.attach_sparse_wave14(fire_mod, tensor_cls)
    dist_store_pp.attach_dist_wave14(fire_mod)
    utils_bench_hub.attach_bench_hub_wave14(fire_mod)
    compile_wave14.attach_compile_wave14(fire_mod)
    gpu_introspect.attach_gpu_introspect_wave14(fire_mod)

    # Expose submodule references cleanly on `fire` for `import fire; fire.nn_attention` etc.
    for _name, _mod in (
        ("nn_attention", nn_attention),
        ("submodules_wave14", submodules_wave14),
        ("sparse_bsr", sparse_bsr),
        ("dist_store_pp", dist_store_pp),
        ("utils_bench_hub", utils_bench_hub),
        ("compile_wave14", compile_wave14),
        ("gpu_introspect", gpu_introspect),
    ):
        setattr(fire_mod, _name, _mod)
        if _name not in fire_mod.__all__:
            fire_mod.__all__.append(_name)
