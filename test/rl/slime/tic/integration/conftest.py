"""Install TIC patches before the first Megatron import in integration tests."""

from pathlib import Path

import pytest
import torch


@pytest.fixture(scope="package", autouse=True)
def aligned_runtime():
    pytest.importorskip("torch_musa")
    if not torch.musa.is_available():
        pytest.skip("requires MUSA")

    root = Path(__file__).resolve().parents[5]
    with pytest.MonkeyPatch.context() as env:
        for path in (
            root,
            root.parent / "RL-Kernel",
            root.parent / "sglang/python",
            root.parent / "TransformerEngine",
        ):
            env.syspath_prepend(str(path))
        for op in ("ATTENTION", "RMSNORM", "MOE", "LOG_PROB"):
            env.setenv(f"USE_RL_ALIGNED_{op}", "1")
        import musa_titan

        musa_titan.apply_rl_patch()
        yield


@pytest.fixture(scope="module")
def megatron_dist_env(aligned_runtime, tmp_path_factory):
    import torch.distributed as dist
    from megatron.core import parallel_state

    create_group = not dist.is_initialized()
    create_parallel = not parallel_state.model_parallel_is_initialized()
    if create_group:
        store = tmp_path_factory.mktemp("mla") / "store"
        dist.init_process_group("gloo", init_method=store.as_uri(), rank=0, world_size=1)
    try:
        if create_parallel:
            parallel_state.initialize_model_parallel(
                tensor_model_parallel_size=1, pipeline_model_parallel_size=1
            )
        yield
    finally:
        if create_parallel:
            parallel_state.destroy_model_parallel()
        if create_group:
            dist.destroy_process_group()
