"""CPU tests for Slime patches and shared Megatron memory-saver setup."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[3]
SLIME_PATCH = ROOT / "musa_titan/rl/slime_musa"


def stub(monkeypatch, name, **attrs):
    module = ModuleType(name)
    module.__dict__.update(attrs)
    monkeypatch.setitem(sys.modules, name, module)
    return module


def load_file(monkeypatch, name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def patches(monkeypatch):
    # Load production patch modules without importing GPU/runtime integrations.
    for name in ("musa_titan", "musa_titan.utils", "musa_titan.rl"):
        stub(monkeypatch, name, __path__=[str(ROOT / name.replace(".", "/"))])
    load_file(monkeypatch, "musa_titan.utils.patching", ROOT / "musa_titan/utils/patching.py")
    common = load_file(monkeypatch, "musa_titan.rl.common", ROOT / "musa_titan/rl/common.py")
    stub(monkeypatch, "ray", ObjectRef=object)
    stub(monkeypatch, "ray.actor", ActorHandle=object)
    dist = stub(monkeypatch, "torch.distributed", ProcessGroup=object)
    stub(monkeypatch, "torch", distributed=dist, Tensor=object)
    integration = load_file(monkeypatch, "musa_titan.rl.slime_musa", SLIME_PATCH / "__init__.py")
    stub(monkeypatch, "musa_titan.rl.slime_musa.backends", __path__=[str(SLIME_PATCH / "backends")])
    stub(monkeypatch, "musa_titan.rl.slime_musa.backends.megatron_utils",
         __path__=[str(SLIME_PATCH / "backends/megatron_utils")])
    stub(monkeypatch, "musa_titan.rl.slime_musa.utils", __path__=[str(SLIME_PATCH / "utils")])
    for name in (
        "musa_titan.rl.slime_musa.backends.megatron_utils.megatron_to_hf",
        "musa_titan.rl.slime_musa.utils.memory_utils",
    ):
        monkeypatch.setitem(sys.modules, name, None)
        del sys.modules[name]
    return SimpleNamespace(
        integration=integration,
        converter=lambda: load_file(monkeypatch, "_test_slime_converter",
            SLIME_PATCH / "backends/megatron_utils/megatron_to_hf/__init__.py"),
        memory=lambda: load_file(monkeypatch, "_test_slime_memory", SLIME_PATCH / "utils/memory_utils.py"),
    )


@pytest.fixture
def upstream(monkeypatch, patches):
    events = []

    def convert(args, model_name, name, param):
        events.append((args, model_name, name, param))
        return [(name, param)]

    def clear_memory(clear_host_memory=False):
        assert not clear_host_memory, "must bypass the upstream CUDA host cache API"
        events.append("device cache")

    converter = stub(monkeypatch, "slime.backends.megatron_utils.megatron_to_hf", _convert_to_hf_core=convert)
    memory = stub(monkeypatch, "slime.utils.memory_utils", clear_memory=clear_memory)
    stub(monkeypatch, "slime", __path__=[])
    stub(monkeypatch, "slime.backends", __path__=[])
    stub(monkeypatch, "slime.backends.megatron_utils", megatron_to_hf=converter)
    stub(monkeypatch, "slime.utils", memory_utils=memory)
    stub(monkeypatch, "torch_musa", _MUSAC=SimpleNamespace(
        _host_emptyCache=lambda: events.append("host cache"),
    ))
    # Keep the existing weight-sync installer real, with only its upstream stubbed.
    weights = stub(
        monkeypatch,
        "slime.backends.megatron_utils.update_weight.update_weight_from_distributed",
        connect_rollout_engines_from_distributed=lambda: None,
        update_weights_from_distributed=lambda: None,
    )
    monkeypatch.setenv("SLIME_PATH", "/test/slime")
    monkeypatch.setenv("MEGATRON_PATH", "/test/megatron")
    monkeypatch.setattr(sys, "path", list(sys.path))
    return SimpleNamespace(converter=converter, memory=memory, weights=weights, events=events)


@pytest.mark.parametrize("model,expected", [
    ("Deepseek_V2Config", "deepseekv3"),
    ("deepseek-v2", "deepseekv3"),
    ("DEEPSEEKV2", "deepseekv3"),
    ("Deepseek_V3Config", "Deepseek_V3Config"),
    ("other", "other"),
])
def test_converter_routes_v2_and_preserves_other_models(patches, upstream, model, expected):
    patches.converter()
    args, payload = object(), object()
    assert upstream.converter._convert_to_hf_core(args, model, "layer", payload) == [("layer", payload)]
    assert upstream.events == [(args, expected, "layer", payload)]


@pytest.mark.parametrize("host,expected", [
    (False, ["device cache"]),
    (True, ["device cache", "host cache"]),
])
def test_memory_cleanup_uses_musa_host_api(patches, upstream, host, expected):
    patches.memory()
    upstream.memory.clear_memory(clear_host_memory=host)
    assert upstream.events == expected


@pytest.mark.parametrize("argv", [["worker.py"], ["train.py", "--colocate"]])
def test_startup_installs_all_patches_once_in_every_mode(patches, upstream, monkeypatch, argv):
    monkeypatch.setattr(sys, "argv", argv)
    entry = patches.integration
    entry.patch_after_import_slime()
    registered = (upstream.converter._convert_to_hf_core, upstream.memory.clear_memory)
    entry.patch_after_import_slime()
    assert registered == (upstream.converter._convert_to_hf_core, upstream.memory.clear_memory)
    assert upstream.weights.update_weights_from_distributed is entry.patched_slime_update_weights_from_distributed
    assert entry._PATCHED and not entry._PATCHING
    assert sys.path[:2] == ["/test/megatron", "/test/slime"]
    upstream.converter._convert_to_hf_core(None, "deepseekv2", "layer", 1)
    upstream.memory.clear_memory(True)
    assert upstream.events == [(None, "deepseekv3", "layer", 1), "device cache", "host cache"]


def test_startup_can_retry_after_missing_slime_path(patches, upstream, monkeypatch):
    monkeypatch.delenv("SLIME_PATH")
    with pytest.raises(RuntimeError, match="SLIME_PATH"):
        patches.integration.patch_after_import_slime()
    assert not patches.integration._PATCHED
    assert not patches.integration._PATCHING
    monkeypatch.setenv("SLIME_PATH", "/test/slime")
    patches.integration.patch_after_import_slime()
    assert patches.integration._PATCHED


@pytest.mark.parametrize("patch_name,attribute", [
    ("converter", "_convert_to_hf_core"), ("memory", "clear_memory"),
])
def test_patch_metadata_uses_explicit_slime_baseline(patches, upstream, capsys, patch_name, attribute):
    target = getattr(upstream, patch_name)
    original = getattr(target, attribute)
    getattr(patches, patch_name)()
    assert getattr(target, attribute).__wrapped__ is original
    output = capsys.readouterr().out
    baseline = "79aa41a884ab0bf65222c94418f6357d3c31192b"
    assert "author: junting" in output
    assert f"runtime: slime@{baseline}" in output
    assert "megatron:" not in output


@pytest.mark.parametrize("has_saver", [True, False])
def test_shared_memory_saver_disables_regions_on_import(monkeypatch, has_saver):
    modules = [SimpleNamespace(HAVE_TORCH_MEMORY_SAVER=True) for _ in range(2)]
    for module in modules:
        if has_saver:
            module.torch_memory_saver = SimpleNamespace(hook_mode="torch")
    stub(monkeypatch, "megatron", __path__=[])
    stub(monkeypatch, "megatron.training", training=modules[0])
    stub(monkeypatch, "megatron.core", __path__=[])
    stub(monkeypatch, "megatron.core.inference", __path__=[])
    stub(monkeypatch, "megatron.core.inference.contexts", dynamic_context=modules[1])
    load_file(monkeypatch, "_test_memory_saver", ROOT / "musa_titan/megatron/memory_saver.py")
    for module in modules:
        assert module.HAVE_TORCH_MEMORY_SAVER is False
        if has_saver:
            assert module.torch_memory_saver.hook_mode == "preload"
