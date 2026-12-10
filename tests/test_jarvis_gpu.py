from types import SimpleNamespace

import pytest


@pytest.fixture
def gpu(jarvis, monkeypatch):
    monkeypatch.setitem(jarvis.state, "num_gpu", None)
    monkeypatch.setitem(jarvis.state, "gpu_checked", None)
    # ensure_gpu_plan() lowers state["ctx"] on OOM, so each test needs a clean slate.
    monkeypatch.setitem(jarvis.state, "ctx", jarvis.NUM_CTX)
    monkeypatch.setitem(jarvis.state, "model", jarvis.MODEL)
    monkeypatch.setattr(jarvis, "_GPU_LAYERS", {})
    return jarvis


def _client(blocks=28, chat=None):
    return SimpleNamespace(
        show=lambda m: SimpleNamespace(modelinfo={"qwen2.block_count": blocks}),
        chat=chat or (lambda **kw: SimpleNamespace(message=SimpleNamespace(content=""))),
    )


def test_layers_count_includes_the_output_layer(gpu, monkeypatch):
    monkeypatch.setattr(gpu, "client", _client(28))
    assert gpu.model_gpu_layers("qwen2.5-coder:7b") == 29
    assert gpu.model_gpu_layers("qwen2.5-coder:7b") == 29  # cached


def test_unknown_model_returns_none(gpu, monkeypatch):
    def boom(_):
        raise RuntimeError("no such model")
    monkeypatch.setattr(gpu, "client", SimpleNamespace(show=boom, chat=lambda **kw: None))
    assert gpu.model_gpu_layers("missing") is None


def test_gpu_options_only_when_forced(gpu):
    gpu.state["num_gpu"] = 29
    assert gpu.gpu_options({"num_ctx": 20480}) == {"num_ctx": 20480, "num_gpu": 29}
    gpu.state["num_gpu"] = 0
    assert gpu.gpu_options({"num_ctx": 20480}) == {"num_ctx": 20480}


def test_ensure_plan_forces_all_layers(gpu, monkeypatch):
    seen = []

    def chat(**kw):
        seen.append(kw)
        return SimpleNamespace(message=SimpleNamespace(content="ok"))

    monkeypatch.setattr(gpu, "client", _client(28, chat))
    gpu.ensure_gpu_plan()
    assert gpu.state["num_gpu"] == 29
    assert seen[0]["options"]["num_gpu"] == 29
    assert seen[0]["options"]["num_ctx"] == gpu.state["ctx"]

    # Cached for the same (model, ctx): no second preflight.
    gpu.ensure_gpu_plan()
    assert len(seen) == 1


def test_ctx_ladder_steps_down_and_stops_at_floor(gpu):
    assert gpu.ctx_ladder() == [32768, 28672, 24576, 20480, 16384, 12288]
    assert gpu.ctx_ladder(16384) == [16384, 12288]
    assert gpu.ctx_ladder(8192) == [8192]


def test_ensure_plan_falls_back_when_it_does_not_fit(gpu, monkeypatch):
    tried = []

    def oom(**kw):
        tried.append(kw["options"]["num_ctx"])
        raise RuntimeError("failed to allocate CUDA buffer")

    monkeypatch.setattr(gpu, "client", _client(28, oom))
    gpu.ensure_gpu_plan()
    assert tried == [32768, 28672, 24576, 20480, 16384, 12288]
    assert gpu.state["num_gpu"] == 0
    assert gpu.state["ctx"] == gpu.CTX_FLOOR
    assert gpu.state["gpu_checked"] == (gpu.state["model"], gpu.state["ctx"], 0)


def test_ensure_plan_lowers_context_but_keeps_all_layers(gpu, monkeypatch):
    def chat(**kw):
        if kw["options"]["num_ctx"] > 24576:
            raise RuntimeError("failed to allocate CUDA buffer")
        return SimpleNamespace(message=SimpleNamespace(content="ok"))

    monkeypatch.setattr(gpu, "client", _client(28, chat))
    gpu.ensure_gpu_plan()
    assert gpu.state["ctx"] == 24576
    assert gpu.state["num_gpu"] == 29
    assert gpu.state["gpu_checked"] == (gpu.state["model"], 24576, 29)



def test_other_errors_are_not_swallowed(gpu, monkeypatch):
    def refused(**kw):
        raise ConnectionError("ollama is not running")

    monkeypatch.setattr(gpu, "client", _client(28, refused))
    with pytest.raises(ConnectionError):
        gpu.ensure_gpu_plan()
