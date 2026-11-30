# SPDX-FileCopyrightText: Copyright (C) Arduino s.r.l. and/or its affiliated companies
#
# SPDX-License-Identifier: MPL-2.0

"""init() and unload(): a llamacpp: model goes through the load and unload API of the llama.cpp router."""

import threading

import pytest

import arduino.app_bricks.llm.local_llm as local_llm
from arduino.app_bricks.llm import LargeLanguageModel, LocalModelError
from arduino.app_internal.core.llamacpp_router import RouterError, RunnerUnreachableError
from arduino.app_utils import AppError

LLAMACPP_MODEL = "llamacpp:gemma-4-E2B_q4_0-it"
ROUTER_URL = "http://llamacpp-models-runner:9999"


class RecordingModel:
    def __init__(self):
        self.calls = []

    def invoke(self, messages, **kwargs):
        self.calls.append((messages, kwargs))


class Router:
    def __init__(self):
        self.calls = []
        self.error: Exception | None = None

    def load_model(self, router_url, model, timeout):
        self.calls.append(("load", router_url, model, timeout))
        if self.error:
            raise self.error

    def unload_model(self, router_url, model, timeout):
        self.calls.append(("unload", router_url, model, timeout))
        if self.error:
            raise self.error


@pytest.fixture
def router(monkeypatch):
    fake = Router()
    monkeypatch.setattr(local_llm, "load_model", fake.load_model)
    monkeypatch.setattr(local_llm, "unload_model", fake.unload_model)
    return fake


def _make_llm(model: str = LLAMACPP_MODEL, host: str = "llamacpp-models-runner", port: int = 9999) -> LargeLanguageModel:
    """Builds the brick as __init__ leaves it, without touching the network."""
    llm = LargeLanguageModel.__new__(LargeLanguageModel)
    llm._model_name = model
    llm._runner_host = host
    llm._runner_base_url = f"http://{host}:{port}/v1"
    llm._base_model = RecordingModel()
    llm._keep_streaming = threading.Event()
    return llm


def test_init_loads_a_llamacpp_model_through_the_router_without_a_chat_request(router):
    llm = _make_llm()

    llm.init()

    assert router.calls == [("load", ROUTER_URL, "gemma-4-E2B_q4_0-it", local_llm.LOAD_TIMEOUT_S)]
    assert llm._base_model.calls == []


def test_init_raises_a_user_facing_error_when_the_router_cannot_load_the_model(router):
    router.error = RouterError("The llama.cpp models runner failed to load model 'gemma-4-E2B_q4_0-it' (exit code 1).")

    with pytest.raises(LocalModelError, match=r"exit code 1") as info:
        _make_llm().init()

    # Still a RuntimeError, as init() raised before, and an AppError with a hint for the excepthook.
    assert isinstance(info.value, RuntimeError)
    assert isinstance(info.value, AppError)
    assert "llamacpp-models-runner" in info.value.hint


def test_init_hints_at_the_runner_service_when_the_runner_does_not_answer(router):
    router.error = RunnerUnreachableError("Cannot reach the llama.cpp models runner at http://llamacpp-models-runner:9999/models")

    with pytest.raises(LocalModelError, match="Cannot reach") as info:
        _make_llm().init()

    assert "is running" in info.value.hint
    assert "downloaded" not in info.value.hint


def test_init_warms_up_a_genie_model_with_a_one_token_request(router):
    llm = _make_llm("genie:qwen3_4b_instruct_2507", host="genie-models-runner", port=9001)

    llm.init()

    assert router.calls == []
    assert len(llm._base_model.calls) == 1
    assert llm._base_model.calls[0][1] == {"max_tokens": 1}


def test_unload_stops_the_stream_and_unloads_a_llamacpp_model_through_the_router(router):
    llm = _make_llm()
    llm._keep_streaming.set()

    llm.unload()

    assert not llm._keep_streaming.is_set()
    assert router.calls == [("unload", ROUTER_URL, "gemma-4-E2B_q4_0-it", local_llm.UNLOAD_TIMEOUT_S)]


def test_unload_raises_a_user_facing_error_when_the_router_does_not_unload_the_model(router):
    router.error = RouterError("Model 'gemma-4-E2B_q4_0-it' was still loaded 300 s after the unload request.")

    with pytest.raises(LocalModelError, match="still loaded") as info:
        _make_llm().unload()
    assert info.value.hint


def test_unload_of_a_genie_model_only_warns(router, monkeypatch):
    warnings = []
    monkeypatch.setattr(local_llm.logger, "warning", warnings.append)

    _make_llm("genie:qwen3_4b_instruct_2507", host="genie-models-runner", port=9001).unload()

    assert router.calls == []
    assert "cannot be unloaded" in warnings[0]
