# SPDX-FileCopyrightText: Copyright (C) Arduino s.r.l. and/or its affiliated companies
#
# SPDX-License-Identifier: MPL-2.0

"""Model load and unload on the llama.cpp router, against a scripted fake of its HTTP API."""

import json
from email.message import Message

import pytest

import arduino.app_internal.core.llamacpp_router as router
from arduino.app_internal.core.llamacpp_router import ModelStatus, RouterError, RunnerUnreachableError, load_model, model_status, unload_model
from arduino.app_utils import http

URL = "http://llamacpp-models-runner:9999"
MODEL = "gemma-4-E2B_q4_0-it"

UNLOADED = {"value": "unloaded"}
LOADING = {"value": "loading", "args": ["llama-server"]}
LOADED = {"value": "loaded", "args": ["llama-server"]}


def _response(status_code: int, body: object) -> http.Response:
    return http.Response(status_code, Message(), json.dumps(body).encode())


class FakeRouter:
    """Serves the scripted states of MODEL on successive GET /models (the last one repeats) and records every request."""

    def __init__(self, *states: dict) -> None:
        self.states = list(states)
        self.post_responses: dict[str, http.Response] = {}
        self.calls: list[tuple[str, str]] = []
        self.post_timeouts: dict[str, float] = {}

    def get(self, url, **_kwargs):
        assert url == f"{URL}/models"
        state = self.states.pop(0) if len(self.states) > 1 else self.states[0]
        self.calls.append(("GET", state["value"]))
        return _response(200, {"data": [{"id": "other-model", "status": LOADED}, {"id": MODEL, "status": state}]})

    def post(self, url, json=None, timeout=None, **_kwargs):
        assert json == {"model": MODEL}
        path = url.removeprefix(URL)
        self.calls.append(("POST", path))
        self.post_timeouts[path] = timeout
        return self.post_responses.get(path, _response(200, {"success": True}))


@pytest.fixture
def clock(monkeypatch):
    """A fake clock that sleeping advances, so timeouts expire without waiting."""
    now = [0.0]
    monkeypatch.setattr(router.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(router.time, "sleep", lambda s: now.__setitem__(0, now[0] + s))
    return now


@pytest.fixture
def fake(monkeypatch, clock):
    def install(*states: dict) -> FakeRouter:
        instance = FakeRouter(*states)
        monkeypatch.setattr(router.http, "get", instance.get)
        monkeypatch.setattr(router.http, "post", instance.post)
        return instance

    return install


# ---------------------------------------------------------------------------
# model_status()
# ---------------------------------------------------------------------------


def test_model_status_reads_the_failed_load_of_the_model(fake):
    fake({"value": "unloaded", "args": [], "failed": True, "exit_code": 1})

    assert model_status(URL, MODEL) == ModelStatus("unloaded", failed=True, exit_code=1)


def test_model_status_raises_when_the_model_is_not_listed(fake, monkeypatch):
    fake(LOADED)
    with pytest.raises(RouterError, match="'missing' is not installed"):
        model_status(URL, "missing")


def test_model_status_raises_when_the_runner_is_unreachable(monkeypatch):
    def refuse(url, **_kwargs):
        raise http.ConnectionFailed(f"GET {url}: connection refused")

    monkeypatch.setattr(router.http, "get", refuse)
    with pytest.raises(RunnerUnreachableError, match="Cannot reach the llama.cpp models runner"):
        model_status(URL, MODEL)


# ---------------------------------------------------------------------------
# load_model()
# ---------------------------------------------------------------------------


def test_load_requests_the_load_and_waits_until_the_model_is_loaded(fake):
    runner = fake(UNLOADED, LOADING, LOADING, LOADED)

    load_model(URL, MODEL, timeout=60)

    assert runner.calls == [("GET", "unloaded"), ("POST", "/models/load"), ("GET", "loading"), ("GET", "loading"), ("GET", "loaded")]


def test_load_request_may_last_as_long_as_the_load(fake):
    runner = fake(UNLOADED, LOADED)

    load_model(URL, MODEL, timeout=120)

    # The router answers only after evicting the least recently used model and waiting for its instance to exit.
    assert runner.post_timeouts["/models/load"] == 120


@pytest.mark.parametrize("state", [LOADED, {"value": "sleeping"}], ids=["loaded", "sleeping"])
def test_load_leaves_a_ready_model_as_it_is(fake, state):
    runner = fake(state)

    load_model(URL, MODEL, timeout=60)

    assert runner.calls == [("GET", state["value"])]


def test_load_waits_for_a_load_already_in_progress_without_requesting_another(fake):
    runner = fake(LOADING, LOADING, LOADED)

    load_model(URL, MODEL, timeout=60)

    assert ("POST", "/models/load") not in runner.calls


def test_load_ignores_the_failure_of_a_previous_load(fake):
    fake({"value": "unloaded", "failed": True, "exit_code": 1}, LOADING, LOADED)

    load_model(URL, MODEL, timeout=60)


def test_load_raises_with_the_exit_code_when_the_instance_fails(fake):
    fake(UNLOADED, LOADING, {"value": "unloaded", "failed": True, "exit_code": 134})

    with pytest.raises(RouterError, match=r"failed to load model 'gemma-4-E2B_q4_0-it' \(exit code 134\)"):
        load_model(URL, MODEL, timeout=60)


def test_load_accepts_a_refusal_because_another_client_started_the_same_load(fake):
    runner = fake(UNLOADED, LOADING, LOADED)
    runner.post_responses["/models/load"] = _response(400, {"error": {"code": 400, "message": "model is already running"}})

    load_model(URL, MODEL, timeout=60)


def test_load_raises_the_message_of_a_real_refusal(fake):
    runner = fake(UNLOADED)
    runner.post_responses["/models/load"] = _response(500, {"error": {"code": 500, "message": "model limit reached, try again later"}})

    with pytest.raises(RouterError, match="refused to load model .* model limit reached"):
        load_model(URL, MODEL, timeout=60)


def test_load_times_out_and_leaves_the_model_loading(fake, clock):
    runner = fake(UNLOADED, LOADING)

    with pytest.raises(RouterError, match="did not finish loading within 5 s"):
        load_model(URL, MODEL, timeout=5)

    assert ("POST", "/models/unload") not in runner.calls
    assert clock[0] >= 5


# ---------------------------------------------------------------------------
# unload_model()
# ---------------------------------------------------------------------------


def test_unload_requests_the_unload_and_waits_until_the_instance_exits(fake):
    runner = fake(LOADED, LOADED, LOADED, UNLOADED)

    unload_model(URL, MODEL, timeout=60)

    assert runner.calls == [("GET", "loaded"), ("POST", "/models/unload"), ("GET", "loaded"), ("GET", "loaded"), ("GET", "unloaded")]


def test_unload_waits_for_a_load_in_progress_before_requesting_the_unload(fake):
    runner = fake(LOADING, LOADING, LOADED, UNLOADED)

    unload_model(URL, MODEL, timeout=60)

    # The router kills an instance unloaded while loading: the request goes out only once the model is loaded.
    assert runner.calls == [("GET", "loading"), ("GET", "loading"), ("GET", "loaded"), ("POST", "/models/unload"), ("GET", "unloaded")]


def test_unload_never_requests_the_unload_of_a_model_that_stays_loading(fake):
    runner = fake(LOADING)

    with pytest.raises(RouterError, match="still loading after 5 s and has not been unloaded"):
        unload_model(URL, MODEL, timeout=5)

    assert ("POST", "/models/unload") not in runner.calls


def test_unload_leaves_a_model_that_is_not_loaded_as_it_is(fake):
    runner = fake(UNLOADED)

    unload_model(URL, MODEL, timeout=60)

    assert runner.calls == [("GET", "unloaded")]


def test_unload_accepts_a_refusal_because_the_model_stopped_in_the_meantime(fake):
    runner = fake(LOADED, UNLOADED)
    runner.post_responses["/models/unload"] = _response(400, {"error": {"code": 400, "message": "model is not running"}})

    unload_model(URL, MODEL, timeout=60)


def test_unload_raises_when_the_model_is_still_loaded_after_the_timeout(fake):
    fake(LOADED)

    with pytest.raises(RouterError, match="still loaded 5 s after the unload request"):
        unload_model(URL, MODEL, timeout=5)
