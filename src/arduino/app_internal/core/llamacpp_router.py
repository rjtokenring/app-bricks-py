# SPDX-FileCopyrightText: Copyright (C) Arduino s.r.l. and/or its affiliated companies
#
# SPDX-License-Identifier: MPL-2.0

"""Loads and unloads models on the llama.cpp models runner, a llama-server in router mode.

The router accepts `POST /models/load` and `POST /models/unload` at once and changes the state of the model in the
background; `GET /models` reports that state. The functions below send the request and then poll the listing until
the model reaches the requested state, so they return when the model is ready or its memory is free.
"""

import time
from dataclasses import dataclass
from typing import cast

from arduino.app_utils import http

POLL_INTERVAL_S = 0.25
REQUEST_TIMEOUT_S = 10.0

LOADED = "loaded"
LOADING = "loading"
SLEEPING = "sleeping"
UNLOADED = "unloaded"
# A sleeping model keeps its instance and wakes up with the next request, so it counts as loaded.
_READY = (LOADED, SLEEPING)


class RouterError(Exception):
    """The router is unreachable, refused a request, failed to load the model or did not reach the state in time."""


class RunnerUnreachableError(RouterError):
    """No response from the router: the runner is not running or not reachable."""


@dataclass(frozen=True)
class ModelStatus:
    """The state of a model as the router reports it.

    Attributes:
        value (str): "unloaded", "loading", "loaded" or "sleeping" (or a download state for a model being downloaded).
        failed (bool): The last load of the model ended with an error.
        exit_code (int | None): The exit code of the failed instance, when there is one.
    """

    value: str
    failed: bool = False
    exit_code: int | None = None


def model_status(router_url: str, model: str) -> ModelStatus:
    """Returns the state of a model.

    Args:
        router_url (str): The root URL of the router (e.g. "http://llamacpp-models-runner:9999").
        model (str): The model name, as listed by the router.

    Returns:
        ModelStatus: The state of the model.

    Raises:
        RunnerUnreachableError: If the router does not answer.
        RouterError: If the router answers with an error or does not list the model.
    """
    response = _get(f"{router_url}/models")
    if response.status_code >= 400:
        raise RouterError(f"The llama.cpp models runner could not list the models: {_error_message(response)}")
    try:
        payload: object = response.json()
    except ValueError as e:
        raise RouterError("The llama.cpp models runner returned an invalid model listing.") from e
    entries = cast(dict[str, object], payload).get("data") if isinstance(payload, dict) else None
    for entry in cast(list[object], entries) if isinstance(entries, list) else []:
        if isinstance(entry, dict) and cast(dict[str, object], entry).get("id") == model:
            status = cast(dict[str, object], entry).get("status")
            return _parse_status(cast(dict[str, object], status) if isinstance(status, dict) else {})
    raise RouterError(f"Model '{model}' is not installed on the llama.cpp models runner.")


def load_model(router_url: str, model: str, timeout: float) -> None:
    """Loads a model and waits until it is ready.

    A model already loaded is left as it is, and a model being loaded is waited for. On timeout the model is left
    loading: unloading a model that is still loading kills its instance.

    Args:
        router_url (str): The root URL of the router (e.g. "http://llamacpp-models-runner:9999").
        model (str): The model name, as listed by the router.
        timeout (float): The maximum number of seconds to wait for the model to be ready.

    Raises:
        RunnerUnreachableError: If the router does not answer.
        RouterError: If the router refuses the request, the model fails to load or is not ready within `timeout`.
    """
    deadline = time.monotonic() + timeout
    status = model_status(router_url, model)
    if status.value in _READY:
        return
    if status.value != LOADING:
        # The router answers once the model is spawned, after unloading the least recently used model when no slot
        # is free and waiting for its instance to exit: the request may take as long as the load itself.
        response = _post(f"{router_url}/models/load", model, timeout=max(deadline - time.monotonic(), REQUEST_TIMEOUT_S))
        # A refusal because another client started the same load in the meantime is not an error.
        if response.status_code >= 400 and model_status(router_url, model).value not in (*_READY, LOADING):
            raise RouterError(f"The llama.cpp models runner refused to load model '{model}': {_error_message(response)}")

    while True:
        status = model_status(router_url, model)
        if status.value in _READY:
            return
        if status.value != LOADING:
            if status.failed:
                raise RouterError(f"The llama.cpp models runner failed to load model '{model}' (exit code {status.exit_code}).")
            raise RouterError(f"Model '{model}' was unloaded before it finished loading.")
        _wait_or_raise(deadline, f"Model '{model}' did not finish loading within {timeout:g} s.")


def unload_model(router_url: str, model: str, timeout: float) -> None:
    """Unloads a model and waits until its instance has exited, so that its memory is free.

    A model that is not loaded is left as it is. A model being loaded is unloaded once ready: unloading it while it
    is still loading would kill its instance.

    Args:
        router_url (str): The root URL of the router (e.g. "http://llamacpp-models-runner:9999").
        model (str): The model name, as listed by the router.
        timeout (float): The maximum number of seconds to wait, a load in progress included.

    Raises:
        RunnerUnreachableError: If the router does not answer.
        RouterError: If the router refuses the request or the model is still loaded after `timeout`.
    """
    deadline = time.monotonic() + timeout
    status = model_status(router_url, model)
    while status.value == LOADING:
        _wait_or_raise(deadline, f"Model '{model}' was still loading after {timeout:g} s and has not been unloaded.")
        status = model_status(router_url, model)
    if status.value not in _READY:
        return

    response = _post(f"{router_url}/models/unload", model, timeout=REQUEST_TIMEOUT_S)
    # A refusal because the model stopped in the meantime is not an error.
    if response.status_code >= 400 and model_status(router_url, model).value in _READY:
        raise RouterError(f"The llama.cpp models runner refused to unload model '{model}': {_error_message(response)}")

    # Any other state means the instance has exited, even if a new request has started loading the model again.
    while model_status(router_url, model).value in _READY:
        _wait_or_raise(deadline, f"Model '{model}' was still loaded {timeout:g} s after the unload request.")


def _parse_status(status: dict[str, object]) -> ModelStatus:
    value = status.get("value")
    exit_code = status.get("exit_code")
    return ModelStatus(
        value=value if isinstance(value, str) else "unknown",
        failed=status.get("failed") is True,
        exit_code=exit_code if isinstance(exit_code, int) else None,
    )


def _get(url: str) -> http.Response:
    try:
        return http.get(url, timeout=REQUEST_TIMEOUT_S)
    except http.ConnectionFailed as e:
        raise RunnerUnreachableError(f"Cannot reach the llama.cpp models runner at {url}: {e}") from e


def _post(url: str, model: str, timeout: float) -> http.Response:
    try:
        return http.post(url, json={"model": model}, timeout=timeout)
    except http.ConnectionFailed as e:
        raise RunnerUnreachableError(f"Cannot reach the llama.cpp models runner at {url}: {e}") from e


def _error_message(response: http.Response) -> str:
    """The `error.message` of a JSON error body, else the response text, else the HTTP status."""
    try:
        payload: object = response.json()
    except ValueError:
        payload = None
    error = cast(dict[str, object], payload).get("error") if isinstance(payload, dict) else None
    message = cast(dict[str, object], error).get("message") if isinstance(error, dict) else error
    if isinstance(message, str) and message:
        return message
    return response.text.strip() or f"HTTP {response.status_code}"


def _wait_or_raise(deadline: float, message: str) -> None:
    if time.monotonic() >= deadline:
        raise RouterError(message)
    time.sleep(POLL_INTERVAL_S)
