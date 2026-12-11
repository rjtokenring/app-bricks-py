# SPDX-FileCopyrightText: Copyright (C) Arduino s.r.l. and/or its affiliated companies
#
# SPDX-License-Identifier: MPL-2.0

import json
import math
import re
from email.message import Message
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from arduino.app_bricks import ocr as ocr_module
from arduino.app_bricks.ocr import OCR, OcrError, lightonocr, llamacpp
from arduino.app_utils import http

MODEL = "llamacpp:LightOnOCR-3-0.8B.Q4_K_M-multimodal"
LIGHTONOCR = lightonocr.MODEL_TYPE

# Answers of LightOnOCR-3-0.8B (mradermacher/LightOnOCR-3-0.8B-GGUF Q4_K_M, llama.cpp runner on the
# VENTUNO Q NPU) to the grounding prompt, with their token log-probabilities, and the size of the
# image each one was read from.
RECORDED = {r["id"]: r for r in json.loads((Path(__file__).parent / "data" / "lightonocr_grounding.json").read_text(encoding="utf-8"))}


def _recorded(case: str) -> tuple[dict, tuple[int, int]]:
    record = RECORDED[case]
    return record["response"], tuple(record["image_size"])


def _response(content: str, tokens: list[tuple[str, float]] | None = None) -> dict:
    choice: dict = {"message": {"role": "assistant", "content": content}, "finish_reason": "stop"}
    if tokens is not None:
        choice["logprobs"] = {"content": [{"token": t, "logprob": lp} for t, lp in tokens]}
    return {"choices": [choice]}


def _jpeg(width: int, height: int) -> bytes:
    ok, encoded = cv2.imencode(".jpg", np.zeros((height, width, 3), dtype=np.uint8))
    assert ok
    return encoded.tobytes()


# ---------------------------------------------------------------------------
# What every llama.cpp model shares
# ---------------------------------------------------------------------------

# A model family that answers with one line of text per block, read over the whole image.
LINES = llamacpp.ModelType(
    name="Lines",
    name_prefix="lines-",
    prompt="read",
    max_tokens=16,
    parse=lambda content: [llamacpp.Block(m.start(), m.end(), (0.0, 0.0, 1.0, 1.0)) for m in re.finditer(r"[^\n]+", content)],
)


def test_request_body_takes_the_prompt_and_length_of_the_model_type():
    png = "iVBORw0KGgo"
    body = llamacpp.request_body(LINES, "lines-1B-Q4_0", png)
    assert body["model"] == "lines-1B-Q4_0"
    assert body["max_tokens"] == 16
    assert body["logprobs"] is True
    assert body["temperature"] == 0.0
    image, prompt = body["messages"][0]["content"]
    assert image["image_url"]["url"] == f"data:image/png;base64,{png}"
    assert prompt == {"type": "text", "text": "read"}
    assert llamacpp.request_body(LINES, "m", "/9j/4AAQ")["messages"][0]["content"][0]["image_url"]["url"].startswith("data:image/jpeg;base64,")


def test_metadata_turns_the_blocks_of_the_model_type_into_detections_in_pixels():
    detections = llamacpp.metadata(LINES, _response(" first \n \nsecond"), (640, 480))["detections"]
    assert [d["text"] for d in detections] == ["first", "second"], "blank blocks are dropped, text is stripped"
    assert detections[0]["bounding_box_xyxy"] == [0.0, 0.0, 640.0, 480.0]
    assert detections[0]["polygon"] == [[0.0, 0.0], [640.0, 0.0], [640.0, 480.0], [0.0, 480.0]]


def test_model_type_matches_the_family_in_any_quantization():
    assert LINES.matches("Lines-1B.Q8_0-multimodal")
    assert not LINES.matches("other-lines-1B")


def test_confidence_is_the_geometric_mean_of_the_token_probabilities_of_the_block():
    content = "![title](0,0,1000,500) Hello\n\n![text](0,500,1000,1000) World"
    tokens = [("![title](0,0,1000,500)", -0.01), (" Hel", -0.1), ("lo", -0.5), ("\n\n", -2.0), ("![text](0,500,1000,1000)", -0.01), (" World", -0.2)]
    detections = llamacpp.metadata(LIGHTONOCR, _response(content, tokens), (100, 100))["detections"]

    # the placeholders and the blank lines between blocks do not count
    assert detections[0]["confidence"] == pytest.approx(math.exp((-0.1 - 0.5) / 2))
    assert detections[1]["confidence"] == pytest.approx(math.exp(-0.2))


def test_confidence_counts_tokens_by_bytes():
    """A token can hold half of a multi-byte character: the runner then reports its bytes."""
    content = "![text](0,0,10,10) Città"
    head = "![text](0,0,10,10) Citt"
    entries = [
        {"token": head, "logprob": -0.1, "bytes": list(head.encode())},
        {"token": "", "logprob": -0.3, "bytes": [0xC3]},
        {"token": "", "logprob": -0.7, "bytes": [0xA0]},
    ]
    response = {"choices": [{"message": {"content": content}, "logprobs": {"content": entries}}]}
    (detection,) = llamacpp.metadata(LIGHTONOCR, response, (10, 10))["detections"]
    assert detection["text"] == "Città"
    # the first token holds the placeholder and "Citt": it counts, as it overlaps the text
    assert detection["confidence"] == pytest.approx(math.exp((-0.1 - 0.3 - 0.7) / 3))


def test_confidence_is_one_without_token_probabilities():
    content = "![text](0,0,10,10) Hello"
    assert llamacpp.metadata(LIGHTONOCR, _response(content), (10, 10))["detections"][0]["confidence"] == 1.0
    mismatched = _response(content, [("something else", -5.0)])
    assert llamacpp.metadata(LIGHTONOCR, mismatched, (10, 10))["detections"][0]["confidence"] == 1.0


# ---------------------------------------------------------------------------
# The brick on a llama.cpp model
# ---------------------------------------------------------------------------


class FakePost:
    """Stand-in for http.post: answers with the queued (status, body) pairs, or raises a queued exception."""

    def __init__(self, *answers: tuple[int, object] | Exception):
        self.answers = list(answers)
        self.calls: list[tuple[str, dict]] = []

    def __call__(self, url: str, **kwargs) -> http.Response:
        self.calls.append((url, kwargs["json"]))
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        status, body = answer
        return http.Response(status, Message(), json.dumps(body).encode())


def _make_ocr(monkeypatch: pytest.MonkeyPatch, post: FakePost, model: str = MODEL, **kwargs) -> OCR:
    monkeypatch.setattr("arduino.app_bricks.ocr.get_brick_configured_model", lambda brick_id, brick_config=None: model)
    monkeypatch.setattr("arduino.app_bricks.ocr.resolve_address", lambda host: host)
    monkeypatch.setattr("arduino.app_bricks.ocr.http.post", post)
    monkeypatch.setattr("arduino.app_bricks.ocr._RETRY_INTERVAL_SEC", 0.01)
    return OCR(**kwargs)


def test_extract_text_reads_with_the_llamacpp_runner(monkeypatch: pytest.MonkeyPatch):
    response, size = _recorded("doc-receipt-consola")
    post = FakePost((200, response))
    ocr = _make_ocr(monkeypatch, post, single_line=False)

    result = ocr.extract_text(_jpeg(*size))

    url, body = post.calls[0]
    assert url == "http://llamacpp-models-runner:9999/v1/chat/completions"
    assert body["model"] == "LightOnOCR-3-0.8B.Q4_K_M-multimodal"
    assert result.text.splitlines()[0] == "BAR CENTRALE"
    assert len(result.detections) == 8
    assert result.detections[0].bounding_box_xyxy == (round(62 * 1.24), round(164 * 0.6), round(225 * 1.24), round(209 * 0.6))


def test_extract_text_maps_llamacpp_boxes_to_the_original_image(monkeypatch: pytest.MonkeyPatch):
    """A 4032x3024 frame is sent at 2048x1536; the grid boxes still land on the original pixels."""
    post = FakePost((200, _response("![text](250,500,750,600) Hello", [("![text](250,500,750,600)", 0.0), (" Hello", 0.0)])))
    ocr = _make_ocr(monkeypatch, post)

    result = ocr.extract_text(np.zeros((3024, 4032, 3), dtype=np.uint8))

    assert result.detections[0].bounding_box_xyxy == (1008, 1512, 3024, 1814)
    assert result.detections[0].polygon == [(1008, 1512), (3024, 1512), (3024, 1814), (1008, 1814)]


def test_default_timeout_follows_the_model(monkeypatch: pytest.MonkeyPatch):
    assert _make_ocr(monkeypatch, FakePost())._timeout == llamacpp.DEFAULT_TIMEOUT_SEC
    assert _make_ocr(monkeypatch, FakePost(), timeout=5)._timeout == 5
    assert _make_ocr(monkeypatch, FakePost(), model="easy-ocr")._timeout == 30.0


def test_extract_text_returns_what_was_read_of_a_cut_answer(monkeypatch: pytest.MonkeyPatch):
    content = "![text](0,0,1000,500) first block\n\n![text](0,500,1000,1000) second bl"
    answer = _response(content)
    answer["choices"][0]["finish_reason"] = "length"
    ocr = _make_ocr(monkeypatch, FakePost((200, answer)))
    assert ocr.extract_text(_jpeg(16, 16)).text == "first block second bl"


def test_single_line_joins_the_lines_of_a_block(monkeypatch: pytest.MonkeyPatch):
    content = "![text](0,0,1000,500) first line\nsecond line\n\n![text](0,500,1000,1000) last"
    ocr = _make_ocr(monkeypatch, FakePost((200, _response(content)), (200, _response(content))))
    assert ocr.extract_text(_jpeg(16, 16)).text == "first line second line last"
    assert ocr.extract_text(_jpeg(16, 16), single_line=False).text == "first line\nsecond line\nlast"


def test_extract_text_retries_while_the_runner_starts(monkeypatch: pytest.MonkeyPatch):
    response, size = _recorded("label-02-verdana-44-cam")
    post = FakePost(http.ConnectionFailed("refused"), (503, {"error": {"message": "Loading model"}}), (200, response))
    ocr = _make_ocr(monkeypatch, post)
    assert ocr.extract_text(_jpeg(*size)).text == "Perché più caffè? Città e università!"
    assert len(post.calls) == 3


def test_extract_text_raises_when_the_model_is_rejected(monkeypatch: pytest.MonkeyPatch):
    ocr = _make_ocr(monkeypatch, FakePost((400, {"error": {"message": "model not found"}})))
    with pytest.raises(OcrError, match="model not found"):
        ocr.extract_text(_jpeg(16, 16))


def test_extract_text_raises_when_the_runner_is_unreachable(monkeypatch: pytest.MonkeyPatch):
    post = FakePost(*[http.ConnectionFailed("refused")] * 100)
    ocr = _make_ocr(monkeypatch, post, timeout=0.05)
    with pytest.raises(OcrError):
        ocr.extract_text(_jpeg(16, 16))


def test_allowlist_is_refused_with_the_llamacpp_model(monkeypatch: pytest.MonkeyPatch):
    with pytest.raises(ValueError, match="allowlist"):
        _make_ocr(monkeypatch, FakePost(), allowlist="0123456789")


def test_easyocr_stays_the_default_model(monkeypatch: pytest.MonkeyPatch):
    """With no model in app.yaml the brick reads with EasyOCR, through its own runner."""
    monkeypatch.setattr("arduino.app_internal.core.module.get_app_config", lambda: None)
    monkeypatch.setattr("arduino.app_bricks.ocr.resolve_address", lambda host: host)
    ocr = OCR()
    assert ocr._llamacpp_model is None
    assert ocr._ws_send_url == "ws://ocr-runner:5000"


@pytest.mark.parametrize("model", ["llamacpp:LightOnOCR-3-0.8B.Q4_K_M-multimodal", "llamacpp:lightonocr-3-0.8b-q8_0"])
def test_the_model_type_follows_the_model_name(monkeypatch: pytest.MonkeyPatch, model: str):
    assert _make_ocr(monkeypatch, FakePost(), model=model)._llamacpp_type is LIGHTONOCR


@pytest.mark.parametrize("model", ["llamacpp:LightOnOCR-2-1B-Q8_0-multimodal", "llamacpp:Qwen3.5-0.8B-Q4_K_M-multimodal"])
def test_a_llamacpp_model_of_no_known_type_is_refused(monkeypatch: pytest.MonkeyPatch, model: str):
    """Another model would be asked with a prompt it does not know, and its answer read with a format it does not write."""
    with pytest.raises(OcrError, match="cannot read with") as error:
        _make_ocr(monkeypatch, FakePost(), model=model)
    assert "LightOnOCR 3" in error.value.hint


def test_every_catalog_llamacpp_model_of_the_brick_has_a_model_type():
    catalog = yaml.safe_load((Path(__file__).resolve().parents[4] / "models" / "models-list.yaml").read_text(encoding="utf-8"))["models"]
    models = [
        model
        for entry in catalog
        for model, spec in entry.items()
        if model.startswith(llamacpp.MODEL_PREFIX) and any(brick["id"] == "arduino:ocr" for brick in spec.get("bricks") or [])
    ]
    assert models, "the catalog offers a llama.cpp model to the OCR brick"
    for model in models:
        name = model.removeprefix(llamacpp.MODEL_PREFIX)
        assert any(model_type.matches(name) for model_type in ocr_module._LLAMACPP_MODEL_TYPES), model
