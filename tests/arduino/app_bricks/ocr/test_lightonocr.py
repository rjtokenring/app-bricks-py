# SPDX-FileCopyrightText: Copyright (C) Arduino s.r.l. and/or its affiliated companies
#
# SPDX-License-Identifier: MPL-2.0

import json
import math
from pathlib import Path

import pytest

from arduino.app_bricks.ocr import lightonocr, llamacpp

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


def test_metadata_turns_every_text_block_into_a_detection_in_pixels():
    response, size = _recorded("doc-receipt-consola")
    detections = llamacpp.metadata(LIGHTONOCR, response, size)["detections"]

    assert [d["text"] for d in detections] == [
        "BAR CENTRALE",
        "Piazza Duomo 3 - Milano",
        "Caffè espresso 1,20",
        "Cappuccino 1,80",
        "Brioche 1,50",
        "Acqua frizzante 1,00",
        "TOTALE EUR 5,50",
        "Grazie e arrivederci!",
    ]
    width, height = size
    # ![text](62,164,225,209) on the 0-1000 grid of a 1240x600 image
    assert detections[0]["bounding_box_xyxy"] == pytest.approx([62 * width / 1000, 164 * height / 1000, 225 * width / 1000, 209 * height / 1000])
    x1, y1, x2, y2 = detections[0]["bounding_box_xyxy"]
    assert detections[0]["polygon"] == [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
    assert all(0.5 < d["confidence"] <= 1.0 for d in detections)


def test_metadata_keeps_tables_as_html():
    response, size = _recorded("doc-table-arial")
    (table,) = llamacpp.metadata(LIGHTONOCR, response, size)["detections"]
    assert table["text"].startswith("<table")
    assert "<td>Temperatura</td>" in table["text"]


def test_metadata_drops_picture_blocks():
    """On a photo with no text the model describes the picture, in an image block and again as text."""
    response, size = _recorded("notext-3orange")
    content = response["choices"][0]["message"]["content"]
    assert content.startswith("![image](101,0,998,1000) woman in orange shirt")

    detections = llamacpp.metadata(LIGHTONOCR, response, size)["detections"]
    assert not any(d["text"].startswith("woman in orange shirt") for d in detections), "the image block is dropped"
    # what the model wrote as text stays: the brick documents that a picture can come back described
    assert all(d["text"].startswith("A woman with short brown hair") for d in detections)


def test_metadata_handles_continuations_and_empty_blocks():
    content = "![text+](0,0,10,10) continued\n\n![text](0,0,10,10)\n\n![image](0,0,10,10) a dog"
    assert [d["text"] for d in llamacpp.metadata(LIGHTONOCR, _response(content), (10, 10))["detections"]] == ["continued"]
    assert llamacpp.metadata(LIGHTONOCR, _response(""), (10, 10)) == {"detections": []}
    assert llamacpp.metadata(LIGHTONOCR, _response(" \n"), (10, 10)) == {"detections": []}


def test_metadata_keeps_text_written_without_a_placeholder():
    """Text the model writes outside any placeholder is not lost: its box is the whole image."""
    (plain,) = llamacpp.metadata(LIGHTONOCR, _response("Hey, Arduino!", [("Hey", -0.1), (", Arduino!", -0.3)]), (640, 480))["detections"]
    assert plain["text"] == "Hey, Arduino!"
    assert plain["bounding_box_xyxy"] == [0.0, 0.0, 640.0, 480.0]
    assert plain["polygon"] == [[0.0, 0.0], [640.0, 0.0], [640.0, 480.0], [0.0, 480.0]]
    assert plain["confidence"] == pytest.approx(math.exp(-0.2))

    leading = "Hey\n\n![text](0,500,1000,1000) Arduino"
    detections = llamacpp.metadata(LIGHTONOCR, _response(leading), (100, 100))["detections"]
    assert [(d["text"], d["bounding_box_xyxy"]) for d in detections] == [("Hey", [0.0, 0.0, 100.0, 100.0]), ("Arduino", [0.0, 50.0, 100.0, 100.0])]


def test_request_body_asks_for_grounding_with_log_probabilities():
    png = "iVBORw0KGgo"
    body = llamacpp.request_body(LIGHTONOCR, "LightOnOCR-3-0.8B.Q4_K_M-multimodal", png)
    assert body["model"] == "LightOnOCR-3-0.8B.Q4_K_M-multimodal"
    assert body["logprobs"] is True
    assert body["temperature"] == 0.0
    image, prompt = body["messages"][0]["content"]
    assert image["image_url"]["url"] == f"data:image/png;base64,{png}"
    assert prompt == {"type": "text", "text": "grounding"}
    assert llamacpp.request_body(LIGHTONOCR, "m", "/9j/4AAQ")["messages"][0]["content"][0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
