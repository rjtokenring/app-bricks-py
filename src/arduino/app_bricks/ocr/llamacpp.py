# SPDX-FileCopyrightText: Copyright (C) Arduino s.r.l. and/or its affiliated companies
#
# SPDX-License-Identifier: MPL-2.0

"""Text reading with an OCR model served by the llama.cpp models runner.

What every model shares lives here: the runner, the chat completion request, the confidence
from the token log-probabilities, and the detections in pixels. What tells one model from
another (the prompt it is asked with and how its answer is cut into blocks of text with their
boxes) is a `ModelType`, one per model family in its own module.

`metadata` turns an answer into the metadata payload the EasyOCR runner sends, so every model
shares the same result parsing.
"""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple, cast

RUNNER_HOST = "llamacpp-models-runner"
RUNNER_PORT = 9999
MODEL_PREFIX = "llamacpp:"

# Long enough for 2048 generated tokens at the ~50 tokens/s the models decode on the
# VENTUNO Q NPU, plus the image encoding and the model load of the first request.
DEFAULT_TIMEOUT_SEC = 60.0


class Block(NamedTuple):
    """A block of text in a model answer: content[start:end], with its box."""

    start: int
    end: int
    # left, top, right, bottom as fractions of the image width and height
    box: tuple[float, float, float, float]


@dataclass(frozen=True)
class ModelType:
    """A family of OCR models: how to ask them to read an image, and how to read their answer."""

    name: str
    # The models of the family are the ones whose name starts with this, case ignored.
    name_prefix: str
    prompt: str
    max_tokens: int
    # The blocks of text of an answer, in reading order. Blank blocks are dropped afterwards.
    parse: Callable[[str], list[Block]]

    def matches(self, model: str) -> bool:
        """Whether the model of the given name, without MODEL_PREFIX, is of this family."""
        return model.lower().startswith(self.name_prefix.lower())


def request_body(model_type: ModelType, model: str, image_b64: str) -> dict[str, Any]:
    """The chat completion request that reads the text of one base64-encoded JPEG or PNG image.

    Token log-probabilities are asked for: they make the confidence of each block.
    """
    mime = "image/png" if image_b64.startswith("iVBOR") else "image/jpeg"
    return {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{image_b64}"}},
                    {"type": "text", "text": model_type.prompt},
                ],
            }
        ],
        "temperature": 0.0,
        "max_tokens": model_type.max_tokens,
        "logprobs": True,
    }


def metadata(model_type: ModelType, response: dict[str, Any], size: tuple[int, int]) -> dict[str, Any]:
    """The detections of a chat completion response, in pixels of the image of the given (width, height).

    Each block of text the model type finds in the answer is one detection: its box becomes
    `bounding_box_xyxy` and its four corners the polygon, and its confidence is the geometric
    mean of the probabilities of the tokens of its text, 1.0 when the response carries no
    token probabilities to tell it from. Blocks with no text are left out.
    """
    choice = cast(dict[str, Any], response["choices"][0])
    content = str(choice["message"].get("content") or "")
    logprobs = cast(dict[str, Any], choice.get("logprobs") or {})
    token_spans = _token_spans(content, cast(list[dict[str, Any]], logprobs.get("content") or []))
    width, height = size

    detections: list[dict[str, Any]] = []
    for start, end, (x1, y1, x2, y2) in model_type.parse(content):
        text = content[start:end].strip()
        if not text:
            continue
        left, right = sorted((x1 * width, x2 * width))
        top, bottom = sorted((y1 * height, y2 * height))
        detections.append({
            "text": text,
            "confidence": _confidence(token_spans, content, start, end),
            "bounding_box_xyxy": [left, top, right, bottom],
            "polygon": [[left, top], [right, top], [right, bottom], [left, bottom]],
        })
    return {"detections": detections}


def _token_spans(content: str, tokens: Sequence[dict[str, Any]]) -> list[tuple[int, int, float]]:
    """(start, end, logprob) of every generated token, as byte offsets into the UTF-8 encoded content.

    Bytes, not characters: a token can end in the middle of a multi-byte character.
    """
    spans: list[tuple[int, int, float]] = []
    offset = 0
    for token in tokens:
        raw = token.get("bytes")
        length = len(cast(list[int], raw)) if isinstance(raw, list) else len(str(token.get("token", "")).encode("utf-8"))
        spans.append((offset, offset + length, float(token.get("logprob", 0.0))))
        offset += length
    if offset != len(content.encode("utf-8")):
        return []  # the tokens do not spell the content: no confidence can be told
    return spans


def _confidence(spans: list[tuple[int, int, float]], content: str, start: int, end: int) -> float:
    """Geometric mean of the probabilities of the tokens overlapping the non-blank text in content[start:end]."""
    if not spans:
        return 1.0
    block = content[start:end]
    first = start + (len(block) - len(block.lstrip()))
    last = end - (len(block) - len(block.rstrip()))
    byte_start, byte_end = len(content[:first].encode("utf-8")), len(content[:last].encode("utf-8"))
    logprobs = [logprob for a, b, logprob in spans if a < byte_end and b > byte_start]
    return math.exp(sum(logprobs) / len(logprobs)) if logprobs else 0.0
