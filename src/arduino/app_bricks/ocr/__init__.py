# SPDX-FileCopyrightText: Copyright (C) Arduino s.r.l. and/or its affiliated companies
#
# SPDX-License-Identifier: MPL-2.0

import base64
import json
import threading
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import cv2
import numpy as np
from websockets.exceptions import ConnectionClosed
from websockets.sync.client import connect

from arduino.app_internal.core import get_brick_config, get_brick_configured_model, resolve_address
from arduino.app_utils import AppError, Logger, brick, http
from arduino.app_utils.image.adjustments import compress_to_jpeg

from . import lightonocr, llamacpp

logger = Logger("OCR")

_RUNNER_HOST = "ocr-runner"  # EasyOCR runner of the arduino:easyocr service
_WS_SEND_PORT = 5000  # model runner websocket input (frames in)
_WS_RECV_PORT = 5001  # model runner websocket output (results out)
_RETRY_INTERVAL_SEC = 1.0
_DEFAULT_TIMEOUT_SEC = 30.0  # EasyOCR; the llama.cpp models have their own, see llamacpp.DEFAULT_TIMEOUT_SEC
# The families of llama.cpp models the brick can read with.
_LLAMACPP_MODEL_TYPES = (lightonocr.MODEL_TYPE,)

# Images are downscaled before being sent so that their longest side is at most this.
# The detector network works on an 800x608 letterbox of the whole image, so detection
# gains nothing above that; the recognizer reads each detected region resized to 64 px of
# height, so some extra resolution helps it read text the detector found. 2048 px keeps
# that margin while the payload stays well under the runner's 1 MiB websocket limit.
_MAX_IMAGE_SIDE = 2048
# Upper bound for the encoded image on the wire (the runner's websocket rejects messages
# above 1 MiB, base64 and JSON framing included).
_MAX_PAYLOAD_BYTES = 1_000_000
_JPEG_QUALITIES = (85, 70, 55)
_VALID_ROTATIONS = (90, 180, 270)


class OcrError(AppError):
    """Raised when the model cannot read.

    The model is a llama.cpp model the brick cannot read with, or its runner cannot be
    reached or does not answer in time.
    """


@dataclass
class TextDetection:
    """One piece of text found in the image.

    Attributes:
        text (str): The recognized text.
        confidence (float): Recognition confidence in [0.0, 1.0].
        bounding_box_xyxy (tuple[int, int, int, int]): (x1, y1, x2, y2) axis-aligned
            box enclosing the text, in pixel coordinates of the image passed to
            `extract_text`.
        polygon (list[tuple[int, int]]): The 4 (x, y) vertices of the detected text
            region, in pixel coordinates of the image passed to `extract_text`,
            ordered top-left, top-right, bottom-right, bottom-left of the text as
            read: for text read through `rotation` the first vertex is where the
            text starts, not the image's top-left corner. They differ from the
            bounding box when the text is slanted.
    """

    text: str
    confidence: float
    bounding_box_xyxy: tuple[int, int, int, int]
    polygon: list[tuple[int, int]]


@dataclass
class OcrResult:
    """The text extracted from one image.

    Converting the result to a string (`str(result)` or `print(result)`) yields
    the full extracted text.

    Attributes:
        text (str): Every recognized string joined in reading order (top to
            bottom, left to right), by single spaces or, when `single_line` is
            False, by newlines. Empty when no text was found.
        detections (list[TextDetection]): One entry per piece of text found, in
            reading order, each with its position and confidence.
    """

    text: str
    detections: list[TextDetection] = field(default_factory=list[TextDetection])

    def __str__(self) -> str:
        return self.text


@brick
class OCR:
    """Extracts text from images (OCR) with the model configured for the Brick.

    The brick sends each image to the model and returns the recognized text with
    per-detection positions and confidences:

        ocr = OCR()
        result = ocr.extract_text(image)
        print(result.text)

    Two models read the text, chosen with the `model` of the Brick in `app.yaml`:

    - `easy-ocr` (default), EasyOCR on the NPU: one detection per word or line
      of text, with a polygon that follows slanted text. It reads unaccented
      English text, and the model reads the whole image at 800x608, so text has
      to be reasonably large in the frame to be found (roughly at least 1.5% of
      the image height).
    - `llamacpp:LightOnOCR-3-0.8B.Q4_K_M-multimodal`, LightOnOCR 3 0.8B on the llama.cpp
      runner: one detection per block of text (a title, a paragraph, a line of
      a receipt, a table), with the axis-aligned box of the block as polygon. It
      reads accented text and text in any orientation, and returns tables as
      HTML `<table>` markup; the text of a block can carry Markdown markup,
      such as `#` before a heading. The confidence of a block is the geometric
      mean of the probabilities of its tokens. `allowlist` is not supported,
      and `rotation` is not needed and has no effect. A picture with no text in
      it can come back with a description of the picture as its text.

    Of the llama.cpp models, the brick reads with the LightOnOCR 3 family, any
    quantization (`llamacpp:LightOnOCR-3-...`); another llama.cpp model is refused.

    Images larger than 2048 px on their longest side are downscaled before being
    sent. Positions in the result are always in the coordinates of the image
    you passed in.
    """

    def __init__(
        self,
        confidence: float = 0.3,
        allowlist: str | None = None,
        rotation: Iterable[int] | int | None = None,
        single_line: bool = True,
        timeout: float | None = None,
    ) -> None:
        """Initialize the OCR brick.

        Args:
            confidence (float): Minimum recognition confidence for a piece of
                text to be reported, in [0.0, 1.0]. Detections below it are dropped
                from the result. Default is 0.3; pass 0.0 to report everything the
                model finds.
            allowlist (str): Restrict recognition to these characters, e.g.
                "0123456789" to read only digits. Applied by the model runner while
                decoding, so it improves accuracy on constrained text rather than
                just filtering the output. EasyOCR only. Default is None (no
                restriction).
            rotation (Iterable[int] | int): Extra orientations to read the image
                at, as angles in degrees among 90, 180 and 270, counter-clockwise:
                e.g. `90` for text running top to bottom, `270` for text running
                bottom to top, `180` for an upside-down image, `[90, 270]` when the
                direction is unknown. The whole image is read upright and turned by
                each angle, and the orientation that reads most confidently is
                returned; a turned one wins only when it is clearly more confident.
                Positions are always in the coordinates of the image passed in.
                Each angle costs one more full reading of the image. Default is
                None (upright only). Can be overridden per call in `extract_text`.
                The llama.cpp model reads text in any orientation and ignores it.
            single_line (bool): Join every recognized piece of text with single
                spaces, so `result.text` is one line. Default is True. Pass False
                to join them with newlines instead, one piece of text per line,
                e.g. to keep the rows of a label or a page apart. Can be
                overridden per call in `extract_text`.
            timeout (float): Maximum seconds `extract_text` waits for the model
                runner, connection retries included. Default is None: 30 seconds
                for EasyOCR, 60 for the llama.cpp model, which writes the text
                token by token, so a full page takes longer than a label.

        Raises:
            ValueError: If `confidence` is not a number in [0.0, 1.0],
                `rotation` contains an angle other than 90, 180 or 270, or
                `allowlist` is set for the llama.cpp model.
            OcrError: If the model is a llama.cpp model the brick cannot read with.
        """
        self._confidence = self._validate_min_confidence(confidence)
        self._allowlist = allowlist
        self._rotation = self._validate_rotation(rotation)
        self._single_line = bool(single_line)
        self._timeout = _DEFAULT_TIMEOUT_SEC if timeout is None else timeout
        # extract_text calls are serialized so each sent image matches its own answer
        self._lock = threading.Lock()

        brick_config = get_brick_config(self.__class__)
        model = get_brick_configured_model(brick_config.get("id") if brick_config else None, brick_config=brick_config) or ""
        self._llamacpp_model: str | None = None
        if model.startswith(llamacpp.MODEL_PREFIX):
            if allowlist:
                raise ValueError(f"allowlist is not supported by the llama.cpp model '{model}': it is an EasyOCR option.")
            self._llamacpp_model = model.removeprefix(llamacpp.MODEL_PREFIX)
            model_type = next((t for t in _LLAMACPP_MODEL_TYPES if t.matches(self._llamacpp_model)), None)
            if model_type is None:
                raise OcrError(
                    f"The OCR brick cannot read with the llama.cpp model '{model}'.",
                    hint=f"Use a model of the supported families: {', '.join(t.name for t in _LLAMACPP_MODEL_TYPES)}.",
                )
            self._llamacpp_type = model_type
            self._timeout = llamacpp.DEFAULT_TIMEOUT_SEC if timeout is None else timeout
            self._host = resolve_address(llamacpp.RUNNER_HOST)
            self._chat_url = f"http://{self._host}:{llamacpp.RUNNER_PORT}/v1/chat/completions"
            logger.info(f"[{self.__class__.__name__}] Model: {model}, host: {self._host}")
            return

        self._host = resolve_address(_RUNNER_HOST)
        self._ws_send_url = f"ws://{self._host}:{_WS_SEND_PORT}"
        self._ws_recv_url = f"ws://{self._host}:{_WS_RECV_PORT}"
        logger.info(f"[{self.__class__.__name__}] Host: {self._host}")

    def extract_text(
        self,
        image: np.ndarray | bytes | str | Path,
        rotation: Iterable[int] | int | None = None,
        single_line: bool | None = None,
    ) -> OcrResult:
        """Extract the text visible in an image.

        Blocks until the model runner answers. Concurrent calls are serialized,
        so each image is matched with its own result. Large images are downscaled
        to 2048 px on the longest side before being sent; positions in the result
        are mapped back to the coordinates of `image`.

        Args:
            image (np.ndarray | bytes | str | Path): The image to read: a numpy
                array in BGR channel order (as returned by `Camera.capture()`),
                the raw bytes of an encoded image file (e.g. JPEG or PNG), or a
                path to an image file.
            rotation (Iterable[int] | int): Override the constructor's `rotation`
                for this call only, e.g. `90` for an image whose text runs top to
                bottom. None (default) uses the constructor value; pass `[]` to
                read upright only for this call.
            single_line (bool): Override the constructor's `single_line` for this
                call only: True joins every recognized piece of text with single
                spaces, False with newlines. None (default) uses the constructor
                value.

        Returns:
            OcrResult: The extracted text, with one `TextDetection` per piece of
                text found. `result.text` is empty when no text was recognized.

        Raises:
            TypeError: If `image` is not one of the supported types.
            ValueError: If `image` could not be decoded, or `rotation` contains
                an angle other than 90, 180 or 270.
            FileNotFoundError: If `image` is a path that does not exist.
            OcrError: If the model runner cannot be reached or does not answer
                within the configured timeout.
        """
        rotation = self._rotation if rotation is None else self._validate_rotation(rotation)
        single_line = self._single_line if single_line is None else bool(single_line)

        encoded, scale, size = self._encode_image(image)
        if self._llamacpp_model is not None:
            with self._lock:
                response = self._chat(llamacpp.request_body(self._llamacpp_type, self._llamacpp_model, encoded))
            return self._parse_metadata(llamacpp.metadata(self._llamacpp_type, response, size), self._confidence, scale, single_line)

        payload = json.dumps({"frame": encoded})
        # The runner keeps these settings across calls (and clients), so they are
        # restated on every request to make each call self-contained.
        config = json.dumps({"config": {"allowlist": self._allowlist or "", "rotation": rotation}})
        with self._lock:
            metadata = self._request(payload, config)
        return self._parse_metadata(metadata, self._confidence, scale, single_line)

    @staticmethod
    def _validate_min_confidence(value: object) -> float:
        """Normalize a minimum-confidence value, rejecting anything outside [0.0, 1.0]."""
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.0 <= float(value) <= 1.0:
            raise ValueError(f"confidence must be a number in [0.0, 1.0], got {value!r}")
        return float(value)

    @staticmethod
    def _validate_rotation(value: object) -> list[int]:
        """Normalize a rotation value into a sorted list of distinct angles among 90, 180, 270."""
        if value is None:
            return []
        items: list[object]
        if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
            items = [value]
        else:
            items = list(cast(Iterable[object], value))
        angles: set[int] = set()
        for item in items:
            if isinstance(item, bool) or not isinstance(item, (int, float)) or int(item) != item:
                raise ValueError(f"rotation must be angles in degrees among {_VALID_ROTATIONS}, got {item!r}")
            angle = int(item) % 360
            if angle == 0:
                continue  # upright is always read
            if angle not in _VALID_ROTATIONS:
                raise ValueError(f"rotation must be angles in degrees among {_VALID_ROTATIONS}, got {item!r}")
            angles.add(angle)
        return sorted(angles)

    @staticmethod
    def _encode_image(image: object) -> tuple[str, tuple[float, float], tuple[int, int]]:
        """Turn any supported image input into a base64-encoded image for the runner.

        Images whose longest side exceeds `_MAX_IMAGE_SIDE` are downscaled and JPEG
        encoded; the encoding quality (then the size) is lowered until the payload fits
        the runner's websocket limit. Encoded inputs that already fit are sent as they
        are, without recompression.

        Returns:
            tuple[str, tuple[float, float], tuple[int, int]]: The base64 payload, the
                (x, y) scale applied to the image, i.e. sent size / original size, and
                the (width, height) of the sent image.
        """
        raw: bytes | None = None
        frame: np.ndarray | None
        # `image` is whatever the caller passed: the isinstance chain is the contract,
        # and the casts only restore the parameters narrowing an untyped value drops.
        if isinstance(image, np.ndarray):
            frame = cast(np.ndarray, image)
        elif isinstance(image, (bytes, bytearray, memoryview)):
            raw = bytes(cast(bytes | bytearray | memoryview, image))
            frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        elif isinstance(image, (str, Path)):
            path = Path(image)
            if not path.is_file():
                raise FileNotFoundError(f"Image file not found: {path}")
            raw = path.read_bytes()
            frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        else:
            raise TypeError(f"Unsupported image type {type(image).__name__}: pass a numpy array, encoded image bytes, or a file path.")

        if frame is None or frame.ndim not in (2, 3) or frame.size == 0:
            raise ValueError("The image could not be decoded: pass a valid JPEG/PNG or a numpy image array.")

        height, width = frame.shape[:2]
        if raw is not None and max(height, width) <= _MAX_IMAGE_SIDE and OCR._payload_size(raw) <= _MAX_PAYLOAD_BYTES:
            return base64.b64encode(raw).decode("utf-8"), (1.0, 1.0), (width, height)

        scale = min(1.0, _MAX_IMAGE_SIDE / max(height, width))
        while True:
            resized, scales = OCR._downscale(frame, scale)
            for quality in _JPEG_QUALITIES:
                jpeg = compress_to_jpeg(resized, quality)
                if jpeg is None:
                    raise ValueError("The image could not be encoded to JPEG.")
                data = jpeg.tobytes()
                if OCR._payload_size(data) <= _MAX_PAYLOAD_BYTES:
                    return base64.b64encode(data).decode("utf-8"), scales, (resized.shape[1], resized.shape[0])
            # Extremely noisy image: shrink further until it fits.
            scale *= 0.8

    @staticmethod
    def _downscale(frame: np.ndarray, scale: float) -> tuple[np.ndarray, tuple[float, float]]:
        """Resize `frame` by `scale` (<= 1), returning the frame and the exact per-axis scales applied."""
        height, width = frame.shape[:2]
        if scale >= 1.0:
            return frame, (1.0, 1.0)
        new_width, new_height = max(1, round(width * scale)), max(1, round(height * scale))
        resized = cv2.resize(frame, (new_width, new_height), interpolation=cv2.INTER_AREA)
        return resized, (new_width / width, new_height / height)

    @staticmethod
    def _payload_size(data: bytes) -> int:
        """Bytes the encoded image occupies on the wire (base64, without the JSON framing)."""
        return 4 * ((len(data) + 2) // 3)

    def _request(self, payload: str, config: str) -> dict[str, Any]:
        """Send one frame to the model runner and return the metadata it answers with.

        The configuration is sent before the frame on the same socket, so the runner
        applies it to this image. The result socket is connected before the frame is
        sent, so the runner's broadcast cannot be missed. Connection errors are
        retried until the deadline: the runner container may still be starting up.
        """
        deadline = time.monotonic() + self._timeout
        last_error: Exception | None = None
        while time.monotonic() < deadline:
            try:
                with connect(self._ws_recv_url) as recv_ws, connect(self._ws_send_url) as send_ws:
                    send_ws.send(config)
                    send_ws.send(payload)
                    try:
                        message = recv_ws.recv(timeout=max(deadline - time.monotonic(), 0.1))
                    except TimeoutError as e:
                        raise OcrError(
                            f"The OCR model runner accepted the image but did not answer within {self._timeout:.0f}s.",
                            hint="Check the OCR container logs; if the board is under heavy load, retry with a larger `timeout`.",
                        ) from e
                    data = cast(dict[str, Any], json.loads(message))
                    metadata = data.get("metadata")
                    return cast(dict[str, Any], metadata) if isinstance(metadata, dict) else {}
            except (OSError, ConnectionClosed) as e:
                last_error = e
                logger.debug(f"OCR model runner not reachable yet ({e}); retrying...")
                time.sleep(_RETRY_INTERVAL_SEC)
        raise OcrError(
            f"Could not reach the OCR model runner at '{self._host}' within {self._timeout:.0f}s.",
            hint="Check that the OCR container is up and healthy, then try again.",
        ) from last_error

    def _chat(self, body: dict[str, Any]) -> dict[str, Any]:
        """Send one chat completion request to the llama.cpp runner and return its response.

        Connection failures and 503 answers (the runner is starting or loading the model)
        are retried until the deadline.
        """
        deadline = time.monotonic() + self._timeout
        last_error: str = ""
        while (remaining := deadline - time.monotonic()) > 0:
            try:
                response = http.post(self._chat_url, json=body, timeout=remaining)
            except http.ConnectionFailed as e:
                last_error = str(e)
            else:
                if response.status_code == 200:
                    answer = cast(dict[str, Any], response.json())
                    if answer.get("choices") and answer["choices"][0].get("finish_reason") == "length":
                        logger.warning(
                            f"The text was cut at {self._llamacpp_type.max_tokens} tokens: the end of the image is missing from the result."
                        )
                    return answer
                if response.status_code != 503:
                    raise OcrError(
                        f"The llama.cpp runner rejected the request for model '{self._llamacpp_model}': {response.text[:200]}",
                        hint="Check that the model is downloaded, and the llama.cpp runner logs.",
                    )
                last_error = response.text[:200]
            logger.debug(f"llama.cpp runner not ready yet ({last_error}); retrying...")
            time.sleep(min(_RETRY_INTERVAL_SEC, max(deadline - time.monotonic(), 0.0)))
        raise OcrError(
            f"The llama.cpp runner at '{self._host}' did not answer within {self._timeout:.0f}s: {last_error}",
            hint="Check that the llama.cpp runner container is up and healthy; if the board is under heavy load, retry with a larger `timeout`.",
        )

    @staticmethod
    def _parse_metadata(
        metadata: dict[str, Any],
        min_confidence: float = 0.0,
        scale: tuple[float, float] = (1.0, 1.0),
        single_line: bool = False,
    ) -> OcrResult:
        """Build an OcrResult out of the model runner's metadata payload.

        Detections below `min_confidence` are dropped, and the result text is
        rebuilt from the kept detections (they arrive in reading order), joined by
        newlines or, when `single_line` is set, by single spaces, with the line
        breaks inside a detection turned into spaces as well. Positions are
        divided by `scale` (the x, y downscale applied before sending) so they
        refer to the original image.
        """
        scale_x, scale_y = scale

        def to_original(x: float, y: float) -> tuple[int, int]:
            return round(float(x) / scale_x), round(float(y) / scale_y)

        detections: list[TextDetection] = []
        for det in metadata.get("detections", []):
            try:
                x1, y1, x2, y2 = det["bounding_box_xyxy"]
                detection = TextDetection(
                    text=str(det["text"]),
                    confidence=float(det["confidence"]),
                    bounding_box_xyxy=(*to_original(x1, y1), *to_original(x2, y2)),
                    polygon=[to_original(x, y) for x, y in det["polygon"]],
                )
            except (KeyError, TypeError, ValueError) as e:
                logger.warning(f"Skipping malformed detection {det!r}: {e}")
                continue
            if detection.confidence >= min_confidence:
                detections.append(detection)

        if single_line:
            text = " ".join(" ".join(d.text.split()) for d in detections)
        else:
            text = "\n".join(d.text for d in detections)
        return OcrResult(text=text, detections=detections)


__all__ = [
    "OCR",
    "OcrError",
    "OcrResult",
    "TextDetection",
]
