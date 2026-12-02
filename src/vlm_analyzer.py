"""Vision Language Model (VLM) integration for Stage 2 frame analysis.

Uses a clean provider interface (`BaseVLMAnalyzer`) so local or remote VLMs can be
swapped without changing the video processor.

Default local provider: Ollama (`http://localhost:11434`) with a lightweight vision
model such as `moondream` (zero extra Python dependencies; talks over local HTTP).
`MockVLMAnalyzer` is strictly for automated tests and is always clearly marked as mock.
"""
from __future__ import annotations

import base64
import json
import re
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Tuple

from src.config import (
    CATEGORY_OTHER,
    CATEGORY_PERSON,
    CATEGORY_VEHICLE,
    DEFAULT_VLM_MODEL,
    DEFAULT_VLM_PROVIDER,
    OLLAMA_BASE_URL,
    SOURCE_VIDEO_MOCK,
    SOURCE_VIDEO_VLM,
)

_VEHICLE_ALIASES = {
    "vehicle", "car", "sedan", "truck", "pickup", "suv", "van",
    "motorcycle", "motorbike", "bus", "bicycle", "bike",
}
_PERSON_ALIASES = {
    "person", "people", "human", "pedestrian", "driver", "guard", "worker", "man", "woman",
}


_DEFAULT_PROMPT = (
    "Describe this surveillance image in one short sentence. "
    "List each clearly visible vehicle or person only once. "
    "Return valid JSON with this exact structure: "
    '{"description": "short description", "objects": '
    '[{"name": "object name", "category": "vehicle"}]}. '
    "Use only vehicle or person as the category, choosing exactly one. "
    "Do not add any other fields or repeat objects. "
    "If no vehicle or person is visible, return an empty objects list."
)


class VLMError(Exception):
    """Base error for VLM operations."""


class VLMUnavailableError(VLMError):
    """Raised when the configured VLM service or model is not available."""


class VLMAnalysisError(VLMError):
    """Raised when VLM inference fails on an image."""


@dataclass(frozen=True)
class VLMAnalysisResult:
    """Structured output returned by a VLM analyzer."""

    description: str
    objects: Tuple[Any, ...]  # Tuple[DetectedObject, ...]
    provider: str
    model_name: str
    source_type: str
    is_mock: bool = False
    raw_response: Optional[str] = None


def _normalize_category(raw_category: Optional[str]) -> str:
    if not raw_category:
        return CATEGORY_OTHER
    cat = str(raw_category).strip().lower()
    if cat == CATEGORY_VEHICLE or cat in _VEHICLE_ALIASES:
        return CATEGORY_VEHICLE
    if cat == CATEGORY_PERSON or cat in _PERSON_ALIASES:
        return CATEGORY_PERSON
    return CATEGORY_OTHER


def _parse_confidence(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    conf = float(value)
    if 0.0 <= conf <= 1.0:
        return round(conf, 4)
    return None

def _extract_json_object(text: str) -> Optional[dict]:
    cleaned = text.strip()
    if not cleaned:
        return None

    # Remove optional Markdown JSON code fences
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned,
                     flags=re.IGNORECASE).strip()

    # Try parsing the complete response first
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, list):
            return {"objects": parsed}
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # Try extracting a JSON object from surrounding text
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(cleaned[start:end + 1])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    # Try extracting a JSON array from surrounding text
    start = cleaned.find("[")
    end = cleaned.rfind("]")
    if start != -1 and end > start:
        try:
            parsed = json.loads(cleaned[start:end + 1])
            if isinstance(parsed, list):
                return {"objects": parsed}
        except json.JSONDecodeError:
            pass

    return None


def parse_vlm_text(raw_text: str) -> Tuple[str, Tuple[Any, ...]]:
    """Parse structured JSON or plain-text VLM output without fabricating detections."""
    from src.models import DetectedObject

    text = (raw_text or "").strip()
    if not text:
        raise VLMAnalysisError("VLM returned an empty response.")

    parsed = _extract_json_object(text)
    if parsed is not None:
        desc = str(parsed.get("description") or "").strip()
        raw_objs = parsed.get("objects")
        objects = []
        seen_names = set()
        if isinstance(raw_objs, list):
            for item in raw_objs:
                if isinstance(item, dict):
                    name = str(item.get("name") or "").strip()
                    cat = _normalize_category(item.get("category"))
                    conf = _parse_confidence(item.get("confidence"))
                elif isinstance(item, str):
                    name = item.strip()
                    cat = CATEGORY_OTHER
                    conf = None
                else:
                    continue
                if not name or name.lower() in seen_names:
                    continue
                seen_names.add(name.lower())
                objects.append(DetectedObject(name=name, category=cat, confidence=conf))
        if not desc:
            desc = text
        return desc, tuple(objects)

    
    # Recover clearly labelled objects from incomplete JSON responses.
    recovered_objects = []
    seen_names = set()

    pattern = r'"name"\s*:\s*"([^"]+)"[^{}]*?"category"\s*:\s*"(vehicle|person|other)"'

    for name, category in re.findall(pattern, text, flags=re.IGNORECASE):
        name = name.strip()
        category = _normalize_category(category)

        if not name or category == CATEGORY_OTHER:
            continue

        if name.lower() in seen_names:
            continue

        seen_names.add(name.lower())
        recovered_objects.append(
            DetectedObject(name=name, category=category, confidence=None)
        )

    desc_match = re.search(r'"description"\s*:\s*"([^"]*)"', text)
    description = desc_match.group(1) if desc_match else text

    return description, tuple(recovered_objects)


class BaseVLMAnalyzer(ABC):
    """Abstract interface for Vision Language Model analyzers."""

    provider_name: str
    model_name: str
    source_type: str

    @abstractmethod
    def is_available(self) -> Tuple[bool, str]:
        """Return (available, human_readable_status)."""

    @abstractmethod
    def analyze_image(self, image_path: Path, context: Optional[str] = None) -> VLMAnalysisResult:
        """Analyze an image file and return a structured VLMAnalysisResult."""


class OllamaVLMAnalyzer(BaseVLMAnalyzer):
    """Local VLM analyzer backed by Ollama's REST API."""

    provider_name = "ollama"
    source_type = SOURCE_VIDEO_VLM

    def __init__(
        self,
        model_name: str = DEFAULT_VLM_MODEL,
        base_url: str = OLLAMA_BASE_URL,
        timeout_seconds: float = 60.0,
    ):
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds

    def _http_json(self, path: str, payload: Optional[dict] = None, timeout: Optional[float] = None) -> dict:
        url = f"{self.base_url}{path}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if payload is not None else {}
        req = urllib.request.Request(url, data=data, headers=headers, method="POST" if payload is not None else "GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout_seconds) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace") if exc.fp else str(exc)
            raise VLMUnavailableError(f"Ollama HTTP {exc.code} at {url}: {body}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise VLMUnavailableError(
                f"Ollama server is not reachable at {self.base_url} ({exc}). "
                f"Start Ollama and pull a vision model with: ollama pull {self.model_name}"
            ) from exc
        except json.JSONDecodeError as exc:
            raise VLMAnalysisError(f"Invalid JSON from Ollama endpoint {url}: {exc}") from exc

    def _matching_installed_model(self, names: list[str]) -> Optional[str]:
        target = self.model_name.lower()
        for name in names:
            low = name.lower()
            if low == target or low == f"{target}:latest":
                return name
        if ":" not in target:
            for name in names:
                if name.lower().split(":", 1)[0] == target:
                    return name
        return None

    def is_available(self) -> Tuple[bool, str]:
        try:
            data = self._http_json("/api/tags", timeout=3.0)
        except VLMError as exc:
            return False, str(exc)

        models = [str(m.get("name", "")) for m in data.get("models", []) if isinstance(m, dict)]
        matched = self._matching_installed_model(models)
        if not matched:
            available_list = ", ".join(models) if models else "none"
            return (
                False,
                f"Ollama is running, but model '{self.model_name}' is not installed "
                f"(installed: {available_list}). Install it with: ollama pull {self.model_name}",
            )
        return True, f"Ollama available (model: {matched})"

    
    def analyze_image(self, image_path: Path, context: Optional[str] = None) -> VLMAnalysisResult:
        path = Path(image_path)
        if not path.is_file():
            raise VLMAnalysisError(f"Image file does not exist: {path}")

        import cv2

        image = cv2.imread(str(path))
        if image is None:
            raise VLMAnalysisError(f"Could not read image: {path}")

        height, width = image.shape[:2]
        scale = min(320 / width, 320 / height, 1.0)
        if scale < 1.0:
            image = cv2.resize(
                image,
                (int(width * scale), int(height * scale)),
                interpolation=cv2.INTER_AREA,
            )

        success, encoded = cv2.imencode(".jpg", image)
        if not success:
            raise VLMAnalysisError("Could not encode image for Ollama.")

        image_b64 = base64.b64encode(encoded.tobytes()).decode("ascii")
        prompt = _DEFAULT_PROMPT if not context else f"{_DEFAULT_PROMPT}\nContext: {context}"

        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "images": [image_b64],
            "stream": False,
            "format": "json",
            "options": {"temperature": 0, "num_predict": 150},
        }

       
        response = self._http_json("/api/generate", payload=payload)

        raw_content = str(response.get("response") or "")

        if not raw_content:
            message = response.get("message")
            if isinstance(message, dict):
                raw_content = str(message.get("content") or "")

        if not raw_content.strip():
            raise VLMAnalysisError("Ollama returned an empty image analysis response.")

        description, objects = parse_vlm_text(raw_content)

        return VLMAnalysisResult(
            description=description,
            objects=objects,
            provider=self.provider_name,
            model_name=self.model_name,
            source_type=self.source_type,
            is_mock=False,
            raw_response=raw_content,
        )




class MockVLMAnalyzer(BaseVLMAnalyzer):
    """Deterministic mock VLM strictly for automated tests.

    Never presents output as real AI analysis: every description is prefixed with
    `[MOCK VLM - TEST ONLY]` and records use `source_type='video_vlm_mock'`.
    """

    provider_name = "mock"
    model_name = "mock-vlm-test-only"
    source_type = SOURCE_VIDEO_MOCK

    def __init__(
        self,
        available: bool = True,
        unavailable_reason: str = "Mock VLM configured as unavailable for testing.",
        responder: Optional[Callable[[Path, Optional[str]], Tuple[str, Tuple[Any, ...]]]] = None,
    ):
        self._available = available
        self._unavailable_reason = unavailable_reason
        self._responder = responder

    def is_available(self) -> Tuple[bool, str]:
        if not self._available:
            return False, self._unavailable_reason
        return True, "Mock VLM available (TEST ONLY - not real AI analysis)"

    def analyze_image(self, image_path: Path, context: Optional[str] = None) -> VLMAnalysisResult:
        if not self._available:
            raise VLMUnavailableError(self._unavailable_reason)
        path = Path(image_path)
        if not path.is_file():
            raise VLMAnalysisError(f"Image file does not exist: {path}")

        if self._responder is not None:
            raw_desc, objs = self._responder(path, context)
        else:
            from src.models import DetectedObject

            raw_desc = f"Test frame {path.name} showing synthetic test vehicle and person."
            objs = (
                DetectedObject(name="mock test vehicle", category=CATEGORY_VEHICLE),
                DetectedObject(name="mock test person", category=CATEGORY_PERSON),
            )

        desc = raw_desc if raw_desc.startswith("[MOCK VLM - TEST ONLY]") else f"[MOCK VLM - TEST ONLY] {raw_desc}"
        return VLMAnalysisResult(
            description=desc,
            objects=tuple(objs),
            provider=self.provider_name,
            model_name=self.model_name,
            source_type=self.source_type,
            is_mock=True,
            raw_response=desc,
        )


def create_vlm_analyzer(
    provider: str = DEFAULT_VLM_PROVIDER,
    model: Optional[str] = None,
    base_url: str = OLLAMA_BASE_URL,
) -> BaseVLMAnalyzer:
    """Create a VLM analyzer instance by provider name."""
    prov = (provider or DEFAULT_VLM_PROVIDER).strip().lower()
    if prov == "ollama":
        return OllamaVLMAnalyzer(model_name=model or DEFAULT_VLM_MODEL, base_url=base_url)
    if prov == "mock":
        return MockVLMAnalyzer()
    raise ValueError(f"Unsupported VLM provider '{provider}'. Supported providers: ollama, mock")
