"""The host vision route (M2 P4/P5): ``vision_analyze`` through ``ctx.dispatch_tool``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Mapping

from canon.llm import parse_json_object


class VisionError(RuntimeError):
    pass


def _extract_multimodal_image_url(payload: Mapping[str, Any]) -> str | None:
    """Return the first embedded image_url from a Hermes native-vision tool envelope."""
    content = payload.get("content")
    if not isinstance(content, list):
        return None
    for part in content:
        if not isinstance(part, Mapping) or part.get("type") != "image_url":
            continue
        image_url = part.get("image_url")
        url = image_url.get("url") if isinstance(image_url, Mapping) else image_url
        if isinstance(url, str) and url.strip():
            return url.strip()
    return None


def _parse_vision_json(text: str) -> tuple[dict[str, Any] | None, str]:
    """Extract a JSON object from vision model text; return (obj, diagnostic)."""
    start = text.find("{")
    if start < 0:
        return None, text
    try:
        return parse_json_object(text[start:]), ""
    except Exception as exc:  # noqa: BLE001
        return None, f"{text[:200]} ({exc})"


def _ask_multimodal_llm(llm: Any, image_url: str, question: str, strict: str) -> dict[str, Any]:
    """Evaluate a native-vision image payload through the host PluginLlm structured path."""
    complete_structured = getattr(llm, "complete_structured", None)
    if not callable(complete_structured):
        raise VisionError(
            "vision_analyze returned native multimodal payload but host llm.complete_structured is unavailable"
        )
    last_text = ""
    for attempt in range(2):
        prompt = question if attempt == 0 else question + strict
        try:
            result = complete_structured(
                instructions=prompt,
                input=[{"type": "image", "url": image_url}],
                json_mode=True,
                purpose="agent-reel-vision",
            )
        except Exception as exc:  # noqa: BLE001
            raise VisionError(f"host vision llm raised {type(exc).__name__}: {exc}") from exc
        parsed = getattr(result, "parsed", None)
        if isinstance(parsed, dict):
            return parsed
        obj, diag = _parse_vision_json(str(getattr(result, "text", "") or ""))
        if obj is not None:
            return obj
        last_text = diag
    raise VisionError(f"vision answer has no JSON: {last_text[:200]}")


def host_vision(dispatch: Callable[..., str], *, llm: Any = None) -> Callable[[Path, str], dict[str, Any]]:
    """A vision asker that survives native-vision envelopes and prose answers.

    The host model sometimes replies with a description instead of the JSON object it was
    asked for, which failed the whole panel check (and therefore the render) on 26/10/26.
    One retry with an explicit "JSON only" instruction recovers it; a second prose answer
    still raises, so a genuine failure is never hidden. When the host ``vision_analyze``
    tool uses its native-vision fast path (returning ``{"_multimodal": True, ...}``), we
    hand the attached image payload directly to ``llm.complete_structured``.
    """

    strict = "\n\nAnswer with one JSON object only. No prose, no markdown, no code fences."

    def ask(image: Path, question: str) -> dict[str, Any]:
        last_text = ""
        for attempt in range(2):
            prompt = question if attempt == 0 else question + strict
            try:
                raw = dispatch("vision_analyze", {"image_url": str(Path(image)), "question": prompt})
            except Exception as exc:  # noqa: BLE001
                raise VisionError(f"vision_analyze raised {type(exc).__name__}: {exc}") from exc
            try:
                payload = json.loads(raw) if isinstance(raw, str) else raw
            except json.JSONDecodeError as exc:
                raise VisionError(f"vision_analyze returned non-JSON: {str(raw)[:200]}") from exc
            if isinstance(payload, dict) and payload.get("_multimodal") is True:
                image_url = _extract_multimodal_image_url(payload)
                if not image_url:
                    raise VisionError(f"vision_analyze multimodal payload missing image_url: {str(payload)[:300]}")
                return _ask_multimodal_llm(llm, image_url, question, strict)
            if not isinstance(payload, dict) or not payload.get("success"):
                raise VisionError(f"vision_analyze failed: {str(payload)[:300]}")
            obj, diag = _parse_vision_json(str(payload.get("analysis") or ""))
            if obj is not None:
                return obj
            last_text = diag
        raise VisionError(f"vision answer has no JSON: {last_text[:200]}")

    return ask
