"""The host vision route: a prose answer must not fail the whole panel check."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from adapters.hermes.vision import VisionError, host_vision


def _reply(analysis: str) -> str:
    return json.dumps({"success": True, "analysis": analysis})


def test_a_prose_first_answer_is_retried_and_recovers(tmp_path):
    calls: list[str] = []
    answers = iter([
        _reply("The image depicts two characters in a futuristic setting."),
        _reply('{"on_model": {"Sahil": true}, "extra_people": 0, "text_in_image": false}'),
    ])

    def dispatch(_tool, payload):
        calls.append(payload["question"])
        return next(answers)

    ask = host_vision(dispatch)
    out = ask(tmp_path / "panel.jpg", "Check this panel.")
    assert out["extra_people"] == 0
    assert len(calls) == 2
    assert "JSON object only" in calls[1]  # the retry is explicit, not a silent loop


def test_two_prose_answers_still_fail_loudly(tmp_path):
    def dispatch(_tool, _payload):
        return _reply("Still just describing the picture.")

    ask = host_vision(dispatch)
    with pytest.raises(VisionError, match="no JSON"):
        ask(tmp_path / "panel.jpg", "Check this panel.")


def test_a_missing_json_object_never_becomes_a_silent_pass(tmp_path):
    def dispatch(_tool, _payload):
        raise RuntimeError("vision tool is down")

    ask = host_vision(dispatch)
    with pytest.raises(VisionError, match="vision_analyze raised"):
        ask(tmp_path / "panel.jpg", "Check this panel.")


def test_a_json_answer_on_the_first_ask_costs_only_one_call(tmp_path):
    calls: list[int] = []

    def dispatch(_tool, _payload):
        calls.append(1)
        return _reply('{"on_model": {}, "extra_people": 0, "text_in_image": false}')

    host_vision(dispatch)(Path("/tmp/x.jpg"), "q")
    assert len(calls) == 1


def _multimodal_envelope(url: str = "data:image/jpeg;base64,abc123") -> str:
    return json.dumps({
        "_multimodal": True,
        "content": [
            {"type": "text", "text": "Image loaded into your context."},
            {"type": "image_url", "image_url": {"url": url}},
        ],
    })


def test_multimodal_envelope_routes_through_host_structured_llm(tmp_path):
    dispatch_calls: list[str] = []
    llm_calls: list[dict] = []

    def dispatch(_tool, payload):
        dispatch_calls.append(payload["image_url"])
        return _multimodal_envelope("data:image/png;base64,xyz")

    def complete_structured(**kwargs):
        llm_calls.append(kwargs)
        return SimpleNamespace(
            parsed={"on_model": {"Maren": True}, "extra_people": 0, "text_in_image": False},
            text="",
        )

    ask = host_vision(dispatch, llm=SimpleNamespace(complete_structured=complete_structured))
    out = ask(tmp_path / "panel.jpg", "Check this panel.")
    assert out == {"on_model": {"Maren": True}, "extra_people": 0, "text_in_image": False}
    assert len(dispatch_calls) == 1
    assert len(llm_calls) == 1
    assert llm_calls[0]["input"] == [{"type": "image", "url": "data:image/png;base64,xyz"}]
    assert llm_calls[0]["json_mode"] is True
    assert llm_calls[0]["purpose"] == "agent-reel-vision"


def test_multimodal_prose_first_reply_retries_llm_only(tmp_path):
    dispatch_calls: list[str] = []
    llm_calls: list[str] = []
    replies = iter([
        SimpleNamespace(parsed=None, text="Looks good overall."),
        SimpleNamespace(parsed=None, text='{"on_model": {}, "extra_people": 0, "text_in_image": false}'),
    ])

    def dispatch(_tool, payload):
        dispatch_calls.append(payload["image_url"])
        return _multimodal_envelope()

    def complete_structured(**kwargs):
        llm_calls.append(kwargs["instructions"])
        return next(replies)

    ask = host_vision(dispatch, llm=SimpleNamespace(complete_structured=complete_structured))
    out = ask(tmp_path / "panel.jpg", "Check this panel.")
    assert out["extra_people"] == 0
    assert len(dispatch_calls) == 1
    assert len(llm_calls) == 2
    assert "JSON object only" in llm_calls[1]


def test_multimodal_envelope_requires_structured_llm_and_image_url(tmp_path):
    def dispatch(_tool, _payload):
        return _multimodal_envelope()

    ask_no_llm = host_vision(dispatch, llm=None)
    with pytest.raises(VisionError, match="complete_structured is unavailable"):
        ask_no_llm(tmp_path / "panel.jpg", "Check.")

    def dispatch_empty(_tool, _payload):
        return json.dumps({"_multimodal": True, "content": [{"type": "text", "text": "missing image"}]})

    ask_missing_img = host_vision(dispatch_empty, llm=SimpleNamespace(complete_structured=lambda **kw: None))
    with pytest.raises(VisionError, match="missing image_url"):
        ask_missing_img(tmp_path / "panel.jpg", "Check.")
