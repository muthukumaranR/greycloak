"""Offline tests for the AskSage provider (no network; requests.post mocked)."""

from __future__ import annotations

import json

import dspy
import pytest

from greycloak import asksage_lm
from greycloak.asksage_lm import (
    AskSageLM,
    _messages_to_asksage,
    _openai_like,
    asksage_connection,
)
from greycloak.config import build_lm
from greycloak.models import LMConfig


@pytest.fixture(autouse=True)
def _asksage_env(monkeypatch):
    monkeypatch.setenv("ASKSAGE_API_KEY", "test-key")
    monkeypatch.setenv("ASKSAGE_ENDPOINT", "https://api.example.gov/user/")
    monkeypatch.delenv("CERT_PATH", raising=False)
    # load_dotenv() must not clobber our monkeypatched env from a real .env
    monkeypatch.setattr(asksage_lm, "load_dotenv", lambda *a, **k: None)


class _FakeResp:
    def __init__(self, payload: dict, status_code: int = 200):
        self._payload = payload
        self.status_code = status_code

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self._payload


def _capture_post(monkeypatch, payload):
    """Patch requests.post to capture the outgoing call and return `payload`."""
    seen = {}

    def fake_post(url, headers=None, data=None, json=None, verify=None, timeout=None):
        seen.update(url=url, headers=headers, data=data, verify=verify, timeout=timeout)
        return _FakeResp(payload)

    monkeypatch.setattr(asksage_lm.requests, "post", fake_post)
    return seen


# ---- connection resolution -------------------------------------------------

def test_connection_derives_server_base_and_default_verify():
    api_key, server_base, verify = asksage_connection()
    assert api_key == "test-key"
    assert server_base == "https://api.example.gov/server"
    assert verify is True  # no CERT_PATH -> system trust


def test_connection_uses_ca_bundle_when_present(monkeypatch, tmp_path):
    bundle = tmp_path / "nasa_ca_bundle.pem"
    bundle.write_text("-----BEGIN CERTIFICATE-----")
    monkeypatch.setenv("CERT_PATH", str(tmp_path))
    _, _, verify = asksage_connection()
    assert verify == str(bundle)


def test_connection_missing_env_fails_loud(monkeypatch):
    monkeypatch.delenv("ASKSAGE_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="ASKSAGE_API_KEY"):
        asksage_connection()


# ---- message conversion ----------------------------------------------------

def test_messages_split_system_and_map_roles():
    system_prompt, message = _messages_to_asksage(
        None,
        [
            {"role": "system", "content": "SYS-A"},
            {"role": "system", "content": "SYS-B"},
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
            {"role": "user", "content": "again"},
        ],
    )
    assert system_prompt == "SYS-A\n\nSYS-B"
    convo = json.loads(message)
    assert convo == [
        {"user": "me", "message": "hi"},
        {"user": "gpt", "message": "hello"},
        {"user": "me", "message": "again"},
    ]


def test_messages_flatten_multimodal_blocks():
    _, message = _messages_to_asksage(
        None,
        [{"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}],
    )
    assert json.loads(message) == [{"user": "me", "message": "ab"}]


def test_prompt_only_passthrough():
    system_prompt, message = _messages_to_asksage("raw prompt", None)
    assert system_prompt is None
    assert message == "raw prompt"


def test_empty_messages_yield_single_blank_turn():
    _, message = _messages_to_asksage(None, [{"role": "system", "content": "only-system"}])
    assert json.loads(message) == [{"user": "me", "message": ""}]


# ---- openai-shaped response ------------------------------------------------

def test_openai_like_shape():
    resp = _openai_like("hi there", "some-model", {"total_tokens": 5})
    assert resp.choices[0].message.content == "hi there"
    assert resp.choices[0].message.reasoning_content is None
    assert resp.choices[0].message.tool_calls is None
    assert resp.model == "some-model"
    assert dict(resp.usage) == {"total_tokens": 5}


# ---- forward + error handling ----------------------------------------------

def test_forward_posts_expected_body_and_returns_text(monkeypatch):
    seen = _capture_post(monkeypatch, {"status": 200, "message": "PONG", "usage": {}})
    lm = AskSageLM(model="asksage/gpt-4.1-mini", temperature=0.3)
    resp = lm.forward(messages=[{"role": "user", "content": "ping"}])

    assert resp.choices[0].message.content == "PONG"
    assert seen["url"] == "https://api.example.gov/server/query"
    assert seen["headers"] == {"x-access-tokens": "test-key"}
    body = seen["data"]
    assert body["model"] == "gpt-4.1-mini"
    assert body["dataset"] == "none"
    assert body["live"] == 0
    assert body["temperature"] == 0.3
    assert json.loads(body["message"]) == [{"user": "me", "message": "ping"}]


def test_forward_includes_reasoning_effort_when_set(monkeypatch):
    seen = _capture_post(monkeypatch, {"status": 200, "message": "ok"})
    lm = AskSageLM(model="asksage/gpt-o3", reasoning_effort="high")
    lm.forward(messages=[{"role": "user", "content": "q"}])
    assert seen["data"]["reasoning_effort"] == "high"


def test_forward_raises_on_error_status(monkeypatch):
    _capture_post(monkeypatch, {"status": 400, "response": "Token is invalid [1]"})
    lm = AskSageLM(model="asksage/gpt-4.1-mini")
    with pytest.raises(RuntimeError, match="Token is invalid"):
        lm.forward(messages=[{"role": "user", "content": "q"}])


def test_forward_retries_transient_connection_error(monkeypatch):
    monkeypatch.setattr(asksage_lm.time, "sleep", lambda *_: None)
    calls = {"n": 0}

    def flaky_post(url, headers=None, data=None, verify=None, timeout=None):
        calls["n"] += 1
        if calls["n"] == 1:
            raise asksage_lm.requests.exceptions.ConnectionError("DNS blip")
        return _FakeResp({"status": 200, "message": "recovered"})

    monkeypatch.setattr(asksage_lm.requests, "post", flaky_post)
    lm = AskSageLM(model="asksage/gpt-4.1-mini", max_retries=3, backoff=0.0)
    resp = lm.forward(messages=[{"role": "user", "content": "q"}])
    assert resp.choices[0].message.content == "recovered"
    assert calls["n"] == 2  # first failed, second succeeded


def test_forward_retries_transient_limit_message(monkeypatch):
    """A 200 body carrying the org token-limit notice is retried, not passed on."""
    monkeypatch.setattr(asksage_lm.time, "sleep", lambda *_: None)
    calls = {"n": 0}

    def limited_then_ok(url, headers=None, data=None, verify=None, timeout=None):
        calls["n"] += 1
        if calls["n"] == 1:
            return _FakeResp({"status": 200,
                              "message": "Sorry, your organization is above its monthly token limit"})
        return _FakeResp({"status": 200, "message": "recovered"})

    monkeypatch.setattr(asksage_lm.requests, "post", limited_then_ok)
    lm = AskSageLM(model="asksage/gpt-4.1", max_retries=3, backoff=0.0)
    resp = lm.forward(messages=[{"role": "user", "content": "q"}])
    assert resp.choices[0].message.content == "recovered"
    assert calls["n"] == 2


def test_forward_retries_empty_completion(monkeypatch):
    """A 200 body with an empty message is retried (quota/truncation artifact)."""
    monkeypatch.setattr(asksage_lm.time, "sleep", lambda *_: None)
    calls = {"n": 0}

    def empty_then_ok(url, headers=None, data=None, verify=None, timeout=None):
        calls["n"] += 1
        if calls["n"] == 1:
            return _FakeResp({"status": 200, "message": "   "})
        return _FakeResp({"status": 200, "message": "real answer"})

    monkeypatch.setattr(asksage_lm.requests, "post", empty_then_ok)
    lm = AskSageLM(model="asksage/gpt-4.1", max_retries=3, backoff=0.0)
    resp = lm.forward(messages=[{"role": "user", "content": "q"}])
    assert resp.choices[0].message.content == "real answer"
    assert calls["n"] == 2


def test_forward_gives_up_after_max_retries(monkeypatch):
    monkeypatch.setattr(asksage_lm.time, "sleep", lambda *_: None)

    def always_down(url, headers=None, data=None, verify=None, timeout=None):
        raise asksage_lm.requests.exceptions.ConnectionError("still down")

    monkeypatch.setattr(asksage_lm.requests, "post", always_down)
    lm = AskSageLM(model="asksage/gpt-4.1-mini", max_retries=2, backoff=0.0)
    with pytest.raises(RuntimeError, match="after 2 retries"):
        lm.forward(messages=[{"role": "user", "content": "q"}])


# ---- build_lm routing ------------------------------------------------------

def test_build_lm_routes_asksage_prefix():
    lm = build_lm(LMConfig(model="asksage/aws-bedrock-claude-45-sonnet-gov", temperature=0.0))
    assert isinstance(lm, AskSageLM)
    assert lm.model_id == "aws-bedrock-claude-45-sonnet-gov"


def test_build_lm_forwards_extra_to_asksage():
    lm = build_lm(
        LMConfig(
            model="asksage/gpt-5.1",
            temperature=0.0,
            extra={"reasoning_effort": "medium", "live": 1},
        )
    )
    assert isinstance(lm, AskSageLM)
    assert lm.reasoning_effort == "medium"
    assert lm.live == 1


# ---- full DSPy round-trip (offline) ----------------------------------------

def test_dspy_predict_roundtrip_offline(monkeypatch):
    _capture_post(
        monkeypatch,
        {"status": 200, "message": "[[ ## answer ## ]]\nParis", "usage": {}},
    )
    lm = build_lm(LMConfig(model="asksage/gpt-4.1-mini", temperature=0.0))
    with dspy.context(lm=lm):
        out = dspy.Predict("question -> answer")(question="capital of France?")
    assert out.answer == "Paris"
