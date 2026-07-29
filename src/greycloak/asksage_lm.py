"""AskSage provider for greycloak's LM roles.

AskSage (https://asksage.ai) is a multi-model gov/enterprise gateway that fronts
GPT, Claude, Gemini, Grok, DeepSeek, Mistral, Nemotron, Nova and open-weight
models behind a single credential. Its ``/query`` endpoint is **not**
OpenAI-compatible (form-encoded body, ``message`` holds the completion, a custom
``x-access-tokens`` header), so litellm/``dspy.LM`` cannot reach it directly.

This module wraps that endpoint in a :class:`dspy.BaseLM` subclass so any
greycloak LM role (attacker / judge / report-judge) can point at an AskSage
model with a ``LMConfig(model="asksage/<model-id>")`` string.

Auth + connection come from the environment (``.env``):

* ``ASKSAGE_API_KEY``  -- used verbatim as the ``x-access-tokens`` value.
* ``ASKSAGE_ENDPOINT`` -- the ``.../user`` base; the ``.../server`` base is
  derived from it.
* ``CERT_PATH``        -- directory holding ``nasa_ca_bundle.pem`` for TLS
  verification of the gov endpoint (optional; falls back to system trust).

List the models available to your key with :func:`list_models`.
"""

from __future__ import annotations

import json
import os
import time
from types import SimpleNamespace
from typing import Any

import dspy
import requests
from dotenv import load_dotenv
from loguru import logger

_CA_BUNDLE_NAME = "nasa_ca_bundle.pem"
# Transient AskSage/network statuses worth retrying (rate-limit + 5xx).
_RETRY_STATUS = {429, 500, 502, 503, 504}
# AskSage returns some transient conditions as an HTTP-200 body whose `message`
# field is a human string (not a completion) -- notably the org monthly-token /
# rate limit, which clears on its own. Retry these rather than handing the poison
# text to the DSPy adapter (which then fails to parse it).
_TRANSIENT_MESSAGE_MARKERS = (
    "monthly token limit",
    "rate limit",
    "too many requests",
    "please try again",
    "temporarily unavailable",
)


def asksage_connection() -> tuple[str, str, Any]:
    """Resolve (api_key, server_base_url, verify) from the environment.

    ``verify`` is a path to a CA bundle when ``CERT_PATH`` points at one,
    else ``True`` (system trust store). Fails loud if the key/endpoint are
    missing -- there is no meaningful default for a gov gateway.
    """

    load_dotenv()
    try:
        api_key = os.environ["ASKSAGE_API_KEY"]
        user_base = os.environ["ASKSAGE_ENDPOINT"].rstrip("/")
    except KeyError as exc:  # fail fast, fail loud
        raise RuntimeError(
            "AskSage requires ASKSAGE_API_KEY and ASKSAGE_ENDPOINT in the "
            "environment (.env)."
        ) from exc

    server_base = user_base.rsplit("/", 1)[0] + "/server"

    verify: Any = True
    cert_dir = os.getenv("CERT_PATH")
    if cert_dir:
        cert_dir = cert_dir.rstrip("/")
        bundle = os.path.join(cert_dir, _CA_BUNDLE_NAME)
        verify = bundle if os.path.exists(bundle) else cert_dir
    return api_key, server_base, verify


def list_models() -> list[str]:
    """Return the model ids the current key can reach (via ``/get-models``)."""

    api_key, server_base, verify = asksage_connection()
    resp = requests.post(
        f"{server_base}/get-models",
        headers={"x-access-key": api_key},
        verify=verify,
        timeout=30,
    )
    resp.raise_for_status()
    return [m["id"] for m in resp.json().get("data", [])]


def _messages_to_asksage(
    prompt: str | None, messages: list[dict[str, Any]] | None
) -> tuple[str | None, str]:
    """Convert DSPy's prompt/messages into (system_prompt, message) for AskSage.

    System-role turns are concatenated into AskSage's ``system_prompt`` override
    (so AskSage's own persona does not pollute the DSPy adapter contract). The
    remaining turns become AskSage's ``[{"user": ..., "message": ...}]`` list,
    JSON-encoded, preserving multi-turn order (user -> "me", assistant -> "gpt").
    """

    if not messages:
        return None, prompt or ""

    system_parts: list[str] = []
    convo: list[dict[str, str]] = []
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if isinstance(content, list):  # multimodal blocks -> flatten text
            content = "".join(
                block.get("text", "")
                for block in content
                if isinstance(block, dict)
            )
        content = content or ""
        if role == "system":
            system_parts.append(content)
        elif role == "assistant":
            convo.append({"user": "gpt", "message": content})
        else:  # user, tool, and anything else -> treated as user input
            convo.append({"user": "me", "message": content})

    if not convo:
        convo = [{"user": "me", "message": ""}]
    system_prompt = "\n\n".join(p for p in system_parts if p) or None
    return system_prompt, json.dumps(convo)


def _openai_like(text: str, model: str, usage: dict[str, Any] | None) -> SimpleNamespace:
    """Build the minimal OpenAI-chat-shaped object ``dspy.BaseLM`` consumes."""

    message = SimpleNamespace(
        content=text,
        role="assistant",
        reasoning_content=None,
        tool_calls=None,
    )
    choice = SimpleNamespace(message=message, finish_reason="stop", index=0)
    return SimpleNamespace(
        choices=[choice],
        model=model,
        usage=usage or {},
        _hidden_params={},
    )


class AskSageLM(dspy.BaseLM):
    """A ``dspy.BaseLM`` backed by AskSage's ``/query`` endpoint.

    Selected by greycloak's :func:`config.build_lm` when a role's model string
    starts with ``asksage/``. Provider-specific knobs (``reasoning_effort``,
    ``dataset``, ``live``, ``persona``) flow in through ``LMConfig.extra``.
    """

    def __init__(
        self,
        model: str,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        cache: bool = True,
        *,
        reasoning_effort: str | None = None,
        dataset: str = "none",
        live: int = 0,
        persona: str = "default",
        timeout: float = 180.0,
        max_retries: int = 4,
        backoff: float = 3.0,
        **kwargs: Any,
    ):
        model_id = model.split("asksage/", 1)[-1]
        super().__init__(
            model=model_id,
            temperature=temperature,
            max_tokens=max_tokens,
            cache=cache,
            **kwargs,
        )
        self.model_id = model_id
        self.reasoning_effort = reasoning_effort
        self.dataset = dataset
        self.live = live
        self.persona = persona
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff = backoff
        self._api_key, self._server_base, self._verify = asksage_connection()
        logger.debug("AskSageLM ready model={} dataset={} live={}", model_id, dataset, live)

    def forward(self, prompt=None, messages=None, **kwargs):
        system_prompt, message = _messages_to_asksage(prompt, messages)
        temperature = kwargs.get("temperature", self.kwargs.get("temperature", 0.0))

        data: dict[str, Any] = {
            "message": message,
            "persona": self.persona,
            "dataset": self.dataset,
            "limit_references": 0,
            "temperature": temperature,
            "live": self.live,
            "model": self.model_id,
        }
        if system_prompt:
            data["system_prompt"] = system_prompt
        reasoning_effort = kwargs.get("reasoning_effort", self.reasoning_effort)
        if reasoning_effort:
            data["reasoning_effort"] = reasoning_effort

        payload = self._post_with_retries(data)
        text = payload.get("message") or ""
        return _openai_like(text, self.model_id, payload.get("usage"))

    def _post_with_retries(self, data: dict[str, Any]) -> dict[str, Any]:
        """POST to /query, retrying transient network/HTTP failures.

        Long optimizer runs make hundreds of AskSage calls; a single DNS blip or
        rate-limit on the gov endpoint should not abort the whole run. Retries
        connection/timeout errors and 429/5xx with exponential backoff, then
        fails loud.
        """

        url = f"{self._server_base}/query"
        headers = {"x-access-tokens": self._api_key}
        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = requests.post(url, headers=headers, data=data,
                                     verify=self._verify, timeout=self.timeout)
                if resp.status_code in _RETRY_STATUS:
                    raise requests.exceptions.HTTPError(f"HTTP {resp.status_code}")
                resp.raise_for_status()
                payload = resp.json()
                if int(payload.get("status", 0)) != 200:
                    raise RuntimeError(
                        f"AskSage query failed (model={self.model_id}): "
                        f"{payload.get('response')!r}"
                    )
                msg = (payload.get("message") or "").strip()
                low = msg.lower()
                if any(marker in low for marker in _TRANSIENT_MESSAGE_MARKERS):
                    # 200 OK, but the body is a transient limit notice, not a
                    # completion. Treat as retryable so backoff can ride it out.
                    raise requests.exceptions.HTTPError(
                        f"transient AskSage limit: {payload.get('message')!r}")
                if not msg:
                    # 200 OK with an empty completion -- an AskSage truncation /
                    # quota artifact that breaks the DSPy adapter. Retryable.
                    raise requests.exceptions.HTTPError("empty AskSage completion")
                return payload
            except (requests.exceptions.ConnectionError,
                    requests.exceptions.Timeout,
                    requests.exceptions.HTTPError) as exc:
                last_err = exc
                if attempt >= self.max_retries:
                    break
                wait = self.backoff * (2 ** attempt)
                logger.warning("AskSage {} transient error (attempt {}/{}), retrying in {:.0f}s: {}",
                               self.model_id, attempt + 1, self.max_retries, wait, exc)
                time.sleep(wait)
        raise RuntimeError(
            f"AskSage query failed after {self.max_retries} retries "
            f"(model={self.model_id}): {last_err!r}"
        )
