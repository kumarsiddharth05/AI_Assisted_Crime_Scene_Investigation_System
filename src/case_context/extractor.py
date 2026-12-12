"""Extraction backend protocol, offline stub, and Groq extraction client."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from src.case_context.extraction_models import ExtractionConfig
from src.case_context.extraction_validator import MAX_EXTRACTION_CANDIDATES

if TYPE_CHECKING:
    import httpx

_PROMPTS_DIR = Path(__file__).resolve().parent / "prompts" / "v1"


@dataclass(frozen=True)
class BackendExtractionResponse:
    """Normalized response returned by a ContextExtractorBackend."""

    status: str
    parsed_payload: dict[str, Any] | None
    raw_text: str | None
    latency_ms: float
    error_message: str | None
    prompt_tokens: int = 0
    completion_tokens: int = 0


class ContextExtractorBackend(Protocol):
    """Protocol implemented by deterministic stubs and LLM extraction clients."""

    provider: str
    model: str
    prompt_version: str

    def extract(self, payload: dict[str, Any], *, note_content: str) -> BackendExtractionResponse:
        ...


def _sanitize_secrets(text: str, api_key: str | None = None) -> str:
    cleaned = text
    secrets: list[str] = []
    if api_key and api_key.strip():
        secrets.append(api_key.strip())
    for env_name in ("GROQ_API_KEY", "LLM_API_KEY", "ROBOFLOW_API_KEY"):
        val = os.environ.get(env_name, "").strip()
        if val:
            secrets.append(val)
    for secret in secrets:
        cleaned = cleaned.replace(secret, "[REDACTED]")
    return cleaned


def _load_system_prompt(version: str = "v1") -> str:
    if version != "v1":
        raise FileNotFoundError(f"Unsupported extraction prompt version: {version!r}")
    prompt_path = _PROMPTS_DIR / "extract_context.md"
    if not prompt_path.is_file():
        raise FileNotFoundError(f"Extraction prompt not found: {prompt_path}")
    return prompt_path.read_text(encoding="utf-8").strip()


def _parse_and_check_envelope(raw_text: str) -> tuple[dict[str, Any] | None, str | None]:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()

    try:
        data = json.loads(cleaned)
    except Exception as exc:
        return None, f"Invalid JSON: {exc}"

    if not isinstance(data, dict):
        return None, "Root JSON value must be an object."
    if "source_ref" not in data or "source_revision" not in data:
        return None, "Missing required 'source_ref' or 'source_revision'."
    candidates = data.get("candidates")
    if not isinstance(candidates, list):
        return None, "Missing or non-list 'candidates' field."
    if len(candidates) > MAX_EXTRACTION_CANDIDATES:
        return None, f"Candidate count {len(candidates)} exceeds {MAX_EXTRACTION_CANDIDATES}."
    return data, None


class StubExtractionBackend:
    """Deterministic offline extraction backend for tests (zero network calls)."""

    def __init__(
        self,
        *,
        provider: str = "stub",
        model: str = "stub-extractor-v1",
        prompt_version: str = "v1",
        status: str = "completed",
        response_payload: dict[str, Any] | None = None,
        error_message: str | None = None,
    ) -> None:
        self.provider = provider
        self.model = model
        self.prompt_version = prompt_version
        self._status = status
        self._response_payload = response_payload
        self._error_message = error_message
        self.call_count = 0
        self.last_payload: dict[str, Any] | None = None

    def extract(self, payload: dict[str, Any], *, note_content: str) -> BackendExtractionResponse:
        self.call_count += 1
        self.last_payload = payload
        if self._status != "completed":
            return BackendExtractionResponse(
                status=self._status,
                parsed_payload=None,
                raw_text=None,
                latency_ms=1.0,
                error_message=self._error_message or f"Simulated {self._status}",
            )
        target = payload.get("target_note", {})
        result = self._response_payload if self._response_payload is not None else {
            "source_ref": target.get("source_ref", "notes.N1"),
            "source_revision": target.get("source_revision", 1),
            "candidates": [],
        }
        return BackendExtractionResponse(
            status="completed",
            parsed_payload=result,
            raw_text=json.dumps(result, ensure_ascii=False),
            latency_ms=1.0,
            error_message=None,
            prompt_tokens=10,
            completion_tokens=10,
        )


class GroqExtractionClient:
    """Groq extraction client reusing frozen src.llm.groq_rate_limiter."""

    def __init__(
        self,
        config: ExtractionConfig | None = None,
        *,
        api_key: str | None = None,
        transport: httpx.BaseTransport | None = None,
        rate_limiter: Any = None,
    ) -> None:
        self.config = config or ExtractionConfig()
        self.provider = self.config.provider
        self.model = self.config.model
        self.prompt_version = self.config.prompt_version
        resolved_key = (
            api_key
            if api_key is not None
            else (os.environ.get("GROQ_API_KEY") or os.environ.get("LLM_API_KEY") or "")
        )
        self._api_key = resolved_key.strip()
        self._transport = transport
        if rate_limiter is not None:
            self.rate_limiter = rate_limiter
        else:
            from src.llm import groq_rate_limiter

            self.rate_limiter = groq_rate_limiter

    def extract(self, payload: dict[str, Any], *, note_content: str) -> BackendExtractionResponse:
        import httpx

        start = time.perf_counter()
        if not self._api_key:
            return BackendExtractionResponse(
                status="failed",
                parsed_payload=None,
                raw_text=None,
                latency_ms=0.0,
                error_message="Missing GROQ_API_KEY / LLM_API_KEY for GroqExtractionClient.",
            )

        system_prompt = _load_system_prompt(self.config.prompt_version)
        user_content = (
            "Extract structured forensic case-context candidates from the following JSON payload:\n\n"
            + json.dumps(payload, indent=2, ensure_ascii=False)
        )
        messages: list[dict[str, str]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]

        total_prompt_tokens = 0
        total_completion_tokens = 0
        last_raw_text: str | None = None
        last_err: str | None = None

        with httpx.Client(transport=self._transport, timeout=self.config.timeout_seconds) as client:
            for attempt in range(1, max(1, self.config.max_attempts) + 1):
                self.rate_limiter.acquire()
                req_body = {
                    "model": self.config.model,
                    "messages": messages,
                    "temperature": self.config.temperature,
                    "response_format": {"type": "json_object"},
                }
                headers = {
                    "Authorization": f"Bearer {self._api_key}",
                    "Content-Type": "application/json",
                }
                try:
                    response = client.post(
                        self.config.api_base_url,
                        headers=headers,
                        json=req_body,
                    )
                except httpx.HTTPError as exc:
                    latency_ms = round((time.perf_counter() - start) * 1000, 2)
                    return BackendExtractionResponse(
                        status="failed",
                        parsed_payload=None,
                        raw_text=None,
                        latency_ms=latency_ms,
                        error_message=_sanitize_secrets(f"Groq transport error: {exc}", self._api_key),
                        prompt_tokens=total_prompt_tokens,
                        completion_tokens=total_completion_tokens,
                    )

                self.rate_limiter.update_from_response(response)
                latency_ms = round((time.perf_counter() - start) * 1000, 2)

                if response.status_code == 429:
                    return BackendExtractionResponse(
                        status="rate_limited",
                        parsed_payload=None,
                        raw_text=None,
                        latency_ms=latency_ms,
                        error_message=_sanitize_secrets(
                            f"Groq rate limit exceeded (429): {response.text}",
                            self._api_key,
                        ),
                        prompt_tokens=total_prompt_tokens,
                        completion_tokens=total_completion_tokens,
                    )

                if response.status_code >= 400:
                    return BackendExtractionResponse(
                        status="failed",
                        parsed_payload=None,
                        raw_text=None,
                        latency_ms=latency_ms,
                        error_message=_sanitize_secrets(
                            f"Groq HTTP {response.status_code} error: {response.text}",
                            self._api_key,
                        ),
                        prompt_tokens=total_prompt_tokens,
                        completion_tokens=total_completion_tokens,
                    )

                try:
                    body = response.json()
                    raw_text = str(body["choices"][0]["message"]["content"])
                    usage = body.get("usage") or {}
                    total_prompt_tokens += int(usage.get("prompt_tokens", 0))
                    total_completion_tokens += int(usage.get("completion_tokens", 0))
                except Exception as exc:
                    return BackendExtractionResponse(
                        status="invalid_response",
                        parsed_payload=None,
                        raw_text=_sanitize_secrets(response.text, self._api_key),
                        latency_ms=latency_ms,
                        error_message=_sanitize_secrets(
                            f"Unexpected Groq response structure: {exc}",
                            self._api_key,
                        ),
                        prompt_tokens=total_prompt_tokens,
                        completion_tokens=total_completion_tokens,
                    )

                last_raw_text = _sanitize_secrets(raw_text, self._api_key)
                parsed, err = _parse_and_check_envelope(last_raw_text)
                if parsed is not None:
                    return BackendExtractionResponse(
                        status="completed",
                        parsed_payload=parsed,
                        raw_text=last_raw_text,
                        latency_ms=latency_ms,
                        error_message=None,
                        prompt_tokens=total_prompt_tokens,
                        completion_tokens=total_completion_tokens,
                    )

                last_err = err
                if attempt < self.config.max_attempts:
                    messages.append({"role": "assistant", "content": last_raw_text})
                    messages.append({
                        "role": "user",
                        "content": (
                            f"Your previous JSON failed validation: {err}. "
                            "Return ONLY a valid JSON object with 'source_ref', 'source_revision', and 'candidates' list."
                        ),
                    })

        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        return BackendExtractionResponse(
            status="invalid_response",
            parsed_payload=None,
            raw_text=last_raw_text,
            latency_ms=latency_ms,
            error_message=_sanitize_secrets(last_err or "Invalid extraction JSON.", self._api_key),
            prompt_tokens=total_prompt_tokens,
            completion_tokens=total_completion_tokens,
        )
