"""Local-first FastAPI Reversible Privacy Proxy and OpenAI-compatible gateway."""

from __future__ import annotations

import argparse
import os
import re
import threading
import time
from collections import deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

import httpx
import psutil
import uvicorn
from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from edge_pii_shield.pipeline import DEFAULT_BUNDLE_DIR, PrivacyFirewall
from edge_pii_shield.schemas import (
    AuditEvent,
    EntitySpan,
    RedactionResult,
    RehydrationResult,
)
from edge_pii_shield.taxonomy import get_default_taxonomy

_UI_PATH = Path(__file__).resolve().parent.parent / "ui" / "index.html"
_PLACEHOLDER_RE = re.compile(
    r"\[(?:"
    + "|".join(re.escape(name) for name in get_default_taxonomy().entity_names)
    + r")_[1-9][0-9]*\]"
)
_PROCESS = psutil.Process(os.getpid())


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return int(raw.strip())


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return float(raw.strip())


def _get_process_rss_mb() -> float:
    return round(_PROCESS.memory_info().rss / (1024 * 1024), 2)


@dataclass(frozen=True)
class ProxySettings:
    """Runtime settings loaded from environment variables."""

    model_dir: Path
    enable_regex_guard: bool = True
    vault_ttl_seconds: float = 1800.0
    intra_op_num_threads: int = 0
    audit_max_events: int = 200
    upstream_base_url: str | None = None
    upstream_api_key: str | None = None
    upstream_model: str = "gpt-4o-mini"
    upstream_timeout_seconds: float = 30.0

    @property
    def upstream_configured(self) -> bool:
        return bool(self.upstream_base_url and self.upstream_api_key)

    @classmethod
    def from_env(cls) -> ProxySettings:
        raw_model_dir = os.getenv("EDGE_PII_MODEL_DIR", "").strip()
        model_dir = Path(raw_model_dir) if raw_model_dir else DEFAULT_BUNDLE_DIR
        base_url = os.getenv("UPSTREAM_BASE_URL", "").strip() or None
        api_key = os.getenv("UPSTREAM_API_KEY", "").strip() or None
        model = os.getenv("UPSTREAM_MODEL", "").strip() or "gpt-4o-mini"
        return cls(
            model_dir=model_dir,
            enable_regex_guard=_env_bool("EDGE_PII_ENABLE_REGEX_GUARD", True),
            vault_ttl_seconds=_env_float("EDGE_PII_VAULT_TTL_SECONDS", 1800.0),
            intra_op_num_threads=_env_int("EDGE_PII_INTRA_OP_THREADS", 0),
            audit_max_events=max(10, _env_int("EDGE_PII_AUDIT_MAX_EVENTS", 200)),
            upstream_base_url=base_url,
            upstream_api_key=api_key,
            upstream_model=model,
            upstream_timeout_seconds=_env_float("UPSTREAM_TIMEOUT_SECONDS", 30.0),
        )


class AuditRingBuffer:
    """Thread-safe bounded ring buffer storing strictly privacy-safe AuditEvent records."""

    def __init__(self, maxlen: int = 200) -> None:
        self._lock = threading.RLock()
        self._events: deque[AuditEvent] = deque(maxlen=max(1, maxlen))
        self.maxlen = max(1, maxlen)

    def append(self, event: AuditEvent) -> None:
        if not isinstance(event, AuditEvent):
            raise TypeError("AuditRingBuffer accepts only validated AuditEvent objects.")
        with self._lock:
            self._events.append(event)

    def recent(self, limit: int = 50) -> list[AuditEvent]:
        with self._lock:
            items = list(self._events)
        items.reverse()
        return items[:limit]

    def __len__(self) -> int:
        with self._lock:
            return len(self._events)


def _extract_placeholders(text: str) -> list[str]:
    seen: list[str] = []
    for match in _PLACEHOLDER_RE.finditer(text):
        tok = match.group(0)
        if tok not in seen:
            seen.append(tok)
    return seen


def generate_mock_llm_reply(sanitized_prompt: str) -> str:
    """Zero-cost local Mock Cloud LLM replying only with received placeholders."""
    tokens = _extract_placeholders(sanitized_prompt)
    if not tokens:
        return (
            "Mock Cloud LLM: Received a clean prompt with zero placeholder tokens. "
            "No personal or credential values crossed the network boundary. "
            "Status looks healthy — let me know if you want a deeper log analysis."
        )

    by_prefix: dict[str, list[str]] = {}
    for tok in tokens:
        prefix = tok[1:].rsplit("_", 1)[0]
        by_prefix.setdefault(prefix, []).append(tok)

    parts: list[str] = [
        f"Mock Cloud LLM: I received your sanitized request referencing {', '.join(tokens)} "
        "(no raw PII was transmitted)."
    ]

    if "SECRET_KEY" in by_prefix:
        keys = ", ".join(by_prefix["SECRET_KEY"])
        parts.append(
            f"Urgent security action: immediately revoke and rotate {keys}, "
            "then verify access logs for unauthorized usage."
        )
    if "FINANCIAL" in by_prefix or "GOV_ID" in by_prefix:
        fin_gov = by_prefix.get("FINANCIAL", []) + by_prefix.get("GOV_ID", [])
        parts.append(
            f"Billing/compliance note: I will open a restricted verification ticket for "
            f"{', '.join(fin_gov)} without storing raw account or tax identifiers."
        )
    if "PERSON" in by_prefix or "EMAIL" in by_prefix or "PHONE" in by_prefix:
        who = ", ".join(by_prefix.get("PERSON", ["the requester"]))
        channels = by_prefix.get("EMAIL", []) + by_prefix.get("PHONE", [])
        if channels:
            parts.append(f"Follow-up: I will notify {who} via {', '.join(channels)} once resolved.")
        else:
            parts.append(f"Follow-up: I have queued an update for {who}.")
    if "ADDRESS" in by_prefix:
        parts.append(f"Network/location reference noted: {', '.join(by_prefix['ADDRESS'])}.")
    if "MEDICAL" in by_prefix:
        parts.append(
            f"Health-context note: clinical triage guidance prepared for "
            f"{', '.join(by_prefix['MEDICAL'])}."
        )
    if "ORG" in by_prefix:
        parts.append(f"Account routing tag: {', '.join(by_prefix['ORG'])}.")

    return " ".join(parts)


async def _call_upstream_chat_completions(
    *,
    settings: ProxySettings,
    messages: list[dict[str, Any]],
    model: str,
    temperature: float | None = None,
    extra_payload: dict[str, Any] | None = None,
    http_client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    if not settings.upstream_configured:
        raise HTTPException(
            status_code=400,
            detail=(
                "Live upstream LLM is not configured. Set UPSTREAM_BASE_URL and "
                "UPSTREAM_API_KEY, or send use_mock_llm=true."
            ),
        )

    assert settings.upstream_base_url is not None
    assert settings.upstream_api_key is not None
    endpoint = f"{settings.upstream_base_url.rstrip('/')}/chat/completions"
    payload: dict[str, Any] = dict(extra_payload or {})
    payload["model"] = model
    payload["messages"] = messages
    if temperature is not None:
        payload["temperature"] = temperature

    headers = {
        "Authorization": f"Bearer {settings.upstream_api_key}",
        "Content-Type": "application/json",
    }

    try:
        if http_client is not None:
            resp = await http_client.post(endpoint, json=payload, headers=headers)
        else:
            async with httpx.AsyncClient(timeout=settings.upstream_timeout_seconds) as client:
                resp = await client.post(endpoint, json=payload, headers=headers)
        resp.raise_for_status()
        data = resp.json()
    except httpx.HTTPStatusError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Upstream LLM returned HTTP {exc.response.status_code}.",
        ) from exc
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Upstream LLM request failed: {exc.__class__.__name__}.",
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=502,
            detail="Upstream LLM returned invalid JSON.",
        ) from exc

    if not isinstance(data, dict):
        raise HTTPException(status_code=502, detail="Upstream LLM response must be a JSON object.")
    return data


def _extract_assistant_content(data: dict[str, Any]) -> str:
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise HTTPException(status_code=502, detail="Upstream LLM response contained no choices.")
    message = choices[0].get("message") if isinstance(choices[0], dict) else None
    if not isinstance(message, dict):
        raise HTTPException(status_code=502, detail="Upstream LLM choice missing message object.")
    content = message.get("content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        text_parts = [
            str(part.get("text", ""))
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        ]
        return "".join(text_parts)
    return str(content)


def _new_session_id() -> str:
    return f"sess-{uuid4().hex[:12]}"


def _normalize_session_id(raw: str | None) -> str:
    if raw is None:
        return _new_session_id()
    stripped = raw.strip()
    if not stripped:
        raise HTTPException(status_code=422, detail="session_id must be non-empty when provided.")
    return stripped


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    mode: str
    model_info: dict[str, Any] | None = None
    process_rss_mb: float
    active_sessions: int
    upstream_configured: bool


class RedactRequest(BaseModel):
    text: str
    session_id: str | None = None


class RehydrateRequest(BaseModel):
    text: str
    session_id: str

    @field_validator("session_id")
    @classmethod
    def _validate_session_id(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("session_id must be non-empty.")
        return stripped


class ProxyChatRequest(BaseModel):
    text: str
    session_id: str | None = None
    system_prompt: str | None = None
    use_mock_llm: bool = True
    model: str | None = None
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)


class ProxyChatResponse(BaseModel):
    session_id: str
    wire_request_text: str
    wire_response_text: str
    rehydrated_response_text: str
    spans: list[EntitySpan]
    redact_latency_ms: float
    rehydrate_latency_ms: float
    upstream_mode: Literal["mock_llm", "openai_compatible"]


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="allow")

    role: str
    content: str | list[dict[str, Any]] | None = None


class ChatCompletionsRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str | None = None
    messages: list[ChatMessage] = Field(min_length=1)
    session_id: str | None = None
    use_mock_llm: bool | None = None
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)


class AuditResponse(BaseModel):
    events: list[AuditEvent]
    count: int
    max_events: int
    mode: str


def _resolve_runtime(
    app: FastAPI,
) -> tuple[ProxySettings, PrivacyFirewall, AuditRingBuffer]:
    return app.state.settings, app.state.firewall, app.state.audit_buffer


def _approx_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, len(text.split()))


def create_app(
    *,
    settings: ProxySettings | None = None,
    firewall: PrivacyFirewall | None = None,
    http_client: httpx.AsyncClient | None = None,
) -> FastAPI:
    """Create and configure the FastAPI reversible privacy proxy application."""
    runtime_settings = settings if settings is not None else ProxySettings.from_env()
    audit_buffer = AuditRingBuffer(maxlen=runtime_settings.audit_max_events)

    def _build_firewall() -> PrivacyFirewall:
        if firewall is not None:
            if firewall.audit_sink is None:
                firewall.audit_sink = audit_buffer.append
            return firewall
        return PrivacyFirewall.from_bundle(
            bundle_dir=runtime_settings.model_dir,
            enable_regex_guard=runtime_settings.enable_regex_guard,
            vault_ttl_seconds=runtime_settings.vault_ttl_seconds,
            intra_op_num_threads=runtime_settings.intra_op_num_threads,
            audit_sink=audit_buffer.append,
        )

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        application.state.settings = runtime_settings
        application.state.audit_buffer = audit_buffer
        application.state.firewall = _build_firewall()
        application.state.http_client = http_client
        yield

    application = FastAPI(
        title="edge-pii-shield",
        description="Local-first Reversible Edge Privacy Firewall & LLM Proxy",
        version="0.1.0",
        lifespan=lifespan,
    )
    # Also attach initial state so direct construction before lifespan never crashes.
    application.state.settings = runtime_settings
    application.state.audit_buffer = audit_buffer
    application.state.firewall = (
        firewall if firewall is not None else PrivacyFirewall(audit_sink=audit_buffer.append)
    )
    application.state.http_client = http_client

    @application.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def index() -> HTMLResponse:
        if not _UI_PATH.is_file():
            raise HTTPException(status_code=404, detail="Demo UI file not found.")
        return HTMLResponse(_UI_PATH.read_text(encoding="utf-8"))

    @application.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        cfg, fw, _ = _resolve_runtime(application)
        return HealthResponse(
            status="ok",
            mode=fw.mode,
            model_info=fw.model_info,
            process_rss_mb=_get_process_rss_mb(),
            active_sessions=fw.active_session_count(),
            upstream_configured=cfg.upstream_configured,
        )

    @application.post("/v1/redact", response_model=RedactionResult)
    async def redact_endpoint(req: RedactRequest) -> RedactionResult:
        _, fw, _ = _resolve_runtime(application)
        session_id = _normalize_session_id(req.session_id)
        return fw.redact(req.text, session_id=session_id)

    @application.post("/v1/rehydrate", response_model=RehydrationResult)
    async def rehydrate_endpoint(req: RehydrateRequest) -> RehydrationResult:
        _, fw, _ = _resolve_runtime(application)
        return fw.rehydrate(req.text, session_id=req.session_id)

    @application.post("/v1/proxy/chat", response_model=ProxyChatResponse)
    async def proxy_chat(req: ProxyChatRequest) -> ProxyChatResponse:
        cfg, fw, _ = _resolve_runtime(application)
        session_id = _normalize_session_id(req.session_id)

        messages: list[dict[str, Any]] = []
        total_redact_ms = 0.0
        if req.system_prompt:
            sys_redacted = fw.redact(req.system_prompt, session_id=session_id)
            total_redact_ms += sys_redacted.latency_ms
            messages.append({"role": "system", "content": sys_redacted.redacted_text})

        user_redacted = fw.redact(req.text, session_id=session_id)
        total_redact_ms += user_redacted.latency_ms
        wire_request_text = user_redacted.redacted_text
        messages.append({"role": "user", "content": wire_request_text})

        if req.use_mock_llm:
            upstream_mode: Literal["mock_llm", "openai_compatible"] = "mock_llm"
            wire_response_text = generate_mock_llm_reply(wire_request_text)
        else:
            upstream_mode = "openai_compatible"
            model_name = req.model or cfg.upstream_model
            upstream_data = await _call_upstream_chat_completions(
                settings=cfg,
                messages=messages,
                model=model_name,
                temperature=req.temperature,
                http_client=application.state.http_client,
            )
            wire_response_text = _extract_assistant_content(upstream_data)

        rehydrated = fw.rehydrate(wire_response_text, session_id=session_id)
        return ProxyChatResponse(
            session_id=session_id,
            wire_request_text=wire_request_text,
            wire_response_text=wire_response_text,
            rehydrated_response_text=rehydrated.text,
            spans=user_redacted.spans,
            redact_latency_ms=round(total_redact_ms, 4),
            rehydrate_latency_ms=round(rehydrated.latency_ms, 4),
            upstream_mode=upstream_mode,
        )

    @application.post("/v1/chat/completions")
    async def chat_completions(
        req: ChatCompletionsRequest,
        request: Request,
        response: Response,
    ) -> dict[str, Any]:
        cfg, fw, _ = _resolve_runtime(application)
        header_session = request.headers.get("X-Session-Id")
        session_id = _normalize_session_id(req.session_id or header_session)
        model_name = req.model or cfg.upstream_model

        sanitized_messages: list[dict[str, Any]] = []
        sanitized_user_texts: list[str] = []
        total_redact_ms = 0.0
        total_entities = 0

        for msg in req.messages:
            dumped = msg.model_dump(exclude_none=True)
            role = msg.role.strip().lower()
            content = msg.content

            if role in {"user", "system", "developer"} and isinstance(content, str):
                red = fw.redact(content, session_id=session_id)
                total_redact_ms += red.latency_ms
                total_entities += len(red.spans)
                dumped["content"] = red.redacted_text
                if role == "user":
                    sanitized_user_texts.append(red.redacted_text)
            elif role in {"user", "system", "developer"} and isinstance(content, list):
                new_parts: list[dict[str, Any]] = []
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "text" and isinstance(
                        part.get("text"), str
                    ):
                        red = fw.redact(part["text"], session_id=session_id)
                        total_redact_ms += red.latency_ms
                        total_entities += len(red.spans)
                        updated_part = dict(part)
                        updated_part["text"] = red.redacted_text
                        new_parts.append(updated_part)
                        if role == "user":
                            sanitized_user_texts.append(red.redacted_text)
                    else:
                        new_parts.append(part)
                dumped["content"] = new_parts
            sanitized_messages.append(dumped)

        if req.use_mock_llm is True:
            use_mock = True
        elif req.use_mock_llm is False:
            use_mock = False
        else:
            use_mock = not cfg.upstream_configured

        if use_mock:
            upstream_mode = "mock_llm"
            combined_prompt = "\n".join(sanitized_user_texts)
            wire_assistant = generate_mock_llm_reply(combined_prompt)
            completion_id = f"chatcmpl-edge-{uuid4().hex[:12]}"
            created_ts = int(time.time())
            rehydrated = fw.rehydrate(wire_assistant, session_id=session_id)
            prompt_tokens = _approx_tokens(combined_prompt)
            completion_tokens = _approx_tokens(wire_assistant)
            response_body: dict[str, Any] = {
                "id": completion_id,
                "object": "chat.completion",
                "created": created_ts,
                "model": model_name,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": rehydrated.text},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                },
            }
        else:
            upstream_mode = "openai_compatible"
            passthrough_keys = set(req.model_extra.keys()) if req.model_extra else set()
            extra_payload = {
                k: v
                for k, v in (req.model_extra or {}).items()
                if k in passthrough_keys and k not in {"session_id", "use_mock_llm"}
            }
            upstream_data = await _call_upstream_chat_completions(
                settings=cfg,
                messages=sanitized_messages,
                model=model_name,
                temperature=req.temperature,
                extra_payload=extra_payload,
                http_client=application.state.http_client,
            )
            wire_assistant = _extract_assistant_content(upstream_data)
            rehydrated = fw.rehydrate(wire_assistant, session_id=session_id)
            response_body = dict(upstream_data)
            choices = list(response_body.get("choices", []))
            if choices and isinstance(choices[0], dict):
                choice0 = dict(choices[0])
                msg0 = dict(choice0.get("message", {}))
                msg0["role"] = msg0.get("role", "assistant")
                msg0["content"] = rehydrated.text
                choice0["message"] = msg0
                choices[0] = choice0
                response_body["choices"] = choices

        response_body["edge_pii_shield"] = {
            "session_id": session_id,
            "mode": fw.mode,
            "upstream_mode": upstream_mode,
            "entity_count": total_entities,
            "redact_latency_ms": round(total_redact_ms, 4),
            "rehydrate_latency_ms": round(rehydrated.latency_ms, 4),
        }
        response.headers["X-Edge-PII-Session-Id"] = session_id
        response.headers["X-Edge-PII-Mode"] = fw.mode
        return response_body

    @application.get("/v1/audit", response_model=AuditResponse)
    async def get_audit(limit: int = Query(default=50, ge=1, le=500)) -> AuditResponse:
        _, fw, buffer = _resolve_runtime(application)
        events = buffer.recent(limit=limit)
        return AuditResponse(
            events=events,
            count=len(events),
            max_events=buffer.maxlen,
            mode=fw.mode,
        )

    return application


app = create_app()


def serve() -> None:
    """CLI entry point for ``edge-pii-serve``."""
    parser = argparse.ArgumentParser(
        description="Launch the local edge-pii-shield FastAPI Reversible Privacy Proxy and UI."
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000).")
    parser.add_argument(
        "--model-dir",
        default=None,
        help="Optional override for EDGE_PII_MODEL_DIR export bundle path.",
    )
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload for dev.")
    args = parser.parse_args()

    if args.model_dir:
        os.environ["EDGE_PII_MODEL_DIR"] = str(args.model_dir)

    uvicorn.run(
        "edge_pii_shield.api.app:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )


if __name__ == "__main__":
    serve()
