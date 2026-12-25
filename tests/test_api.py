"""Integration tests for the FastAPI Reversible Privacy Proxy and Demo UI."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from edge_pii_shield.api.app import ProxySettings, create_app

_FAKE_KEY = "sk-test-" + "ApiTestSyntheticKey000011112222"


def _make_settings(tmp_path: Path, **overrides: object) -> ProxySettings:
    defaults: dict[str, object] = {
        "model_dir": tmp_path / "no_bundle",
        "enable_regex_guard": True,
        "vault_ttl_seconds": 600.0,
    }
    defaults.update(overrides)
    return ProxySettings(**defaults)  # type: ignore[arg-type]


def test_health_and_ui_routes(tmp_path: Path) -> None:
    app = create_app(settings=_make_settings(tmp_path))
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        body = health.json()
        assert body["status"] == "ok"
        assert body["mode"] == "regex_fallback"
        assert body["process_rss_mb"] > 0
        assert body["active_sessions"] == 0
        assert body["upstream_configured"] is False

        ui = client.get("/")
        assert ui.status_code == 200
        assert "text/html" in ui.headers["content-type"]
        assert "edge-pii-shield" in ui.text
        assert "Send Through Privacy Firewall" in ui.text
        assert "Messy Support Chat" in ui.text
        assert "Hard Negative (Safe Log)" in ui.text


def test_redact_rehydrate_proxy_chat_and_audit_privacy(tmp_path: Path) -> None:
    app = create_app(settings=_make_settings(tmp_path))
    raw_email = "alice@example.com"
    raw_phone = "+91 90000 12345"
    raw_card = "4111-1111-1111-1111"
    raw_pan = "ABCPK1234F"
    raw_text = (
        f"Contact {raw_email} or {raw_phone}. "
        f"Card {raw_card}, PAN {raw_pan}, key {_FAKE_KEY}."
    )

    with TestClient(app) as client:
        # Direct redact + rehydrate round-trip.
        red_resp = client.post("/v1/redact", json={"text": raw_text, "session_id": "sess-1"})
        assert red_resp.status_code == 200
        red_data = red_resp.json()
        assert "[EMAIL_1]" in red_data["redacted_text"]
        assert "[SECRET_KEY_1]" in red_data["redacted_text"]
        for secret in (raw_email, raw_phone, raw_card, raw_pan, _FAKE_KEY):
            assert secret not in red_data["redacted_text"]

        rehyd_resp = client.post(
            "/v1/rehydrate",
            json={"text": red_data["redacted_text"], "session_id": "sess-1"},
        )
        assert rehyd_resp.status_code == 200
        assert rehyd_resp.json()["text"] == raw_text

        # Full /v1/proxy/chat with built-in Mock Cloud LLM.
        proxy_resp = client.post(
            "/v1/proxy/chat",
            json={"text": raw_text, "session_id": "sess-proxy", "use_mock_llm": True},
        )
        assert proxy_resp.status_code == 200
        proxy_data = proxy_resp.json()
        assert proxy_data["session_id"] == "sess-proxy"
        assert proxy_data["upstream_mode"] == "mock_llm"
        assert proxy_data["redact_latency_ms"] >= 0.0
        assert proxy_data["rehydrate_latency_ms"] >= 0.0

        for secret in (raw_email, raw_phone, raw_card, raw_pan, _FAKE_KEY):
            assert secret not in proxy_data["wire_request_text"]
            assert secret not in proxy_data["wire_response_text"]
            assert secret in proxy_data["rehydrated_response_text"]

        assert "[EMAIL_1]" in proxy_data["wire_request_text"]
        assert "[SECRET_KEY_1]" in proxy_data["wire_response_text"]

        # Calling with use_mock_llm=False when upstream is unconfigured returns 400.
        bad_resp = client.post(
            "/v1/proxy/chat",
            json={"text": "hello", "use_mock_llm": False},
        )
        assert bad_resp.status_code == 400

        # Audit log must never expose plaintext PII anywhere in serialized JSON.
        audit_resp = client.get("/v1/audit?limit=20")
        assert audit_resp.status_code == 200
        audit_json = audit_resp.text
        for secret in (raw_email, raw_phone, raw_card, raw_pan, _FAKE_KEY):
            assert secret not in audit_json
        audit_payload = audit_resp.json()
        assert audit_payload["count"] >= 4
        assert any(ev["event_type"] == "redact" for ev in audit_payload["events"])
        assert any(ev["event_type"] == "rehydrate" for ev in audit_payload["events"])


def test_chat_completions_mock_and_live_upstream_boundary(tmp_path: Path) -> None:
    captured_requests: list[dict[str, object]] = []

    def _mock_upstream_handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        assert request.headers["Authorization"] == "Bearer test-upstream-key"
        payload = json.loads(request.content.decode("utf-8"))
        captured_requests.append(payload)
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-upstream-1",
                "object": "chat.completion",
                "created": 1700000000,
                "model": payload["model"],
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": (
                                "Resolved ticket for [EMAIL_1] after rotating [SECRET_KEY_1]."
                            ),
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 12, "completion_tokens": 10, "total_tokens": 22},
            },
        )

    transport = httpx.MockTransport(_mock_upstream_handler)
    mock_client = httpx.AsyncClient(transport=transport)

    # First verify default mock mode when upstream is NOT configured.
    mock_app = create_app(settings=_make_settings(tmp_path))
    with TestClient(mock_app) as client:
        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "demo-model",
                "session_id": "openai-mock",
                "messages": [
                    {"role": "system", "content": "Support email is ops@example.com"},
                    {"role": "user", "content": f"Help bob@example.com with {_FAKE_KEY}"},
                ],
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["object"] == "chat.completion"
        assert body["choices"][0]["message"]["role"] == "assistant"
        content = body["choices"][0]["message"]["content"]
        assert "bob@example.com" in content
        assert _FAKE_KEY in content
        assert body["edge_pii_shield"]["upstream_mode"] == "mock_llm"
        assert resp.headers["X-Edge-PII-Session-Id"] == "openai-mock"

    # Now verify real upstream forwarding strips ALL raw PII from both system and user messages.
    live_settings = _make_settings(
        tmp_path,
        upstream_base_url="https://llm.example.test/v1",
        upstream_api_key="test-upstream-key",
        upstream_model="gpt-4o-mini",
    )
    live_app = create_app(settings=live_settings, http_client=mock_client)
    with TestClient(live_app) as client:
        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "gpt-4o-mini",
                "session_id": "openai-live",
                "messages": [
                    {"role": "system", "content": "Escalate to ops@example.com."},
                    {
                        "role": "user",
                        "content": f"My key is {_FAKE_KEY} and mail is ops@example.com",
                    },
                ],
            },
        )
        assert resp.status_code == 200
        assert len(captured_requests) == 1
        wire_json = json.dumps(captured_requests[0])
        assert "ops@example.com" not in wire_json
        assert _FAKE_KEY not in wire_json
        assert "[EMAIL_1]" in wire_json
        assert "[SECRET_KEY_1]" in wire_json

        rehydrated_content = resp.json()["choices"][0]["message"]["content"]
        expected = f"Resolved ticket for ops@example.com after rotating {_FAKE_KEY}."
        assert rehydrated_content == expected
        assert resp.json()["edge_pii_shield"]["upstream_mode"] == "openai_compatible"
