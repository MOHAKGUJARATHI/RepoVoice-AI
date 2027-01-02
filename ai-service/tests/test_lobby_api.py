from __future__ import annotations

import asyncio
import logging
import threading
from contextlib import AbstractContextManager
from typing import Any, Protocol, cast

import fitz  # type: ignore[import-untyped]
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import SecretStr
from pytest import LogCaptureFixture
from starlette.testclient import WebSocketTestSession

from app.builder.schemas import (
    BuilderStats,
    Probes,
    QuestionGraph,
    QuestionGraphMeta,
    QuestionNode,
)
from app.config import Settings, get_settings
from app.jobs.runner import JobRunner
from app.jobs.store import GraphStore, JobStore
from app.main import JobRuntime, app, get_llm_chain, get_tts_factory, get_tts_fallback_factory
from app.voice.ws_auth import mint_ws_token

TEST_SECRET = "lobby-api-test-secret"
VALID_ORIGIN = "http://localhost:5173"


class _WsTestClient(Protocol):
    def websocket_connect(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = None,
    ) -> AbstractContextManager[WebSocketTestSession]: ...


def _make_pdf(text: str = "UNIQUE_RESUME_SECRET_TEXT built Express API.") -> bytes:
    fitz_mod = cast(Any, fitz)
    doc: Any = fitz_mod.open()
    page: Any = doc.new_page()
    page.insert_text((72, 72), text)
    data = bytes(doc.tobytes())
    doc.close()
    return data


def _make_graph(concept: str, question: str) -> QuestionGraph:
    return QuestionGraph(
        nodes=[
            QuestionNode(
                node_id="overview",
                source_mode="resume_only",
                node_type="overview",
                source="overview",
                concept=concept,
                seed_question=question,
                expected_signals=["sig one", "sig two"],
                common_wrong_answers=["wrong"],
                probes=Probes(
                    clarify=["Clarify?"],
                    edge_case=["Edge case?"],
                    trade_off=["Trade off?"],
                    scale=["Scale?"],
                ),
                difficulty=1,
            )
        ],
        order=["overview"],
        meta=QuestionGraphMeta(
            mode="resume_only",
            project_name=concept,
            builder_stats=BuilderStats(llm_calls=0),
            created_at="2027-01-02T00:00:00Z",
        ),
    )


def _configure_app(
    *,
    dev_enabled: bool = True,
    client_host: str | None = None,
    build_fn: Any = None,
) -> tuple[Any, JobRuntime]:
    _ = client_host
    settings = Settings(
        service_token=SecretStr(TEST_SECRET),
        client_origin=VALID_ORIGIN,
        dev_token_endpoint=dev_enabled,
        build_max_concurrent=1,
        build_max_queued=3,
        deepgram_api_key=None,
        groq_api_key=None,
        gemini_api_key=None,
        stt_model=None,
        tts_voice=None,
        tts_fallback_voice=None,
        interview_graph_path=None,
    )
    runtime = JobRuntime(settings)
    if build_fn is not None:
        runtime.runner = JobRunner(
            settings, runtime.job_store, runtime.graph_store, build_fn=build_fn
        )
    app.state.job_runtime = runtime
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_llm_chain] = lambda: None
    app.dependency_overrides[get_tts_factory] = lambda: None
    app.dependency_overrides[get_tts_fallback_factory] = lambda: None
    return cast(Any, TestClient(app)), runtime


def test_service_endpoints_require_token_and_never_expose_questions(
    caplog: LogCaptureFixture,
) -> None:
    secret_question = "SECRET_QUESTION_MUST_NOT_APPEAR_IN_STATUS"
    gate = threading.Event()
    finished = threading.Event()

    async def _fake_build(*_args: Any) -> QuestionGraph:
        while not gate.is_set():
            await asyncio.sleep(0)
        try:
            return _make_graph("Webhook Flow", secret_question)
        finally:
            finished.set()

    client, runtime = _configure_app(dev_enabled=False, build_fn=_fake_build)
    pdf = _make_pdf()
    try:
        with client:
            # Override job_runtime again after lifespan starts a default JobRuntime.
            test_settings = cast(Settings, app.dependency_overrides[get_settings]())
            runtime = JobRuntime(test_settings)
            runtime.runner = JobRunner(
                test_settings, runtime.job_store, runtime.graph_store, build_fn=_fake_build
            )
            app.state.job_runtime = runtime
            # Missing service token -> 401.
            r_unauth = client.post(
                "/build-jobs",
                data={"consent": "true"},
                files={"file": ("resume.pdf", pdf, "application/pdf")},
            )
            assert r_unauth.status_code == 401

            # Dev router disabled -> 404.
            r_dev = client.post(
                "/dev/scan-resume",
                files={"file": ("resume.pdf", pdf, "application/pdf")},
            )
            assert r_dev.status_code == 404

            headers = {"X-Service-Token": TEST_SECRET}
            with caplog.at_level(logging.INFO):
                r_submit = client.post(
                    "/build-jobs",
                    headers=headers,
                    data={"consent": "true"},
                    files={"file": ("resume.pdf", pdf, "application/pdf")},
                )
                assert r_submit.status_code == 202
                job_id = cast(dict[str, Any], r_submit.json())["job_id"]

                # Session creation before done -> 409.
                r_conflict = client.post(
                    "/interview-sessions",
                    headers=headers,
                    json={"job_id": job_id},
                )
                assert r_conflict.status_code == 409

                # Finish job deterministically via threading.Event.
                gate.set()
                assert finished.wait(timeout=2.0)
                view: dict[str, Any] = {}
                for _ in range(100):
                    poll = client.get(f"/build-jobs/{job_id}", headers=headers)
                    assert poll.status_code == 200
                    view = cast(dict[str, Any], poll.json())
                    if view["status"] == "done":
                        break
                assert view["status"] == "done"
                raw_json = str(view)
                assert secret_question not in raw_json
                assert "UNIQUE_RESUME_SECRET_TEXT" not in raw_json
                assert view["topics"] == ["Webhook Flow"]

                r_sess = client.post(
                    "/interview-sessions",
                    headers=headers,
                    json={"job_id": job_id},
                )
                assert r_sess.status_code == 200
                sess_id = cast(dict[str, Any], r_sess.json())["session_id"]

                # DELETE session & job -> 204, second DELETE -> 404.
                assert (
                    client.delete(
                        f"/interview-sessions/{sess_id}", headers=headers
                    ).status_code
                    == 204
                )
                assert (
                    client.delete(
                        f"/interview-sessions/{sess_id}", headers=headers
                    ).status_code
                    == 404
                )
                assert (
                    client.delete(f"/build-jobs/{job_id}", headers=headers).status_code == 204
                )
                assert (
                    client.delete(f"/build-jobs/{job_id}", headers=headers).status_code == 404
                )

            assert secret_question not in caplog.text
            assert "UNIQUE_RESUME_SECRET_TEXT" not in caplog.text
    finally:
        app.dependency_overrides.clear()
        del runtime


def test_dev_router_loopback_and_cors() -> None:
    client, _runtime = _configure_app(dev_enabled=True)
    try:
        # Allowed origin header reflected in CORS response.
        r_ok = client.options(
            "/dev/build-jobs",
            headers={
                "Origin": VALID_ORIGIN,
                "Access-Control-Request-Method": "POST",
            },
        )
        assert r_ok.headers.get("access-control-allow-origin") == VALID_ORIGIN

        # Non-loopback client rejected with 403.
        non_local: Any = TestClient(app, client=("10.0.0.9", 50000))
        r_forbidden = non_local.get("/dev/ws-token?session_id=abc")
        assert r_forbidden.status_code == 403
    finally:
        app.dependency_overrides.clear()


def test_ws_engine_uses_distinct_session_graphs_and_survives_purge() -> None:
    settings = Settings(
        service_token=SecretStr(TEST_SECRET),
        client_origin=VALID_ORIGIN,
        dev_token_endpoint=True,
        deepgram_api_key=None,
        groq_api_key=None,
        gemini_api_key=None,
        stt_model=None,
        tts_voice=None,
        tts_fallback_voice=None,
        interview_graph_path=None,
    )
    js = JobStore()
    gs = GraphStore()
    g1 = _make_graph("Payments", "How does your Stripe webhook verify signatures?")
    g2 = _make_graph("Caching", "Why did you introduce Redis in the read path?")
    j1 = js.create_job(b"%PDF-1")
    j2 = js.create_job(b"%PDF-2")
    gs.put_job_graph(j1.id, g1)
    gs.put_job_graph(j2.id, g2)
    s1 = gs.create_session(j1.id)
    s2 = gs.create_session(j2.id)
    assert s1 is not None and s2 is not None

    rt = JobRuntime(settings)
    rt.job_store = js
    rt.graph_store = gs
    ws_app: FastAPI = app
    ws_app.state.job_runtime = rt
    ws_app.dependency_overrides[get_settings] = lambda: settings
    ws_app.dependency_overrides[get_llm_chain] = lambda: None
    ws_app.dependency_overrides[get_tts_factory] = lambda: None
    ws_app.dependency_overrides[get_tts_fallback_factory] = lambda: None

    client = cast(_WsTestClient, cast(object, TestClient(ws_app)))
    try:
        tok1 = mint_ws_token(s1.session_id, TEST_SECRET, 60)
        with client.websocket_connect(
            f"/ws/interview/{s1.session_id}?token={tok1}",
            headers={"Origin": VALID_ORIGIN},
        ) as ws1:
            ws1.send_json({"type": "start"})
            # Purge session graph while connected; running controller keeps its reference.
            gs.delete_session(s1.session_id)
            chunks1: list[str] = []
            while True:
                msg = cast(dict[str, Any], ws1.receive_json())
                if msg.get("type") == "reply_chunk":
                    chunks1.append(str(msg.get("text", "")))
                if msg.get("type") == "status" and msg.get("state") == "listening":
                    break
            assert any("Stripe webhook" in c for c in chunks1)

        tok2 = mint_ws_token(s2.session_id, TEST_SECRET, 60)
        with client.websocket_connect(
            f"/ws/interview/{s2.session_id}?token={tok2}",
            headers={"Origin": VALID_ORIGIN},
        ) as ws2:
            ws2.send_json({"type": "start"})
            chunks2: list[str] = []
            while True:
                msg = cast(dict[str, Any], ws2.receive_json())
                if msg.get("type") == "reply_chunk":
                    chunks2.append(str(msg.get("text", "")))
                if msg.get("type") == "status" and msg.get("state") == "listening":
                    break
            assert any("Redis" in c for c in chunks2)
    finally:
        ws_app.dependency_overrides.clear()
