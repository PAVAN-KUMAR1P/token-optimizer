"""API tests with FastAPI TestClient. Most use fake models; one test uses the real ones."""

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app
from tests.conftest import FakeClassifier, FakeCompressor, FakeEvaluator
from tests.test_acceptance import BAD, GOOD, LONG


@pytest.fixture
def client():
    app = create_app(Settings(load_models_on_startup=False), FakeCompressor({LONG: [BAD, GOOD]}), FakeEvaluator(),
                     classifier=FakeClassifier("developer", 0.81))
    with TestClient(app) as c:
        yield c


def test_health_ok(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["model_loaded"] and body["device"] == "cpu"
    assert body["compress_loaded"] and body["classifier_loaded"] and body["classifier_version"] == 2
    assert "balanced" in body["modes"] and "token_efficient" in body["modes"]


def test_optimize_accepted_shape(client):
    r = client.post("/api/optimize", json={"prompt": LONG})
    assert r.status_code == 200
    b = r.json()
    for key in ["original_prompt", "optimized_prompt", "original_tokens", "optimized_tokens", "tokens_saved",
                "reduction_percentage", "semantic_score", "accepted", "validation"]:
        assert key in b
    assert b["accepted"] and b["optimized_prompt"] == GOOD
    assert b["tokens_saved"] == b["original_tokens"] - b["optimized_tokens"] > 0
    v = b["validation"]
    assert v["intent_preserved"] and v["constraints_preserved"] and v["requirements_preserved"]
    assert v["missing_information"] == [] and len(v["checks"]) == 9
    assert len(b["candidates"]) == 2 and b["rejection_reasons"] == []
    assert b["mode"] == "balanced" and b["role"] == "developer" and b["role_source"] == "classifier"


def test_optimize_with_mode_and_role(client):
    b = client.post("/api/optimize", json={"prompt": LONG, "mode": "token_efficient", "role": "student"}).json()
    assert b["mode"] == "token_efficient" and b["role"] == "student" and b["role_source"] == "user"


def test_optimize_performance_without_model_is_503(client):
    assert client.post("/api/optimize", json={"prompt": LONG, "mode": "performance"}).status_code == 503


@pytest.mark.parametrize("payload", [{"prompt": "x", "mode": "fast"}, {"prompt": "x", "role": "chef"}])
def test_optimize_bad_mode_or_role(client, payload):
    assert client.post("/api/optimize", json=payload).status_code == 422


def test_optimize_rejected_returns_original():
    app = create_app(Settings(load_models_on_startup=False), FakeCompressor({LONG: [BAD]}), FakeEvaluator())
    with TestClient(app) as c:
        b = c.post("/api/optimize", json={"prompt": LONG}).json()
    assert not b["accepted"] and b["optimized_prompt"] == LONG and b["tokens_saved"] == 0
    assert b["rejection_reasons"] and b["best_candidate"]["text"] == BAD
    assert not b["validation"]["constraints_preserved"]


@pytest.mark.parametrize("payload", [{"prompt": ""}, {"prompt": "   "}, {}, {"prompt": 5}])
def test_optimize_validation_errors(client, payload):
    assert client.post("/api/optimize", json=payload).status_code == 422


def test_optimize_too_long():
    app = create_app(Settings(load_models_on_startup=False, max_input_chars=20), FakeCompressor(), FakeEvaluator())
    with TestClient(app) as c:
        assert c.post("/api/optimize", json={"prompt": "x" * 21}).status_code == 413


def test_models_missing_returns_503_and_degraded():
    app = create_app(Settings(load_models_on_startup=False))
    with TestClient(app) as c:
        assert c.post("/api/optimize", json={"prompt": "Explain DNS."}).status_code == 503
        h = c.get("/api/health").json()
    assert h["status"] == "degraded" and not h["model_loaded"]


def test_bad_model_dir_reports_error(tmp_path):
    app = create_app(Settings(compress_dir=tmp_path / "missing", classifier_path=tmp_path / "x.joblib"),
                     evaluator=FakeEvaluator())
    with TestClient(app) as c:
        h = c.get("/api/health").json()
    assert not h["model_loaded"] and any("not found" in e for e in h["errors"])
    assert not h["classifier_loaded"]


def test_cors_allows_frontend_origin(client):
    r = client.options("/api/optimize", headers={"Origin": "http://localhost:5173",
                                                 "Access-Control-Request-Method": "POST"})
    assert r.headers.get("access-control-allow-origin") == "http://localhost:5173"


def test_cors_blocks_unknown_origin(client):
    r = client.options("/api/optimize", headers={"Origin": "http://evil.example",
                                                 "Access-Control-Request-Method": "POST"})
    assert "access-control-allow-origin" not in r.headers


@pytest.mark.model
def test_real_models_end_to_end():
    app = create_app(Settings(device="cpu"))
    with TestClient(app) as c:
        h = c.get("/api/health").json()
        assert h["status"] == "ok", h
        b = c.post("/api/optimize", json={"prompt": LONG}).json()
    assert b["original_tokens"] == 30 and b["role_source"] == "classifier"
    assert isinstance(b["accepted"], bool) and b["semantic_score"] is not None
    if b["accepted"]:
        assert b["tokens_saved"] > 0 and b["validation"]["missing_information"] == []
    else:
        assert b["optimized_prompt"] == LONG
