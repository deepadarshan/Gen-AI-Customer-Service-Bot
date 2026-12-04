import pytest
from server import app


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client


def test_status_endpoint(client):
    res = client.get("/api/status")
    assert res.status_code == 200
    data = res.get_json()
    assert data["is_online"] is True
    assert data["provider"] == "groq"
    assert data["chat_model"] == "qwen/qwen3.8-27b"
    assert data["faq_count"] > 0


def test_example_questions(client):
    res = client.get("/api/example-questions")
    assert res.status_code == 200
    data = res.get_json()
    assert "questions" in data
    assert len(data["questions"]) >= 5


def test_dataset_endpoint(client):
    res = client.get("/api/dataset")
    assert res.status_code == 200
    data = res.get_json()
    assert "entries" in data
    assert data["total"] > 0


def test_search_endpoint(client):
    res = client.post("/api/search", json={"query": "Do you provide EMI?", "top_k": 3})
    assert res.status_code == 200
    data = res.get_json()
    assert data["is_confident"] is True
    assert len(data["matches"]) > 0


def test_reset_endpoint(client):
    res = client.post("/api/reset")
    assert res.status_code == 200
    data = res.get_json()
    assert data["status"] == "ok"


def test_feedback_endpoint(client):
    res = client.post("/api/feedback", json={"feedback": "helpful"})
    assert res.status_code == 200
    data = res.get_json()
    assert data["status"] == "ok"


def test_chat_endpoint(client):
    res = client.post("/api/chat", json={"message": "Can I get an EMI option for the course?"})
    assert res.status_code == 200
    data = res.get_json()
    assert "response" in data
    assert len(data["response"]) > 0
    assert data["mode"] == "online"
    assert len(data["sources"]) > 0

