from datetime import datetime


def test_create_document_returns_201_with_saved_fields(client):
    payload = {
        "title": "Test document",
        "content": "This is the content of the test document.",
        "source": "pytest",
    }

    response = client.post("/documents", json=payload)

    assert response.status_code == 201

    body = response.json()
    assert isinstance(body["id"], int) and body["id"] > 0
    assert body["title"] == payload["title"]
    assert body["content"] == payload["content"]
    assert body["source"] == payload["source"]

    created_at = datetime.fromisoformat(body["created_at"])
    assert created_at.tzinfo is not None