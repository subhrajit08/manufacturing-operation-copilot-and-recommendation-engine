import pytest
from fastapi import HTTPException

from copilot.auth import check_api_key
from copilot.config import Settings


def test_settings_defaults_weights_sum_to_one():
    s = Settings(
        database_url="mysql+asyncmy://u:p@localhost:3306/db",
        redis_url="redis://localhost:6379/0",
        qdrant_url="http://localhost:6333",
        qdrant_api_key="test",
        gemini_api_key="test",
        app_api_key="secret-key",
    )
    assert pytest.approx(s.dense_weight + s.bm25_weight) == 1.0
    assert s.gemini_model == "gemini-3.5-flash-lite"
    assert s.bm25_saturation_k == 6.0
    assert s.min_relevance_threshold == 0.45


def test_settings_rejects_non_summing_weights():
    with pytest.raises(ValueError):
        Settings(
            database_url="mysql+asyncmy://u:p@localhost:3306/db",
            redis_url="redis://localhost:6379/0",
            qdrant_url="http://localhost:6333",
            qdrant_api_key="test",
            gemini_api_key="test",
            app_api_key="secret-key",
            dense_weight=0.8,
            bm25_weight=0.8,
        )


def test_verify_api_key_rejects_missing_or_wrong():
    with pytest.raises(HTTPException) as exc:
        check_api_key(x_api_key=None, expected_key="secret-key")
    assert exc.value.status_code == 401

    with pytest.raises(HTTPException) as exc2:
        check_api_key(x_api_key="wrong", expected_key="secret-key")
    assert exc2.value.status_code == 401


def test_verify_api_key_accepts_valid():
    assert check_api_key(x_api_key="secret-key", expected_key="secret-key") == "secret-key"
