from __future__ import annotations

import logging
from pathlib import Path

import pytest

from blueprint_pipeline.core import logging_utils


def test_logging_utils_sanitizes_sensitive_and_structured_fields(
    caplog: pytest.LogCaptureFixture,
    tmp_path: Path,
) -> None:
    assert logging_utils._redacted_marker("") == "<redacted:sensitive>"
    assert logging_utils._sanitize_value("api_key", "secret") == "<redacted:api-key>"
    assert logging_utils._sanitize_value("path", tmp_path / "artifact.json") == str(
        tmp_path / "artifact.json"
    )
    assert (
        logging_utils._sanitize_value("url", "https://x.test/file?X-Goog-Signature=abc")
        == "<redacted:signed-url>"
    )
    assert logging_utils._sanitize_value("nested", {"token": "secret"}) == {
        "token": "<redacted:token>"
    }
    assert logging_utils._sanitize_value("items", [{"password": "secret"}]) == [
        {"password": "<redacted:password>"}
    ]
    assert logging_utils._sanitize_value("count", 3) == 3
    assert logging_utils._format_fields({}) == ""

    logger = logging.getLogger("blueprint_pipeline.test_logging_utils")
    with caplog.at_level(logging.INFO, logger=logger.name):
        logging_utils.log_event(
            logger,
            logging.INFO,
            "coverage.event\r\nforged-event",
            message="coverage message\nforged-message",
            api_key="secret",
            artifact_path=tmp_path / "artifact.json",
            detail="safe detail\nforged-field\r",
            **{"not-an-identifier": "kept"},
        )

    record = caplog.records[-1]
    assert record.blueprint_event == "coverage.event\\r\\nforged-event"
    assert "\n" not in record.getMessage()
    assert "coverage message\\nforged-message" in record.getMessage()
    assert record.blueprint_fields["api_key"] == "<redacted:api-key>"
    assert record.blueprint_fields["detail"] == "safe detail\\nforged-field\\r"
    assert "detail='safe detail\\\\nforged-field\\\\r'" in record.getMessage()
    assert record.artifact_path == str(tmp_path / "artifact.json")
    assert not hasattr(record, "not-an-identifier")


