import logging
from pathlib import Path
from unittest.mock import Mock

import pytest

from idle_land_detection import cli, gee


def test_help(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main(["--help"])
    assert exc.value.code == 0
    assert "check-gee" in capsys.readouterr().out


def test_connectivity_smoke(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    sdk = Mock()
    collection = "COPERNICUS/S2_SR_HARMONIZED"
    sdk.data.getAsset.return_value = {"type": "IMAGE_COLLECTION"}
    monkeypatch.setattr(gee, "ee", sdk)
    monkeypatch.setenv("GEE_PROJECT_ID", "test-project")
    monkeypatch.delenv("STUDY_REGION_NAME", raising=False)
    monkeypatch.delenv("STUDY_REGION_BBOX", raising=False)

    with caplog.at_level(logging.INFO):
        assert cli.main(["check-gee", "--env-file", str(tmp_path / ".env")]) == 0
    sdk.Initialize.assert_called_once_with(project="test-project")
    sdk.data.getAsset.assert_called_once_with(f"projects/earthengine-public/assets/{collection}")
    assert "gee_check_succeeded" in caplog.text


@pytest.mark.parametrize("stage", ["initialize", "request"])
def test_connectivity_failure(
    stage: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    sdk = Mock(EEException=gee.ee.EEException)
    failure = sdk.EEException("private error details")
    if stage == "initialize":
        sdk.Initialize.side_effect = failure
    else:
        sdk.data.getAsset.side_effect = failure
    monkeypatch.setattr(gee, "ee", sdk)
    monkeypatch.setenv("GEE_PROJECT_ID", "test-project")
    monkeypatch.delenv("STUDY_REGION_NAME", raising=False)
    monkeypatch.delenv("STUDY_REGION_BBOX", raising=False)

    assert cli.main(["check-gee", "--env-file", str(tmp_path / ".env")]) == 1
    assert "gee_check_failed" in caplog.text
    assert "private error details" not in caplog.text
    if stage == "initialize":
        sdk.data.getAsset.assert_not_called()


def test_missing_project_stops_before_sdk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    check = Mock()
    monkeypatch.setattr(cli, "check_connectivity", check)
    monkeypatch.delenv("GEE_PROJECT_ID", raising=False)

    assert cli.main(["check-gee", "--env-file", str(tmp_path / ".env")]) == 2
    check.assert_not_called()
    assert "GEE_PROJECT_ID" in caplog.text
