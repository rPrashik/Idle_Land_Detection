from pathlib import Path

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("folium")
from streamlit.testing.v1 import AppTest

from idle_land_detection.remote_jobs import RemoteJobs

ROOT = Path(__file__).resolve().parents[1]
WORKBENCH = "local_dashboard_app.py" if (ROOT / "local_dashboard_app.py").is_file() else "dashboard_app.py"
LEGACY = "dashboard_legacy.py" if (ROOT / "dashboard_legacy.py").is_file() else "dashboard_app.py"


@pytest.mark.parametrize(("entry", "direct", "remote"), [
    (WORKBENCH, "Direct CPU", "Colab / Drive"),
    (LEGACY, "Direct U-Net prediction", "Remote U-Net prediction"),
])
def test_drive_is_optional_and_stale_selection_returns_to_direct(monkeypatch, tmp_path, entry, direct, remote):
    monkeypatch.delenv("IDLE_REMOTE_JOBS_DIR", raising=False)
    monkeypatch.delenv("IDLE_REMOTE_EXPIRY_SECONDS", raising=False)
    app = AppTest.from_file(ROOT / entry).run()
    assert app.radio[0].value == direct and remote not in app.radio[0].options
    assert not app.exception and not app.warning
    assert any(button.label == "Run Detection" and not button.disabled for button in app.button)

    queue = tmp_path / "remote_jobs"
    monkeypatch.setenv("IDLE_REMOTE_JOBS_DIR", str(queue))
    app.run()
    assert app.radio[0].value == direct and remote not in app.radio[0].options
    assert not queue.exists()
    assert not app.exception and not app.warning

    RemoteJobs(queue).initialize()
    app.run()
    assert app.radio[0].value == direct and remote in app.radio[0].options
    app.radio[0].set_value(remote).run()
    assert app.radio[0].value == remote and not app.warning
    monkeypatch.delenv("IDLE_REMOTE_JOBS_DIR")
    app.run()
    assert app.radio[0].value == direct and remote not in app.radio[0].options
    assert not app.exception and not app.warning
