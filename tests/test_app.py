import pytest
from streamlit.testing.v1 import AppTest

from calibrado import data, model


def test_app_runs_without_errors():
    if any(not data.raw_path(s, c).exists() for s in data.SEASONS for c in data.LEAGUES):
        pytest.skip("raw files not downloaded; run `python -m calibrado.data` first")
    app = AppTest.from_file(str(model.ROOT / "app.py"), default_timeout=120).run()
    assert not app.exception
    assert len(app.tabs) == 4
