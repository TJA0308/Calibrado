import pytest

from calibrado import data, webpage


def test_page_builds_with_every_section(tmp_path):
    if any(not data.raw_path(s, c).exists() for s in data.SEASONS for c in data.LEAGUES):
        pytest.skip("raw files not downloaded; run `python -m calibrado.data` first")
    html = webpage.build(tmp_path).read_text(encoding="utf-8")
    for heading in ("Predictions", "2025/26 test", "Elo ratings"):
        assert heading in html
    assert (tmp_path / webpage.CHART).exists()
