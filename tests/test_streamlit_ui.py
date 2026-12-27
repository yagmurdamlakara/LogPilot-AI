"""The redesigned screen: untrusted text stays text, and a click opens the right block."""
from __future__ import annotations

import tomllib
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from src.app import streamlit_app

ROOT = Path(__file__).resolve().parents[1]


def test_log_lines_are_escaped_and_cited_lines_are_marked():
    rendered = streamlit_app._log_html(
        ["INFO <script>alert(1)</script>", "WARN second", "INFO third"], cited=["WARN second"]
    )

    assert "<script>" not in rendered
    assert "&lt;script&gt;" in rendered
    assert rendered.count("cited") == 1
    assert 'class="warn cited"' in rendered


def test_model_text_is_escaped(monkeypatch):
    rendered = []
    monkeypatch.setattr(streamlit_app.st, "html", rendered.append)
    monkeypatch.setattr(streamlit_app.st, "caption", lambda *_: None)
    bad = "<img src=x onerror=alert(1)>"

    streamlit_app.render_explanation({
        "summary": bad, "possible_causes": [bad], "recommendations": [bad],
        "limitations": [bad], "evidence": [], "confidence": "düşük",
        "model_confidence": "yüksek",
    })

    assert "<img" not in "".join(rendered)
    assert "".join(rendered).count("&lt;img") == 4


@pytest.mark.parametrize(
    ("search", "rows", "cells", "expected"),
    [
        ("", [], [], 0),
        ("", [2], [], 2),
        ("", [], [(1, "block_id")], 1),
        ("blk_7", [1], [], 3),  # second match in the filtered view is row 3 overall
        ("blk_7", [9], [], 1),  # a stale row number falls back to the first match
        ("no-match", [], [], None),
    ],
)
def test_selection_maps_back_to_the_unfiltered_list(monkeypatch, search, rows, cells, expected):
    anomalies = pd.DataFrame(
        {"block_id": ["blk_1", "blk_70", "blk_2", "blk_71"], "anomaly_score": [0.9] * 4},
        index=[10, 11, 12, 13],
    )
    event = SimpleNamespace(selection=SimpleNamespace(rows=rows, cells=cells))
    monkeypatch.setattr(streamlit_app, "SEARCH_MIN_ROWS", 0)
    monkeypatch.setattr(streamlit_app.st, "text_input", lambda *_, **__: search)
    monkeypatch.setattr(streamlit_app.st, "dataframe", lambda *_, **__: event)
    monkeypatch.setattr(streamlit_app.st, "info", lambda *_: None)

    assert streamlit_app._select_anomaly(anomalies, "sha") == expected


def test_page_requests_nothing_from_outside_servers():
    config = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
    source = (ROOT / "src" / "app" / "streamlit_app.py").read_text(encoding="utf-8")

    assert config["browser"]["gatherUsageStats"] is False
    outside = source.replace("http://www.w3.org/2000/svg", "")  # an XML name, never requested
    assert "https://" not in outside and "http://" not in outside


@pytest.mark.parametrize(("default", "expected"), [(2, 2), (9, 0)])
def test_the_opened_block_survives_a_visit_to_the_other_view(monkeypatch, default, expected):
    anomalies = pd.DataFrame({"block_id": ["blk_1", "blk_2", "blk_3"], "anomaly_score": [0.9] * 3})
    event = SimpleNamespace(selection=SimpleNamespace(rows=[], cells=[]))
    monkeypatch.setattr(streamlit_app.st, "dataframe", lambda *_, **__: event)

    assert streamlit_app._select_anomaly(anomalies, "sha", default) == expected


def test_the_tab_icon_and_the_sidebar_logo_show_the_same_mark():
    icon = streamlit_app._logo_icon().convert("RGB")
    svg = streamlit_app._logo_svg()

    for color, _points in streamlit_app.LOGO_SHAPES:
        assert color in svg
    assert icon.size == (64, 64)
    assert icon.getpixel((30, 32)) == (0xFF, 0x7A, 0x72)
