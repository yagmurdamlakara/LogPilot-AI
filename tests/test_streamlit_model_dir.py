"""The dashboard must not let a browser choose which model bundle gets unpickled."""
from __future__ import annotations

import inspect
import tomllib
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from src.app import streamlit_app
from src.inference import predictor as predictor_module

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_ARTIFACTS = ROOT / "model_artifacts" / "seed_11"


@pytest.fixture
def loaded_dirs(monkeypatch):
    """Run the app against a fake predictor that records the directory it receives."""
    calls: list[Path] = []

    class FakePredictor:
        threshold = 0.5

        def __init__(self, artifact_dir):
            calls.append(Path(artifact_dir))

    monkeypatch.setattr(predictor_module, "LogPilotPredictor", FakePredictor)
    st.cache_resource.clear()
    yield calls
    st.cache_resource.clear()


def run_app() -> AppTest:
    app = AppTest.from_file(str(ROOT / "src" / "app" / "streamlit_app.py"), default_timeout=30)
    app.run()
    assert not app.exception
    return app


def test_app_loads_only_the_fixed_bundle(loaded_dirs):
    run_app()

    assert loaded_dirs == [EXPECTED_ARTIFACTS]


def test_app_offers_no_free_text_input_for_a_model_path(loaded_dirs):
    app = run_app()

    assert not app.text_input
    assert not app.sidebar.text_area


def test_query_parameters_do_not_change_the_bundle(loaded_dirs):
    app = AppTest.from_file(str(ROOT / "src" / "app" / "streamlit_app.py"), default_timeout=30)
    app.query_params["artifact_dir"] = r"\\attacker\share\bundle"
    app.run()

    assert not app.exception
    assert loaded_dirs == [EXPECTED_ARTIFACTS]


def test_load_predictor_takes_no_path_argument():
    assert not inspect.signature(streamlit_app.load_predictor).parameters


def test_server_listens_on_loopback_only():
    config = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))

    assert config["server"]["address"] == "127.0.0.1"
    assert config["server"]["maxUploadSize"] == 2048
