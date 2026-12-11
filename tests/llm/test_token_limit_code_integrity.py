"""The gate refuses to run code that differs from the code Prepare recorded.

End-to-end cases run the runner from a byte copy of the repository in a
separate process, so the code that executes is really the modified (or
unmodified) copy. All data is synthetic; no Ollama call is made.
"""

import ast
import hashlib
import json
import os
import shutil
import subprocess
import sys
import textwrap
import types
from pathlib import Path

import pytest

from scripts import run_token_limit_experiment as experiment
from tests.llm.test_token_limit_experiment import (
    _consumption_path,
    _prepare_cli_inputs,
    _refresh_test_preparation_record,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CODE_MISMATCH = "Prepared code does not match the token-limit code that would run."


@pytest.fixture(autouse=True)
def hermetic_acl(monkeypatch):
    monkeypatch.setattr(experiment, "_verify_windows_prepared_acl", lambda *_args, **_kwargs: None)


def _independent_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


# --- what is hashed -------------------------------------------------------

def test_code_list_covers_every_project_module_on_the_runner_path():
    """A new project import on the runner path must be added to the list."""
    probe = textwrap.dedent('''
        import json, sys
        from pathlib import Path
        sys.path.insert(0, sys.argv[1])
        root = Path(sys.argv[1]).resolve()
        from scripts import run_token_limit_experiment as e
        e._running_code_paths()                       # imports every lazily used module
        import src.llm.analyzer, src.llm.client, src.inference.predictor  # the model and evidence paths
        loaded = set()
        for module in list(sys.modules.values()):
            origin = getattr(module, "__file__", None)
            if origin:
                path = Path(origin).resolve()
                if path.is_relative_to(root) and ".venv" not in path.relative_to(root).parts:
                    loaded.add(path.relative_to(root).as_posix())
        print(json.dumps(sorted(loaded)))
    ''')
    completed = subprocess.run(
        [sys.executable, "-I", "-B", "-c", probe, str(REPO_ROOT)],
        capture_output=True, check=True, timeout=120,
    )
    loaded = set(json.loads(completed.stdout.decode("utf-8").splitlines()[-1]))
    python_files = {name for name in experiment.CODE_INTEGRITY_FILES if name.endswith(".py")}
    assert loaded == python_files
    assert "scripts/prepare_token_limit_inputs.ps1" in experiment.CODE_INTEGRITY_FILES


def test_current_code_hashes_match_an_independent_computation():
    hashes = experiment.current_code_hashes()
    assert set(hashes) == set(experiment.CODE_INTEGRITY_FILES)
    for relative, value in hashes.items():
        assert value == _independent_digest(REPO_ROOT / relative), relative


def test_code_digest_ignores_only_line_endings(tmp_path):
    lf, crlf, changed = tmp_path / "lf.py", tmp_path / "crlf.py", tmp_path / "changed.py"
    lf.write_bytes(b"x = 1\nprint(x)\n")
    crlf.write_bytes(b"x = 1\r\nprint(x)\r\n")
    changed.write_bytes(b"x = 2\nprint(x)\n")
    assert experiment.code_file_digest(lf) == experiment.code_file_digest(crlf)
    assert experiment.code_file_digest(lf) != experiment.code_file_digest(changed)


def test_code_hashes_do_not_depend_on_the_working_directory(tmp_path, monkeypatch):
    expected = experiment.current_code_hashes()
    monkeypatch.chdir(tmp_path)
    assert experiment.current_code_hashes() == expected


def test_oversized_code_file_is_rejected(monkeypatch):
    monkeypatch.setattr(experiment, "CODE_FILE_MAX_BYTES", 16)
    with pytest.raises(ValueError) as error:
        experiment.current_code_hashes()
    assert str(error.value) == "Token-limit code is missing, unreadable or oversized."


def test_module_loaded_from_another_location_is_rejected(tmp_path, monkeypatch):
    shadow = types.ModuleType("src.llm.prompts")
    shadow.__file__ = str(tmp_path / "prompts.py")
    monkeypatch.setitem(sys.modules, "src.llm.prompts", shadow)
    with pytest.raises(ValueError) as error:
        experiment.current_code_hashes()
    assert str(error.value) == "Token-limit code was loaded from an unexpected location."


# --- manifest side ------------------------------------------------------

@pytest.mark.parametrize(("change", "reason"), [
    (lambda h: h.pop("src/llm/prompts.py"), "Preparation code metadata is invalid."),
    (lambda h: h.update({"src/extra.py": "0" * 64}), "Preparation code metadata is invalid."),
    (lambda h: h.update({"src/llm/client.py": "not-a-hash"}), "Preparation code metadata is invalid."),
    (lambda h: h.update({"src/llm/client.py": "0" * 64}), CODE_MISMATCH),
    (lambda h: h.update({"scripts/prepare_token_limit_inputs.ps1": "f" * 64}), CODE_MISMATCH),
], ids=["missing-name", "extra-name", "malformed", "changed-hash", "changed-preparer-hash"])
def test_manifest_code_metadata_must_match_exactly(change, reason):
    recorded = experiment.current_code_hashes()
    change(recorded)
    with pytest.raises(ValueError) as error:
        experiment._verify_code_integrity(recorded)
    assert str(error.value) == reason


@pytest.mark.parametrize("value", [None, [], "0" * 64])
def test_manifest_code_metadata_must_be_a_mapping(value):
    with pytest.raises(ValueError, match="code metadata is invalid"):
        experiment._verify_code_integrity(value)


def test_tampered_manifest_code_hash_is_rejected_before_claim_or_model(tmp_path, monkeypatch):
    # Even a manifest rewritten with a matching READY record (an attacker
    # who can write Restricted) cannot make different code acceptable.
    _evaluation, restricted, inputs, _provenance, block_file = _prepare_cli_inputs(tmp_path)
    _refresh_test_preparation_record(
        restricted, inputs / experiment.PREPARATION_MANIFEST_NAME,
        changes=lambda manifest: manifest["code_sha256"].update({"src/llm/prompts.py": "0" * 64}),
    )
    monkeypatch.setattr(experiment, "_create_analyzer", lambda *_a: pytest.fail("model stage reached"))
    with pytest.raises(ValueError) as error:
        with experiment._verified_preparation(block_file, restricted, mode="run"):
            pytest.fail("gate released")
    assert str(error.value) == CODE_MISMATCH
    with pytest.raises(experiment.TokenLimitExperimentError) as run_error:
        experiment.run_experiment(block_file, restricted / "tampered", restricted_root=restricted)
    assert run_error.value.category == "input_or_validation_failure"
    assert not _consumption_path(restricted).exists()     # the package was not spent


def test_changed_code_blocks_finalize_of_an_earlier_run(tmp_path, monkeypatch):
    _evaluation, restricted, _inputs, _provenance, block_file = _prepare_cli_inputs(tmp_path)
    monkeypatch.setattr(experiment, "load_experiment_inputs", lambda *_a, **_k: ([{
        "block_id": "blk_101", "model_prediction": 1, "anomaly_score": 0.5,
        "ground_truth_label": 1, "log_lines": ["synthetic log evidence"],
    }], {"blk_101": []}))
    monkeypatch.setattr(experiment, "_verify_evidence_without_details", lambda *_args: None)
    from tests.llm.test_token_limit_experiment import _write_staged_outputs
    monkeypatch.setattr(experiment, "_execute_verified", lambda _v, staging, **_k: _write_staged_outputs(staging))
    output = restricted / "earlier-run"
    experiment.run_experiment(block_file, output, restricted_root=restricted)
    real = experiment.current_code_hashes()
    monkeypatch.setattr(experiment, "current_code_hashes", lambda: {**real, "src/llm/analyzer.py": "e" * 64})
    with pytest.raises(ValueError) as error:
        experiment.finalize_existing_outputs(output, block_file, restricted_root=restricted)
    assert (type(error.value.__context__).__name__, str(error.value.__context__)) == ("ValueError", CODE_MISMATCH)


# --- end to end: the runner really runs from a (modified) copy -----------

_CHILD = textwrap.dedent('''
    import json, sys
    from pathlib import Path
    copy_root, restricted, marker = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    sys.path.insert(0, str(copy_root))
    from scripts import run_token_limit_experiment as e
    assert Path(e.__file__).resolve().is_relative_to(copy_root.resolve())
    e._verify_windows_prepared_acl = lambda *a, **k: None
    row = {"block_id": "blk_101", "model_prediction": 1, "anomaly_score": 0.5,
           "ground_truth_label": 1, "log_lines": ["synthetic log evidence"]}
    e.load_experiment_inputs = lambda *a, **k: ([dict(row)], {"blk_101": []})
    e._verify_evidence_without_details = lambda *a: None

    def reached_model_stage(verified, staging, **kwargs):
        marker.write_text("model stage reached", encoding="utf-8")
        summary = {"target_block_ids": ["blk_synthetic"], "target_block_count": 1,
                   "completed_block_count": 1, "attempts_recorded": 2,
                   "attempts_expected": 2, "valid_block_count": 1}
        (staging / "experiment_results.json").write_text(json.dumps([{"block_id": "blk_synthetic"}]), encoding="utf-8")
        (staging / "experiment_results.csv").write_text("block_id\\nsynthetic\\n", encoding="utf-8")
        (staging / "comparison_512_vs_1024.csv").write_text("block_id\\nsynthetic\\n", encoding="utf-8")
        (staging / "experiment_summary.json").write_text(json.dumps(summary), encoding="utf-8")
        (staging / "experiment_report.md").write_text("synthetic\\n", encoding="utf-8")
        return summary

    e._execute_verified = reached_model_stage
    block_file = restricted / "Inputs" / "block_ids.txt"
    try:
        with e._verified_preparation(block_file, restricted, mode="run"):
            gate = "released"
    except Exception as exc:
        gate = f"{type(exc).__name__}: {exc}"
    try:
        e.run_experiment(block_file, restricted / "copy-run", restricted_root=restricted)
        result = "completed"
    except e.TokenLimitExperimentError as exc:
        result = exc.category
    lazy = ("src.llm", "src.llm.client", "src.llm.analyzer", "src.llm.prompts", "src.inference.predictor")
    print(json.dumps({"gate": gate, "result": result, "imported": sorted(m for m in lazy if m in sys.modules)}))
''')


def _copy_repository_code(destination: Path) -> Path:
    for relative in experiment.CODE_INTEGRITY_FILES:
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO_ROOT / relative, target)
    return destination


def _run_copy(tmp_path, copy_root, restricted):
    script = tmp_path / "copy_child.py"
    script.write_text(_CHILD, encoding="utf-8")
    marker = tmp_path / "model-stage.marker"
    completed = subprocess.run(
        [sys.executable, "-I", "-B", str(script), str(copy_root), str(restricted), str(marker)],
        capture_output=True, timeout=180, check=False, cwd=tmp_path,
    )
    assert completed.returncode == 0, completed.stderr.decode("utf-8", errors="replace")
    return json.loads(completed.stdout.decode("utf-8").splitlines()[-1]), marker.exists()


def _crlf_everything(root: Path) -> None:
    for relative in experiment.CODE_INTEGRITY_FILES:
        path = root / relative
        path.write_bytes(path.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))


@pytest.mark.parametrize("variant", ["identical", "crlf-line-endings"])
def test_identical_code_from_another_location_is_not_rejected(tmp_path, variant):
    _evaluation, restricted, *_ = _prepare_cli_inputs(tmp_path / "package")
    copy_root = _copy_repository_code(tmp_path / "another checkout")
    if variant == "crlf-line-endings":
        _crlf_everything(copy_root)
    outcome, reached = _run_copy(tmp_path, copy_root, restricted)
    assert outcome["gate"] == "released" and outcome["result"] == "completed"
    assert outcome["imported"] == ["src.inference.predictor", "src.llm", "src.llm.analyzer", "src.llm.client", "src.llm.prompts"]
    assert reached


@pytest.mark.parametrize(("mutate", "gate_reason"), [
    (lambda root: (root / "src/llm/prompts.py").open("a", encoding="utf-8").write("# changed prompt\n"),
     f"ValueError: {CODE_MISMATCH}"),
    (lambda root: (root / "scripts/run_token_limit_experiment.py").open("a", encoding="utf-8").write("\n# changed runner\n"),
     f"ValueError: {CODE_MISMATCH}"),
    (lambda root: (root / "scripts/prepare_token_limit_inputs.ps1").open("a", encoding="utf-8").write("# changed preparer\n"),
     f"ValueError: {CODE_MISMATCH}"),
    (lambda root: (root / "scripts/prepare_token_limit_inputs.ps1").unlink(),
     "ValueError: Token-limit code is missing, unreadable or oversized."),
    (lambda root: (root / "src/llm/client.py").unlink(),
     "ValueError: Token-limit code could not be loaded for verification."),
    (lambda root: (root / "src/privacy.py").open("a", encoding="utf-8").write("# changed at start-up import\n"),
     f"ValueError: {CODE_MISMATCH}"),
], ids=["prompt-changed", "runner-changed", "preparer-changed", "preparer-missing", "client-missing",
        "startup-import-changed"])
def test_modified_code_cannot_run_with_the_old_manifest(tmp_path, mutate, gate_reason):
    _evaluation, restricted, *_ = _prepare_cli_inputs(tmp_path / "package")
    copy_root = _copy_repository_code(tmp_path / "modified checkout")
    mutate(copy_root)
    outcome, reached = _run_copy(tmp_path, copy_root, restricted)
    assert outcome == {"gate": gate_reason, "result": "input_or_validation_failure", "imported": []}
    assert not reached                                   # fail closed before any model call
    assert not _consumption_path(restricted).exists()    # and before the package is claimed


# --- modified code is never imported before the hashes are compared ------

_SIDE_EFFECT = (
    "\nimport os as _tlx_os\n"
    "open(_tlx_os.path.join(_tlx_os.path.dirname(__file__), 'EXECUTED_' + __name__), 'w').close()\n"
)


@pytest.mark.parametrize("relative", [
    "src/llm/__init__.py", "src/llm/client.py", "src/llm/analyzer.py", "src/llm/prompts.py",
    "src/inference/predictor.py",
])
def test_modified_lazy_module_is_never_executed(tmp_path, relative):
    """Module-level code of a changed, not-yet-loaded module (a stand-in for a
    model call or any other side effect) must not run before the refusal."""
    _evaluation, restricted, *_ = _prepare_cli_inputs(tmp_path / "package")
    copy_root = _copy_repository_code(tmp_path / "modified checkout")
    with (copy_root / relative).open("a", encoding="utf-8") as stream:
        stream.write(_SIDE_EFFECT)
    outcome, reached = _run_copy(tmp_path, copy_root, restricted)
    assert outcome == {"gate": f"ValueError: {CODE_MISMATCH}", "result": "input_or_validation_failure", "imported": []}
    assert not reached
    assert not list(copy_root.rglob("EXECUTED_*"))
    assert not _consumption_path(restricted).exists()


def test_unloaded_module_is_located_without_being_imported(monkeypatch):
    for name in ("src.llm.prompts",):
        monkeypatch.delitem(sys.modules, name, raising=False)
    origin = experiment._module_origin_without_import("src.llm.prompts")
    assert Path(origin).resolve() == (REPO_ROOT / "src/llm/prompts.py").resolve()
    assert "src.llm.prompts" not in sys.modules


def test_shadow_package_on_the_search_path_is_rejected_without_running(tmp_path, monkeypatch):
    shadow = tmp_path / "shadow"
    (shadow / "llm").mkdir(parents=True)
    marker = tmp_path / "shadow-ran"
    for name in ("__init__.py", "prompts.py"):
        (shadow / "llm" / name).write_text(f"open({str(marker)!r}, 'w').close()\n", encoding="utf-8")
    for name in [m for m in sys.modules if m == "src.llm" or m.startswith("src.llm.")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(sys.modules["src"], "__path__", [str(shadow), *sys.modules["src"].__path__])
    with pytest.raises(ValueError) as error:
        experiment.current_code_hashes()
    assert str(error.value) == "Token-limit code was loaded from an unexpected location."
    assert not marker.exists()


def test_import_resolving_elsewhere_after_verification_is_rejected(monkeypatch, tmp_path):
    """A different finder at import time is caught by the post-import location check."""
    real_import = experiment.importlib.import_module

    def redirected(name, *args):
        module = real_import(name, *args)
        if name == "src.llm.client":
            fake = types.ModuleType(name)
            fake.__file__ = str(tmp_path / "client.py")
            return fake
        return module

    monkeypatch.setattr(experiment.importlib, "import_module", redirected)
    with pytest.raises(ValueError) as error:
        experiment._load_verified_code()
    assert str(error.value) == "Token-limit code was loaded from an unexpected location."


# --- the list covers every project import, including function-level ones --

def _project_imports(relative: str) -> set[str]:
    tree = ast.parse((REPO_ROOT / relative).read_text(encoding="utf-8"))
    names = set()
    for node in ast.walk(tree):                     # every depth: module level and inside functions
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module)
            names.update(f"{node.module}.{alias.name}" for alias in node.names)
    return {name for name in names if name.split(".")[0] in {"src", "scripts"}}


def _module_file(name: str) -> str | None:
    base = REPO_ROOT.joinpath(*name.split("."))
    if base.with_suffix(".py").is_file():
        return base.with_suffix(".py").relative_to(REPO_ROOT).as_posix()
    if (base / "__init__.py").is_file():
        return (base / "__init__.py").relative_to(REPO_ROOT).as_posix()
    return None                                      # a name imported from a module, not a module


def _package_inits(relative: str) -> set[str]:
    parts = relative.split("/")[:-1]
    return {
        "/".join(parts[:i]) + "/__init__.py" for i in range(1, len(parts) + 1)
        if (REPO_ROOT / "/".join(parts[:i]) / "__init__.py").is_file()
    }


def test_every_project_import_on_the_code_path_is_listed():
    listed = set(experiment.CODE_INTEGRITY_FILES)
    required = set()
    for relative in (name for name in listed if name.endswith(".py")):
        for name in _project_imports(relative):
            target = _module_file(name)
            if target is not None:
                required |= {target, *_package_inits(target)}
    assert required - listed == set()


def test_scanner_finds_a_function_level_import(tmp_path, monkeypatch):
    """A new import added inside a function would be found by the scan above."""
    module = tmp_path / "scripts" / "probe.py"
    module.parent.mkdir()
    module.write_text("def later():\n    from src.models.baseline import x\n", encoding="utf-8")
    monkeypatch.setattr(sys.modules[__name__], "REPO_ROOT", tmp_path)
    assert _project_imports("scripts/probe.py") == {"src.models.baseline", "src.models.baseline.x"}


# --- preparer and runner compute the same hashes -------------------------

def test_preparer_records_hashes_with_the_runner_function():
    validator = (REPO_ROOT / "scripts" / "prepare_token_limit_inputs.ps1").read_text(encoding="utf-8-sig")
    assert validator.count("from scripts.run_token_limit_experiment import current_code_hashes") == 1
    assert validator.count("code_hashes = current_code_hashes()") == 1
    assert "code_paths" not in validator


def test_preparer_process_hashes_equal_runner_hashes(tmp_path):
    """The validator's exact steps under python -I -B, in another working directory."""
    probe = textwrap.dedent("""
        import json, pathlib, sys
        repo = pathlib.Path(sys.argv[1]).resolve(strict=True)
        sys.path.insert(0, str(repo))
        from scripts.run_token_limit_experiment import current_code_hashes
        hashes = current_code_hashes()
        lazy = [m for m in ("src.llm", "src.llm.client", "src.llm.analyzer") if m in sys.modules]
        print(json.dumps({"hashes": hashes, "imported": lazy}))
    """)
    completed = subprocess.run(
        [sys.executable, "-I", "-B", "-c", probe, str(REPO_ROOT)],
        capture_output=True, check=True, timeout=120, cwd=tmp_path,
    )
    result = json.loads(completed.stdout.decode("utf-8").splitlines()[-1])
    assert result["hashes"] == experiment.current_code_hashes()
    assert result["imported"] == []                 # hashing alone imports nothing
