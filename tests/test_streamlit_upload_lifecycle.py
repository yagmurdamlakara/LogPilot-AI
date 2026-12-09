from __future__ import annotations

import hashlib
from io import BytesIO
from pathlib import Path

import pytest

from src.app.streamlit_app import decoded_lines, staged_upload
from src.app import streamlit_app
from src.llm.client import OllamaHTTPError
from src.privacy import EvidenceRedactor, RedactedBlockEvidence


class FakeUploadedFile(BytesIO):
    def __init__(
        self, content: bytes, name: str = "fixture.log", file_id: str = "upload-1"
    ) -> None:
        super().__init__(content)
        self.name = name
        self.file_id = file_id
        self.size = len(content)
        self.read_sizes: list[int] = []

    def read(self, size: int = -1) -> bytes:
        self.read_sizes.append(size)
        return super().read(size)


def use_temporary_directory(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import tempfile

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))


def test_staged_upload_copies_file_and_cleans_up_after_success(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    use_temporary_directory(monkeypatch, tmp_path)
    uploaded = FakeUploadedFile(b"alpha\nbeta\n")

    with staged_upload(uploaded, chunk_size=4) as staged_path:
        assert staged_path.parent == tmp_path
        assert staged_path.suffix == ".log"
        assert staged_path.read_bytes() == b"alpha\nbeta\n"

    assert not staged_path.exists()
    assert uploaded.tell() == 0


def test_staged_upload_cleans_up_when_consumer_raises(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    use_temporary_directory(monkeypatch, tmp_path)
    uploaded = FakeUploadedFile(b"alpha\n")
    staged_path: Path | None = None

    with pytest.raises(RuntimeError, match="consumer failed"):
        with staged_upload(uploaded) as path:
            staged_path = path
            assert path.exists()
            raise RuntimeError("consumer failed")

    assert staged_path is not None
    assert not staged_path.exists()
    assert uploaded.tell() == 0


def test_staged_upload_handles_empty_file_and_cleans_up(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    use_temporary_directory(monkeypatch, tmp_path)
    uploaded = FakeUploadedFile(b"")

    with staged_upload(uploaded) as staged_path:
        assert staged_path.is_file()
        assert staged_path.read_bytes() == b""

    assert not staged_path.exists()


def test_staged_upload_reads_across_chunk_boundaries(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    use_temporary_directory(monkeypatch, tmp_path)
    content = b"0123456789abcdef"
    uploaded = FakeUploadedFile(content)

    with staged_upload(uploaded, chunk_size=5) as staged_path:
        assert staged_path.read_bytes() == content

    assert uploaded.read_sizes == [5, 5, 5, 5, 5]
    assert not staged_path.exists()


def test_decoded_lines_reads_each_line_and_counts_correctly(tmp_path: Path) -> None:
    log_path = tmp_path / "fixture.log"
    log_path.write_bytes(b"first\nsecond\nthird\n")

    lines = list(decoded_lines(log_path))

    assert lines == ["first\n", "second\n", "third\n"]
    assert len(lines) == 3


def test_redacted_evidence_is_cached_and_raw_lines_are_not_retained(monkeypatch, tmp_path):
    use_temporary_directory(monkeypatch, tmp_path)

    class Session(dict):
        pass

    class Predictor:
        calls = 0

        def extract_block_evidence(self, path, block_ids, *, max_lines_per_block):
            self.calls += 1
            assert max_lines_per_block == 100
            return {next(iter(block_ids)): ["blk_demo connected to 10.20.30.40"]}

    session = Session()
    monkeypatch.setattr(streamlit_app.st, "session_state", session)
    predictor = Predictor()
    upload = FakeUploadedFile(b"fixture\n")
    upload_sha256 = streamlit_app.uploaded_file_sha256(upload)
    first = streamlit_app._load_redacted_evidence(
        predictor, upload, "blk_demo", upload_sha256=upload_sha256, selection_index=0
    )
    second = streamlit_app._load_redacted_evidence(
        predictor, upload, "blk_demo", upload_sha256=upload_sha256, selection_index=0
    )

    assert first is second
    assert isinstance(first, RedactedBlockEvidence)
    assert predictor.calls == 1
    assert "blk_demo" not in repr(session["logpilot_evidence_cache"])
    assert "10.20.30.40" not in repr(session["logpilot_evidence_cache"])
    assert "source_id" not in session["logpilot_evidence_cache"]
    assert "IP_001" in first.lines[0]


def test_same_name_different_content_invalidates_old_evidence(monkeypatch, tmp_path):
    use_temporary_directory(monkeypatch, tmp_path)
    session = {}
    monkeypatch.setattr(streamlit_app.st, "session_state", session)

    class Predictor:
        calls = 0

        def extract_block_evidence(self, path, block_ids, *, max_lines_per_block):
            self.calls += 1
            source_id = next(iter(block_ids))
            return {source_id: [source_id + " event.example"]}

    predictor = Predictor()
    first_upload = FakeUploadedFile(b"first content\n", name="HDFS.log", file_id="file-a")
    second_upload = FakeUploadedFile(b"other content\n", name="HDFS.log", file_id="file-b")
    first_sha = streamlit_app.uploaded_file_sha256(first_upload)
    session["logpilot_analysis_sha256"] = first_sha
    first = streamlit_app._load_redacted_evidence(
        predictor, first_upload, "blk_one", upload_sha256=first_sha, selection_index=0
    )

    second_sha = streamlit_app.uploaded_file_sha256(second_upload)
    assert first_sha != second_sha
    streamlit_app._invalidate_for_upload(second_sha)
    assert "logpilot_evidence_cache" not in session
    assert "logpilot_analysis_sha256" not in session

    second = streamlit_app._load_redacted_evidence(
        predictor, second_upload, "blk_two", upload_sha256=second_sha, selection_index=0
    )
    assert first is not second
    assert predictor.calls == 2
    assert session["logpilot_evidence_cache"]["upload_sha256"] == second_sha
    assert "blk_two" not in repr(session["logpilot_evidence_cache"])


def test_different_name_same_content_uses_same_content_identity(monkeypatch, tmp_path):
    use_temporary_directory(monkeypatch, tmp_path)
    session = {}
    monkeypatch.setattr(streamlit_app.st, "session_state", session)

    class Predictor:
        calls = 0

        def extract_block_evidence(self, path, block_ids, *, max_lines_per_block):
            self.calls += 1
            source_id = next(iter(block_ids))
            return {source_id: [source_id + " event.example"]}

    predictor = Predictor()
    first_upload = FakeUploadedFile(b"same content\n", name="HDFS.log", file_id="file-c")
    second_upload = FakeUploadedFile(b"same content\n", name="copy.log", file_id="file-d")
    first_sha = streamlit_app.uploaded_file_sha256(first_upload)
    session["logpilot_analysis_sha256"] = first_sha
    first = streamlit_app._load_redacted_evidence(
        predictor, first_upload, "blk_same", upload_sha256=first_sha, selection_index=0
    )

    second_sha = streamlit_app.uploaded_file_sha256(second_upload)
    assert second_sha == first_sha
    streamlit_app._invalidate_for_upload(second_sha)
    second = streamlit_app._load_redacted_evidence(
        predictor, second_upload, "blk_same", upload_sha256=second_sha, selection_index=0
    )
    assert second is first
    assert predictor.calls == 1


def test_same_upload_object_reuses_fingerprint_without_rehashing(monkeypatch):
    session = {}
    monkeypatch.setattr(streamlit_app.st, "session_state", session)
    upload = FakeUploadedFile(b"large-ish content", file_id="stable-file-id")
    expected = streamlit_app.uploaded_file_sha256(upload, chunk_size=4)
    reads_after_first_hash = len(upload.read_sizes)
    again = streamlit_app.uploaded_file_sha256(upload, chunk_size=4)
    assert again == expected
    assert len(upload.read_sizes) == reads_after_first_hash
    assert upload.tell() == 0


def test_streamlit_recreated_wrapper_reuses_same_immutable_upload_record(monkeypatch):
    from streamlit.proto.Common_pb2 import FileURLs
    from streamlit.runtime.uploaded_file_manager import UploadedFile, UploadedFileRec

    session = {}
    monkeypatch.setattr(streamlit_app.st, "session_state", session)

    class CountingUploadedFile(UploadedFile):
        def __init__(self, record, file_urls):
            super().__init__(record, file_urls)
            self.read_sizes = []

        def read(self, size: int = -1) -> bytes:
            self.read_sizes.append(size)
            return super().read(size)

    record = UploadedFileRec(
        file_id="streamlit-record",
        name="HDFS.log",
        type="text/plain",
        data=b"immutable manager record",
    )
    first_upload = CountingUploadedFile(record, FileURLs())
    second_upload = CountingUploadedFile(record, FileURLs())
    assert first_upload is not second_upload

    first = streamlit_app.uploaded_file_sha256(first_upload, chunk_size=5)
    second = streamlit_app.uploaded_file_sha256(second_upload, chunk_size=5)

    assert first == hashlib.sha256(record.data).hexdigest()
    assert second == first
    assert first_upload.read_sizes
    assert second_upload.read_sizes == []
    assert second_upload.tell() == 0


def test_same_file_id_and_size_with_different_bytes_recomputes_fingerprint(monkeypatch):
    session = {}
    monkeypatch.setattr(streamlit_app.st, "session_state", session)
    first_upload = FakeUploadedFile(b"first content", name="HDFS.log", file_id="reused-id")
    second_upload = FakeUploadedFile(b"other content", name="HDFS.log", file_id="reused-id")
    assert first_upload.size == second_upload.size

    first = streamlit_app.uploaded_file_sha256(first_upload, chunk_size=4)
    second = streamlit_app.uploaded_file_sha256(second_upload, chunk_size=4)

    assert first == hashlib.sha256(b"first content").hexdigest()
    assert second == hashlib.sha256(b"other content").hexdigest()
    assert first != second
    assert second_upload.read_sizes


def test_mutating_same_upload_object_invalidates_fingerprint(monkeypatch):
    session = {}
    monkeypatch.setattr(streamlit_app.st, "session_state", session)
    upload = FakeUploadedFile(b"first content", file_id="mutable-id")

    first = streamlit_app.uploaded_file_sha256(upload, chunk_size=4)
    upload.seek(0)
    upload.write(b"other content")
    assert upload.size == len(b"other content")
    second = streamlit_app.uploaded_file_sha256(upload, chunk_size=4)

    assert second == hashlib.sha256(b"other content").hexdigest()
    assert first != second
    assert upload.tell() == 0


def test_upload_without_file_id_is_fingerprinted_and_cached_by_buffer_identity(monkeypatch):
    session = {}
    monkeypatch.setattr(streamlit_app.st, "session_state", session)
    upload = FakeUploadedFile(b"without id")
    del upload.file_id

    first = streamlit_app.uploaded_file_sha256(upload, chunk_size=3)
    reads_after_first_hash = len(upload.read_sizes)
    second = streamlit_app.uploaded_file_sha256(upload, chunk_size=3)

    assert first == hashlib.sha256(b"without id").hexdigest()
    assert second == first
    assert len(upload.read_sizes) == reads_after_first_hash
    assert upload.tell() == 0


def test_fingerprint_read_exception_rewinds_upload_cursor(monkeypatch):
    session = {}
    monkeypatch.setattr(streamlit_app.st, "session_state", session)

    class FailingUpload(FakeUploadedFile):
        def read(self, size: int = -1) -> bytes:
            raise OSError("synthetic read failure")

    upload = FailingUpload(b"some bytes")
    upload.seek(4)
    with pytest.raises(OSError, match="synthetic read failure"):
        streamlit_app.uploaded_file_sha256(upload, chunk_size=2)
    assert upload.tell() == 0


def test_large_upload_fingerprint_is_chunked_and_staging_still_cleans_up(
    monkeypatch, tmp_path
):
    use_temporary_directory(monkeypatch, tmp_path)
    monkeypatch.setattr(streamlit_app.st, "session_state", {})
    content = b"0123456789abcdef" * 100_000
    upload = FakeUploadedFile(content, file_id="large-upload")
    chunk_size = 64 * 1024

    fingerprint = streamlit_app.uploaded_file_sha256(upload, chunk_size=chunk_size)
    staged_path = None
    with staged_upload(upload, chunk_size=chunk_size) as staged_path:
        assert staged_path.stat().st_size == len(content)
    assert fingerprint == hashlib.sha256(content).hexdigest()
    assert upload.tell() == 0
    assert upload.read_sizes
    assert all(size == chunk_size for size in upload.read_sizes)
    assert staged_path is not None and not staged_path.exists()


def test_upload_change_clears_old_selection_and_explanation(monkeypatch):
    session = {
        "logpilot_analysis_sha256": "old-fingerprint",
        "logpilot_evidence_cache": {"upload_sha256": "old-fingerprint", "items": {0: object()}},
        "logpilot_explanation": {"upload_sha256": "old-fingerprint", "selection_index": 0},
        "logpilot_evidence_selection": 0,
        "logpilot_explanation_selection": 0,
    }
    monkeypatch.setattr(streamlit_app.st, "session_state", session)
    streamlit_app._invalidate_for_upload("new-fingerprint")
    assert not any(key in session for key in streamlit_app._ANALYSIS_STATE_KEYS)


def test_model_explanation_is_redacted_before_it_can_be_saved(monkeypatch):
    session = {}
    monkeypatch.setattr(streamlit_app.st, "session_state", session)
    source_id = "blk_123456"
    redactor = EvidenceRedactor()
    evidence = redactor.redact_batch(
        {source_id: ["blk_123456 contacted 10.23.45.67 at node.example /var/log/app"]},
        source_order=(source_id,),
    )[0]
    raw = {
        "summary": "blk_123456 contacted 10.23.45.67 and 10.23.45.68 at node.example and new-node.example /var/log/app",
        "evidence": [1],
        "possible_causes": ["Check node.example and new-node.example for errors"],
        "recommendations": ["Inspect /var/log/app"],
        "limitations": [],
        "confidence": "orta",
        "model_confidence": "orta",
    }

    safe = streamlit_app._redact_model_explanation(redactor, raw)
    session["logpilot_explanation"] = {"result": safe}
    rendered = session["logpilot_explanation"]["result"]

    assert rendered is safe
    assert safe["evidence"] == [1]
    assert safe["confidence"] == safe["model_confidence"] == "orta"
    assert "blk_123456" not in repr(safe)
    assert "10.23.45.67" not in repr(safe)
    assert "node.example" not in repr(safe)
    assert "/var/log/app" not in repr(safe)
    assert evidence.public_block_id in safe["summary"]
    assert "IP_001" in evidence.lines[0] and "IP_001" in safe["summary"]
    assert "IP_002" in safe["summary"]
    assert "IDENTIFIER_001" in evidence.lines[0]
    assert "IDENTIFIER_001" in safe["summary"]
    assert "IDENTIFIER_002" in safe["summary"]


def test_model_explanation_redaction_fails_closed_for_unsupported_sensitive_text(monkeypatch):
    session = {}
    monkeypatch.setattr(streamlit_app.st, "session_state", session)
    source_id = "blk_987654"
    redactor = EvidenceRedactor()
    redactor.redact_batch(
        {source_id: ["synthetic safe evidence"]}, source_order=(source_id,)
    )
    with pytest.raises(ValueError, match="outside the configured redactor coverage"):
        streamlit_app._redact_model_explanation(
            redactor,
            {"summary": "credential password=private-value", "evidence": []},
        )
    assert "logpilot_explanation" not in session


def test_explanation_redaction_rebuilds_alias_scope_without_caching_redactor(monkeypatch, tmp_path):
    use_temporary_directory(monkeypatch, tmp_path)
    session = {}
    monkeypatch.setattr(streamlit_app.st, "session_state", session)

    class Predictor:
        calls = 0

        def extract_block_evidence(self, path, block_ids, *, max_lines_per_block):
            self.calls += 1
            source_id = next(iter(block_ids))
            return {source_id: [source_id + " reached 10.30.40.50 node.synthetic.example"]}

    upload = FakeUploadedFile(b"synthetic source")
    upload_sha = streamlit_app.uploaded_file_sha256(upload)
    predictor = Predictor()
    cached = streamlit_app._load_redacted_evidence(
        predictor, upload, "blk_654321", upload_sha256=upload_sha, selection_index=0
    )
    redactor = EvidenceRedactor()
    explanation_evidence = streamlit_app._load_redacted_evidence(
        predictor, upload, "blk_654321", upload_sha256=upload_sha,
        selection_index=0, redactor=redactor,
    )
    safe_explanation = streamlit_app._redact_model_explanation(
        redactor,
        {"summary": "blk_654321 reached 10.30.40.50 node.synthetic.example"},
    )

    assert predictor.calls == 2
    assert cached is explanation_evidence
    assert session["logpilot_evidence_cache"]["items"][0] is explanation_evidence
    assert explanation_evidence.public_block_id in safe_explanation["summary"]
    assert "IP_001" in explanation_evidence.lines[0]
    assert "IP_001" in safe_explanation["summary"]
    assert "IDENTIFIER_001" in explanation_evidence.lines[0]
    assert "IDENTIFIER_001" in safe_explanation["summary"]
    assert "redactor" not in repr(session)
    cache_repr = repr(session["logpilot_evidence_cache"])
    assert "blk_654321" not in cache_repr
    assert "10.30.40.50" not in cache_repr
    assert "node.synthetic.example" not in cache_repr


def test_failed_analysis_clears_state_and_releases_content_reference(monkeypatch):
    session = {"logpilot_predictions": object(), "logpilot_stats": object()}
    monkeypatch.setattr(streamlit_app.st, "session_state", session)
    upload = FakeUploadedFile(b"content to release")
    streamlit_app.uploaded_file_sha256(upload)
    assert session["logpilot_upload_fingerprint"]["content_ref"] is upload.getvalue()
    streamlit_app._clear_failed_analysis_state()
    assert not any(key in session for key in streamlit_app._ANALYSIS_STATE_KEYS)
    assert "logpilot_upload_fingerprint" not in session


def test_legacy_filename_and_raw_id_widget_state_is_cleared(monkeypatch):
    session = {
        "logpilot_filename": "HDFS.log",
        "logpilot_evidence": {"block_id": "raw-id", "lines": ["raw line"]},
        "logpilot_selected_block": "raw-id",
    }
    monkeypatch.setattr(streamlit_app.st, "session_state", session)
    streamlit_app._invalidate_for_upload("current-fingerprint")
    assert not any(key in session for key in streamlit_app._ANALYSIS_STATE_KEYS)


def test_evidence_ui_and_analyzer_can_share_the_same_cached_object(monkeypatch, tmp_path):
    use_temporary_directory(monkeypatch, tmp_path)
    session = {}
    monkeypatch.setattr(streamlit_app.st, "session_state", session)

    class Predictor:
        calls = 0

        def extract_block_evidence(self, path, block_ids, *, max_lines_per_block):
            self.calls += 1
            block_id = next(iter(block_ids))
            return {block_id: [block_id + " shared.example"]}

    class Analyzer:
        evidence = None

        def explain_redacted_block(self, *, evidence, prediction, anomaly_score):
            self.evidence = evidence
            return {"block_id": evidence.public_block_id}

    upload = FakeUploadedFile(b"fixture\n")
    upload_sha = streamlit_app.uploaded_file_sha256(upload)
    predictor = Predictor()
    safe = streamlit_app._load_redacted_evidence(
        predictor, upload, "blk_shared", upload_sha256=upload_sha, selection_index=3
    )
    evidence_ui_value = streamlit_app._cached_redacted_evidence(upload_sha, 3)
    analyzer = Analyzer()
    analyzer.explain_redacted_block(evidence=safe, prediction=1, anomaly_score=0.9)
    assert evidence_ui_value is safe
    assert analyzer.evidence is safe
    assert predictor.calls == 1
    cache = session["logpilot_evidence_cache"]
    assert "source_id" not in cache and "filename" not in cache


def test_redactor_failure_does_not_leave_raw_evidence_in_session(monkeypatch, tmp_path):
    use_temporary_directory(monkeypatch, tmp_path)
    session = {}
    monkeypatch.setattr(streamlit_app.st, "session_state", session)

    class Predictor:
        def extract_block_evidence(self, path, block_ids, *, max_lines_per_block):
            return {next(iter(block_ids)): ["sensitive raw line"]}

    def fail_closed(*_args, **_kwargs):
        raise RuntimeError("redaction failed")

    upload = FakeUploadedFile(b"raw\n")
    upload_sha = streamlit_app.uploaded_file_sha256(upload)
    old_evidence = EvidenceRedactor().redact_batch(
        {"blk_old": ["old safe line"]}, source_order=("blk_old",)
    )[0]
    monkeypatch.setattr(streamlit_app.EvidenceRedactor, "redact_batch", fail_closed)
    session["logpilot_evidence_cache"] = {
        "upload_sha256": upload_sha,
        "items": {0: old_evidence},
    }
    with pytest.raises(RuntimeError, match="redaction failed"):
        streamlit_app._load_redacted_evidence(
            Predictor(), upload, "blk_fail", upload_sha256=upload_sha, selection_index=1
        )
    assert streamlit_app._cached_redacted_evidence(upload_sha, 1) is None
    assert 0 in session["logpilot_evidence_cache"]["items"]


def test_streamlit_http_error_message_does_not_render_response_body(monkeypatch):
    messages = []
    monkeypatch.setattr(streamlit_app.st, "error", messages.append)
    secret_body = "server echoed a private prompt and raw log"
    error = OllamaHTTPError(
        "Ollama HTTP hatası (500). Yanıt içeriği gizlendi.",
        http_status=500,
        original_error=secret_body,
    )

    streamlit_app._show_safe_ollama_error(error)

    assert len(messages) == 1
    assert "Yerel LLM servisi" in messages[0]
    assert "500" not in messages[0]
    assert secret_body not in messages[0]


def test_model_and_prediction_error_helpers_hide_exception_details(monkeypatch):
    messages = []
    monkeypatch.setattr(streamlit_app.st, "error", messages.append)
    secret = "C:/private/model/path and echoed log content"

    streamlit_app._show_safe_model_load_error(RuntimeError(secret))
    streamlit_app._show_safe_prediction_error(RuntimeError(secret))

    assert len(messages) == 2
    assert all(secret not in message for message in messages)
    assert "Model paketi yüklenemedi" in messages[0]
    assert "Log analizi tamamlanamadı" in messages[1]
