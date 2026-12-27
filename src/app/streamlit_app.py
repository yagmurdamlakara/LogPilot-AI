"""Streamlit dashboard for HDFS block-level anomaly detection."""
from __future__ import annotations

import base64
import sys
import hashlib
import html
import io
import re
import tempfile
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import altair as alt
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw

from src.inference.predictor import LogPilotPredictor
from src.llm.analyzer import HDFSLogAnalyzer
from src.llm.client import OllamaError
from src.privacy import EvidenceRedactor, RedactedBlockEvidence

# The model bundle is unpickled by joblib, which can execute code. Its location is
# therefore fixed here and must never come from the browser (or any other request).
DEFAULT_ARTIFACTS = ROOT / "model_artifacts" / "seed_11"
UPLOAD_FINGERPRINT_CHUNK_SIZE = 8 * 1024 * 1024
# Evidence needs another pass over the file. Small files load it on selection;
# larger ones wait for an explicit click.
AUTO_EVIDENCE_MAX_BYTES = 50 * 1024 * 1024
SEARCH_MIN_ROWS = 10
VIEWS = ("Anomaliler", "Genel bakış")
VIEW_ICONS = {VIEWS[0]: ":material/warning:", VIEWS[1]: ":material/monitoring:"}
NORMAL_COLOR = "#7C8AFF"
ANOMALY_COLOR = "#FF7A72"
CONFIDENCE_LABELS = {"düşük": "Düşük", "orta": "Orta", "yüksek": "Yüksek"}
_WARNING_LEVEL = re.compile(r"\b(?:WARN|ERROR|FATAL)\b")

_ANALYSIS_STATE_KEYS = (
    "logpilot_selected",
    "logpilot_predictions",
    "logpilot_stats",
    "logpilot_analysis_sha256",
    "logpilot_evidence_cache",
    "logpilot_explanation",
    "logpilot_evidence_selection",
    "logpilot_explanation_selection",
    # Remove legacy raw-ID widget/cache fields when clearing an older session.
    "logpilot_filename",
    "logpilot_evidence",
    "logpilot_selected_block",
    "logpilot_explanation_block",
)


@st.cache_resource(show_spinner="LogPilot modeli yükleniyor...")
def load_predictor() -> LogPilotPredictor:
    return LogPilotPredictor(DEFAULT_ARTIFACTS)


@st.cache_resource(show_spinner="Yerel LLM analizcisi hazırlanıyor...")
def load_analyzer() -> HDFSLogAnalyzer:
    return HDFSLogAnalyzer()


def decoded_lines(log_path: Path):
    """Yield UTF-8 log lines from a disk-backed upload in bounded memory."""
    with log_path.open("rb") as source:
        for raw_line in source:
            yield raw_line.decode("utf-8", errors="replace")


def _clear_analysis_state() -> None:
    for key in _ANALYSIS_STATE_KEYS:
        st.session_state.pop(key, None)


def _clear_upload_fingerprint() -> None:
    st.session_state.pop("logpilot_upload_fingerprint", None)


def _clear_failed_analysis_state() -> None:
    _clear_analysis_state()
    _clear_upload_fingerprint()


def uploaded_file_sha256(
    uploaded_file,
    *,
    chunk_size: int = UPLOAD_FINGERPRINT_CHUNK_SIZE,
) -> str:
    """Fingerprint upload bytes; reuse only when the immutable byte buffer is identical.

    Streamlit reconstructs its ``UploadedFile`` wrapper on each rerun. On CPython,
    ``BytesIO.getvalue()`` exposes the same immutable bytes object until the buffer
    changes (Streamlit documents this as its copy-on-write behavior). Keeping that
    object reference avoids both ``id()`` reuse and an additional content copy.
    Other file-like implementations are always hashed instead of relying on that
    implementation detail.
    """
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    file_id = getattr(uploaded_file, "file_id", None)
    size = getattr(uploaded_file, "size", None)
    content_ref = None
    if sys.implementation.name == "cpython" and isinstance(uploaded_file, io.BytesIO):
        value = uploaded_file.getvalue()
        if isinstance(value, bytes):
            content_ref = value
    cached = st.session_state.get("logpilot_upload_fingerprint")
    if (
        isinstance(cached, dict)
        and cached.get("file_id") == file_id
        and cached.get("size") == size
        and content_ref is not None
        and cached.get("content_ref") is content_ref
        and isinstance(cached.get("sha256"), str)
    ):
        uploaded_file.seek(0)
        return cached["sha256"]

    digest = hashlib.sha256()
    bytes_read = 0
    try:
        uploaded_file.seek(0)
        while True:
            chunk = uploaded_file.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
            bytes_read += len(chunk)
    finally:
        uploaded_file.seek(0)
    if size is not None and bytes_read != size:
        raise OSError("Uploaded content size changed during fingerprinting")
    fingerprint = digest.hexdigest()
    st.session_state["logpilot_upload_fingerprint"] = {
        "file_id": file_id,
        "size": size if size is not None else bytes_read,
        "sha256": fingerprint,
        # A strong reference prevents Python object-ID reuse. It is the same
        # immutable buffer already owned by BytesIO, not a copied upload payload.
        "content_ref": content_ref,
    }
    return fingerprint


def _invalidate_for_upload(upload_sha256: str) -> None:
    analyzed_sha256 = st.session_state.get("logpilot_analysis_sha256")
    evidence_cache = st.session_state.get("logpilot_evidence_cache")
    evidence_sha256 = evidence_cache.get("upload_sha256") if isinstance(evidence_cache, dict) else None
    explanation = st.session_state.get("logpilot_explanation")
    explanation_sha256 = explanation.get("upload_sha256") if isinstance(explanation, dict) else None
    legacy_keys = (
        "logpilot_filename",
        "logpilot_evidence",
        "logpilot_selected_block",
        "logpilot_explanation_block",
    )
    if (
        any(key in st.session_state for key in legacy_keys)
        or (analyzed_sha256 is None and "logpilot_predictions" in st.session_state)
        or (analyzed_sha256 is not None and analyzed_sha256 != upload_sha256)
        or (evidence_sha256 is not None and evidence_sha256 != upload_sha256)
        or (explanation_sha256 is not None and explanation_sha256 != upload_sha256)
    ):
        _clear_analysis_state()


def _cached_redacted_evidence(
    upload_sha256: str, selection_index: int
) -> RedactedBlockEvidence | None:
    cache = st.session_state.get("logpilot_evidence_cache")
    if not isinstance(cache, dict) or cache.get("upload_sha256") != upload_sha256:
        return None
    items = cache.get("items")
    if not isinstance(items, dict):
        return None
    evidence = items.get(selection_index)
    return evidence if isinstance(evidence, RedactedBlockEvidence) else None


def _drop_cached_evidence(upload_sha256: str, selection_index: int) -> None:
    cache = st.session_state.get("logpilot_evidence_cache")
    if isinstance(cache, dict) and cache.get("upload_sha256") == upload_sha256:
        items = cache.get("items")
        if isinstance(items, dict):
            items.pop(selection_index, None)
            if not items:
                st.session_state.pop("logpilot_evidence_cache", None)
    explanation = st.session_state.get("logpilot_explanation")
    if (
        isinstance(explanation, dict)
        and explanation.get("upload_sha256") == upload_sha256
        and explanation.get("selection_index") == selection_index
    ):
        st.session_state.pop("logpilot_explanation", None)


def _load_redacted_evidence(
    predictor,
    uploaded_file,
    block_id: str,
    *,
    upload_sha256: str,
    selection_index: int,
    redactor: EvidenceRedactor | None = None,
) -> RedactedBlockEvidence:
    """Extract transiently; cache safe evidence, never its raw alias scope.

    Supplying a redactor intentionally bypasses the evidence-only cache so a
    caller can keep that redactor's alias scope for subsequent output redaction.
    """
    if isinstance(selection_index, bool) or not isinstance(selection_index, int) or selection_index < 0:
        raise ValueError("selection_index must be a nonnegative integer")
    cached = _cached_redacted_evidence(upload_sha256, selection_index)
    if cached is not None and redactor is None:
        return cached
    existing = st.session_state.get("logpilot_evidence_cache")
    if not isinstance(existing, dict) or existing.get("upload_sha256") != upload_sha256:
        st.session_state.pop("logpilot_evidence_cache", None)
        st.session_state.pop("logpilot_explanation", None)
    with staged_upload(uploaded_file) as log_path:
        raw = predictor.extract_block_evidence(log_path, {block_id}, max_lines_per_block=100)
    lines = raw.get(block_id, [])
    if not lines:
        raise ValueError("No evidence lines were found")
    owns_redactor = redactor is None
    redactor = redactor or EvidenceRedactor()
    try:
        evidence = redactor.redact_batch(
            {block_id: lines}, source_order=(block_id,)
        )[0]
        if (
            not owns_redactor
            and cached is not None
            and cached.public_block_id == evidence.public_block_id
            and cached.lines == evidence.lines
        ):
            # Keep the cached object shared with the evidence pane and Analyzer;
            # the local redactor still owns the freshly reconstructed alias scope.
            evidence = cached
        cache = st.session_state.get("logpilot_evidence_cache")
        if not isinstance(cache, dict) or cache.get("upload_sha256") != upload_sha256:
            cache = {"upload_sha256": upload_sha256, "items": {}}
            st.session_state["logpilot_evidence_cache"] = cache
        cache["items"][selection_index] = evidence
        return evidence
    finally:
        if owns_redactor:
            redactor.clear()


def _show_safe_ollama_error(_error: OllamaError) -> None:
    """Show a useful generic message without rendering server response details."""
    st.error("Yerel LLM servisi isteği tamamlayamadı. Servis durumunu kontrol edip tekrar deneyin.")


def _show_safe_model_load_error(error: Exception) -> None:
    st.error(f"Model paketi yüklenemedi ({type(error).__name__}); paket ve izinleri kontrol edin.")


def _show_safe_prediction_error(_error: Exception) -> None:
    st.error("Log analizi tamamlanamadı. Dosya biçimini ve model paketini kontrol edip tekrar deneyin.")


def _redact_model_explanation(
    redactor: EvidenceRedactor, explanation: dict
) -> dict:
    """Redact all model-authored text before it enters UI/session state."""
    safe_explanation, _changed = redactor.redact_additional_value(explanation)
    if not isinstance(safe_explanation, dict):
        raise TypeError("Explanation must be a mapping")
    return safe_explanation


@contextmanager
def staged_upload(uploaded_file, *, chunk_size: int = 8 * 1024 * 1024):
    """Copy Streamlit's upload to a temporary disk file without making a second full-size copy."""
    suffix = Path(uploaded_file.name).suffix or ".log"
    temporary_path = None
    uploaded_file.seek(0)
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as target:
            temporary_path = Path(target.name)
            while True:
                chunk = uploaded_file.read(chunk_size)
                if not chunk:
                    break
                target.write(chunk)
        yield temporary_path
    finally:
        uploaded_file.seek(0)
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


# The mark: three log lines that together point forward; the red one is the anomaly.
# One list of shapes (on a 64 x 64 grid) feeds both the sidebar logo and the tab icon.
LOGO_TILE = "#1C2233"
LOGO_SHAPES = (
    ("#8C98FF", ((14, 16), (33, 16), (42, 25), (14, 25))),
    ("#FF7A72", ((14, 27.5), (44.5, 27.5), (49, 32), (44.5, 36.5), (14, 36.5))),
    ("#8C98FF", ((14, 39), (42, 39), (33, 48), (14, 48))),
)


def _logo_svg() -> str:
    shapes = "".join(
        f'<polygon fill="{color}" points="{" ".join(f"{x},{y}" for x, y in points)}"/>'
        for color, points in LOGO_SHAPES
    )
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">'
        f'<rect width="64" height="64" rx="15" fill="{LOGO_TILE}"/>{shapes}</svg>'
    )


def _logo_icon(size: int = 64) -> Image.Image:
    """Draw the tab icon locally; a ":material/..." icon would be fetched from Google."""
    scale = max(8, size // 16)
    image = Image.new("RGBA", (64 * scale, 64 * scale))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((0, 0, 64 * scale - 1, 64 * scale - 1), 15 * scale, fill=LOGO_TILE)
    for color, points in LOGO_SHAPES:
        draw.polygon([(x * scale, y * scale) for x, y in points], fill=color)
    return image.resize((size, size), Image.LANCZOS)


def inject_styles() -> None:
    st.html(
        """
        <style>
        :root {--lp-card:#14171B;--lp-line:#262B32;--lp-text:#E8EAED;--lp-muted:#9AA2AD;
               --lp-red:#FF7A72;--lp-mono:"Source Code Pro",monospace;}
        .block-container {max-width:1280px;padding-top:2.2rem;padding-bottom:3rem;}
        [data-testid="stHeader"] {background:transparent;}
        [data-testid="stSidebar"] {border-right:1px solid var(--lp-line);}
        .lp-brand {display:flex;align-items:center;gap:.7rem;font-size:1.25rem;font-weight:650;
                   margin:-3.4rem 0 .6rem;color:var(--lp-text);}
        .lp-brand img {width:2.25rem;height:2.25rem;flex:none;}
        @media (max-width:640px) {.block-container {padding-top:3.8rem;}}
        .lp-lead {font-size:1.6rem;line-height:1.25;font-weight:600;margin:0;
                  color:var(--lp-text);text-wrap:balance;}
        .lp-text {color:var(--lp-muted);font-size:1rem;line-height:1.6;margin:.6rem 0 0;max-width:60ch;}
        .lp-cards {display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:.9rem;
                   margin-top:1rem;}
        .lp-card {background:var(--lp-card);border:1px solid var(--lp-line);border-radius:10px;
                  padding:.95rem 1.05rem;}
        .lp-card p {margin:0;color:var(--lp-muted);font-size:.9rem;display:flex;
                    justify-content:space-between;gap:.5rem;}
        .lp-card strong {display:block;margin-top:.5rem;font-size:1.7rem;line-height:1.15;
                         font-weight:550;color:var(--lp-text);font-variant-numeric:tabular-nums;}
        .lp-chip {background:#3A1D1C;color:#FF9A93;border-radius:4px;padding:0 .4rem;
                  font-size:.82rem;font-variant-numeric:tabular-nums;}
        .lp-block {font-family:var(--lp-mono);font-size:1.05rem;font-weight:600;margin:0;
                   color:var(--lp-text);overflow-wrap:anywhere;}
        .lp-score {color:var(--lp-muted);margin:.25rem 0 0;}
        .lp-score b {color:var(--lp-red);font-variant-numeric:tabular-nums;}
        .lp-log {background:#0C0E11;border:1px solid var(--lp-line);border-radius:8px;
                 max-height:340px;overflow:auto;padding:.6rem 0;font-family:var(--lp-mono);
                 line-height:1.5;color:#C9CED6;}
        .lp-log:focus-visible {outline:2px solid #7C8AFF;outline-offset:2px;}
        .lp-log ol {list-style:none;margin:0;padding:0;}
        .lp-log li {display:flex;font-size:.8rem;margin:0;padding:.1rem 1rem .1rem 0;
                    white-space:pre-wrap;overflow-wrap:anywhere;}
        .lp-log i {flex:0 0 3.2rem;text-align:right;padding-right:1rem;color:#858E99;
                   font-style:normal;user-select:none;}
        .lp-log .warn {color:#FF9A93;font-weight:600;}
        .lp-log .cited {background:#3B3013;color:#FFE3A3;}
        .lp-explain {line-height:1.55;}
        .lp-explain p {margin:0;}
        .lp-explain h5 {font-size:1rem;font-weight:650;margin:1.1rem 0 .3rem;padding:0;}
        .lp-explain ul {margin:0;padding-left:1.2rem;}
        .lp-explain li {margin:.2rem 0;}
        /* The view switch is a radio group drawn as a menu. */
        [data-testid="stSidebar"] [role="radiogroup"] {gap:.25rem;width:100%;}
        [data-testid="stSidebar"] [role="radiogroup"] label {width:100%;margin:0;
            padding:.5rem .65rem;border-radius:8px;border:1px solid transparent;}
        [data-testid="stSidebar"] [role="radiogroup"] > div {width:100%;}
        [data-testid="stSidebar"] [role="radiogroup"] div:has(+ [data-testid="stMarkdownContainer"]) {
            display:none;}
        [data-testid="stSidebar"] [role="radiogroup"] label:hover {background:#191D22;}
        [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
            background:#1E2329;border-color:var(--lp-line);}
        [data-testid="stSidebar"] [role="radiogroup"] label:has(input:focus-visible) {
            outline:2px solid #7C8AFF;}
        /* Streamlit has no setting for the uploader's own English text. */
        [data-testid="stFileUploaderDropzoneInstructions"] {display:none;}
        [data-testid="stFileUploaderDropzone"] button p {font-size:0;}
        [data-testid="stFileUploaderDropzone"] button p::after {content:"Dosya seç";font-size:.875rem;}
        </style>
        """
    )


def _number(value: int) -> str:
    """Format an integer with Turkish thousands separators."""
    return f"{value:,}".replace(",", ".")


def _decimal(value: float, digits: int) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def _card_html(label: str, value: str, chip: str = "") -> str:
    chip_html = f'<span class="lp-chip">{chip}</span>' if chip else ""
    return f'<div class="lp-card"><p>{label}{chip_html}</p><strong>{value}</strong></div>'


def render_summary(predictions: pd.DataFrame, stats: dict[str, int]) -> None:
    total = len(predictions)
    anomalies = int(predictions["prediction"].sum()) if total else 0
    if total == 0:
        st.warning("Bu dosyada HDFS blok kimliği (blk_...) içeren satır bulunamadı.")
        return
    rate = _decimal(100.0 * anomalies / total, 2)
    st.html(
        '<p class="lp-lead">Özet</p><div class="lp-cards">'
        + _card_html("Anormal blok", _number(anomalies), f"%{rate}" if anomalies else "")
        + _card_html("Normal blok", _number(total - anomalies))
        + _card_html("İncelenen blok", _number(total))
        + _card_html("Okunan satır", _number(stats["lines_seen"]))
        + "</div>"
    )
    if predictions["anomaly_score"].nunique() == 1:
        st.warning(
            "Bütün bloklar aynı anomali skorunu aldı. Bu dosyada skorlar blokları "
            "birbirinden ayırmıyor; sonucu model başarısı olarak yorumlamayın."
        )
    elif predictions["prediction"].nunique() == 1 and anomalies:
        st.warning(
            "Bütün bloklar anomali olarak işaretlendi. Satırları örneklenmiş, yani "
            "blokları eksik dosyalarda bu durum beklenir."
        )


def render_score_chart(predictions: pd.DataFrame, threshold: float) -> None:
    scores = pd.to_numeric(predictions["anomaly_score"], errors="coerce").dropna()
    # Bin here so the browser receives 20 rows instead of one row per block.
    edges = [index / 20 for index in range(21)]
    counts = pd.cut(scores, bins=edges, include_lowest=True).value_counts(sort=False)
    data = pd.DataFrame({"start": edges[:-1], "end": edges[1:], "count": counts.to_numpy()})
    bars = alt.Chart(data).mark_bar(color=NORMAL_COLOR).encode(
        x=alt.X("start:Q", title="Anomali skoru", scale=alt.Scale(domain=[0, 1])),
        x2="end:Q",
        y2=alt.datum(0),
        y=alt.Y("count:Q", title="Blok sayısı (log ölçek)", scale=alt.Scale(type="symlog")),
        tooltip=[
            alt.Tooltip("start:Q", title="Skor başlangıcı"),
            alt.Tooltip("end:Q", title="Skor bitişi"),
            alt.Tooltip("count:Q", title="Blok"),
        ],
    )
    rule = alt.Chart(pd.DataFrame({"threshold": [threshold]})).mark_rule(
        color=ANOMALY_COLOR, strokeWidth=2
    ).encode(x="threshold:Q")
    st.altair_chart((bars + rule).properties(height=220), width="stretch")


def _log_html(lines, cited=()) -> str:
    """Render redacted lines. Log text is untrusted, so every line is escaped."""
    cited_lines = {line.strip() for line in cited}
    rows = []
    for number, line in enumerate(lines, start=1):
        classes = []
        if _WARNING_LEVEL.search(line):
            classes.append("warn")
        if line.strip() in cited_lines:
            classes.append("cited")
        rows.append(
            f'<li class="{" ".join(classes)}"><i>{number}</i><span>{html.escape(line)}</span></li>'
        )
    return (
        '<div class="lp-log" tabindex="0" role="region" aria-label="Blok logları"><ol>'
        + "".join(rows)
        + "</ol></div>"
    )


def _select_anomaly(
    anomalies: pd.DataFrame, upload_sha256: str, default: int = 0
) -> int | None:
    """Return the chosen row's position in ``anomalies`` (never in the filtered view)."""
    # A short list is quicker to read than to search.
    search_text = ""
    if len(anomalies) > SEARCH_MIN_ROWS:
        search_text = st.text_input("Blok kimliği ara", placeholder="blk_...").strip()
    view = anomalies.reset_index(drop=True)
    if search_text:
        view = view[
            view["block_id"].astype(str).str.contains(search_text, case=False, regex=False)
        ]
    if view.empty:
        st.info("Aramayla eşleşen blok yok. Aramayı kısaltıp yeniden deneyin.")
        return None
    event = st.dataframe(
        view[["block_id", "anomaly_score"]],
        width="stretch",
        height=min(460, 38 + 35 * len(view)),
        hide_index=True,
        on_select="rerun",
        # Row mode alone reacts only to the narrow checkbox column; cell mode makes
        # a click anywhere on the row work.
        selection_mode=["single-row", "single-cell"],
        # A new search or file starts a new selection, so a row number can never
        # carry over to a different block.
        key=f"logpilot_anomaly_table_{upload_sha256[:12]}_{search_text}",
        column_config={
            "block_id": st.column_config.TextColumn("Blok kimliği"),
            "anomaly_score": st.column_config.NumberColumn("Skor", format="%.4f", width="small"),
        },
    )
    rows = event.selection.rows or [cell[0] for cell in event.selection.cells]
    if rows and rows[0] < len(view):
        return int(view.index[rows[0]])
    return default if default in view.index else int(view.index[0])


def _generate_explanation(
    predictor, uploaded_file, block, *, upload_sha256: str, selection_index: int
) -> None:
    st.session_state.pop("logpilot_explanation", None)
    try:
        with st.spinner("Yerel model açıklama hazırlıyor. Bu birkaç dakika sürebilir."):
            # The evidence-only session cache deliberately contains no raw alias
            # map. Re-extract this block for one short-lived shared redactor scope
            # covering evidence and model output.
            redactor = EvidenceRedactor()
            try:
                safe_evidence = _load_redacted_evidence(
                    predictor,
                    uploaded_file,
                    str(block["block_id"]),
                    upload_sha256=upload_sha256,
                    selection_index=selection_index,
                    redactor=redactor,
                )
                explanation = load_analyzer().explain_redacted_block(
                    evidence=safe_evidence,
                    prediction=int(block["prediction"]),
                    anomaly_score=float(block["anomaly_score"]),
                )
                explanation = _redact_model_explanation(redactor, explanation)
                st.session_state["logpilot_explanation"] = {
                    "upload_sha256": upload_sha256,
                    "selection_index": selection_index,
                    "public_block_id": safe_evidence.public_block_id,
                    "result": explanation,
                }
            finally:
                redactor.clear()
    except OllamaError as exc:
        st.session_state.pop("logpilot_explanation", None)
        _show_safe_ollama_error(exc)
    except Exception:
        st.session_state.pop("logpilot_explanation", None)
        st.error("Açıklama üretilemedi. Tahmin sonucu değişmedi; yeniden deneyebilirsiniz.")


def _current_explanation(upload_sha256: str, selection_index: int) -> dict | None:
    state = st.session_state.get("logpilot_explanation")
    if (
        isinstance(state, dict)
        and state.get("upload_sha256") == upload_sha256
        and state.get("selection_index") == selection_index
    ):
        return state["result"]
    return None


def _list_html(title: str, items) -> str:
    if not items:
        return ""
    rows = "".join(f"<li>{html.escape(item)}</li>" for item in items)
    return f"<h5>{title}</h5><ul>{rows}</ul>"


def render_explanation(result: dict) -> None:
    # Model-authored text is untrusted: escape it so it stays plain text.
    st.html(
        f'<div class="lp-explain"><p>{html.escape(result["summary"])}</p>'
        + _list_html("Olası nedenler", result["possible_causes"])
        + _list_html("Kontrol edilecekler", result["recommendations"])
        + _list_html("Bu açıklamanın sınırları", result["limitations"])
        + "</div>"
    )
    note = f"Güven: {CONFIDENCE_LABELS[result['confidence']]}."
    if result["model_confidence"] != result["confidence"]:
        note += (
            f" Model {CONFIDENCE_LABELS[result['model_confidence']].lower()} dedi; "
            "gösterdiği kanıt az olduğu için düşürüldü."
        )
    st.caption(note + " Açıklama bir olasılıktır, kesin kök neden değildir.")


def render_block_detail(
    predictor, uploaded_file, anomalies: pd.DataFrame, *, upload_sha256: str, selection_index: int
) -> None:
    block = anomalies.iloc[selection_index]
    block_id = str(block["block_id"])
    st.html(
        f'<p class="lp-block">{html.escape(block_id)}</p>'
        f'<p class="lp-score">Anomali skoru <b>{_decimal(float(block["anomaly_score"]), 4)}</b></p>'
    )

    evidence = _cached_redacted_evidence(upload_sha256, selection_index)
    if evidence is None:
        automatic = uploaded_file.size <= AUTO_EVIDENCE_MAX_BYTES
        if automatic or st.button("Blok loglarını göster"):
            try:
                with st.spinner("Bloğun logları okunuyor..."):
                    evidence = _load_redacted_evidence(
                        predictor,
                        uploaded_file,
                        block_id,
                        upload_sha256=upload_sha256,
                        selection_index=selection_index,
                    )
            except Exception:
                _drop_cached_evidence(upload_sha256, selection_index)
                st.error("Loglar güvenli biçimde maskelenemedi, bu yüzden gösterilmiyor.")

    result = _current_explanation(upload_sha256, selection_index)
    label = "Yeniden açıkla" if result else "Bu bloğu açıkla"
    if st.button(label, type="secondary" if result else "primary", key="logpilot_explain_button"):
        _generate_explanation(
            predictor, uploaded_file, block,
            upload_sha256=upload_sha256, selection_index=selection_index,
        )
        if _current_explanation(upload_sha256, selection_index):
            st.rerun()
    if result:
        render_explanation(result)
    else:
        st.caption(
            "Yerel dil modeli bu bloğun loglarını okuyup olası nedenleri yazar. "
            "Bir iki dakika sürebilir."
        )

    if evidence is not None:
        st.markdown("**Bloğun logları**")
        cited = result["evidence"] if result else ()
        st.html(_log_html(evidence.lines, cited))
        note = f"{len(evidence.lines)} satır. Kimlik, IP ve yol bilgileri maskelendi."
        if len(evidence.lines) == 100:
            note = "İlk 100 satır. Kimlik, IP ve yol bilgileri maskelendi."
        if cited:
            note += " Sarı satırlar, açıklamanın dayandığı kanıtlardır."
        st.caption(note)


def render_overview(predictor, predictions: pd.DataFrame, stats: dict[str, int]) -> None:
    chart_col, info_col = st.columns([3, 2], gap="small")
    with chart_col.container(border=True):
        st.markdown("**Skor dağılımı**")
        render_score_chart(predictions, predictor.threshold)
        st.caption("Kırmızı çizgi karar eşiğidir. Sağında kalan bloklar anomali sayılır.")
    with info_col.container(border=True):
        st.markdown("**Dosya**")
        st.markdown(
            f"Blok kimliği içeren satır: {_number(stats['lines_with_block_ids'])}  \n"
            f"Şablonla eşleşmeyen satır: {_number(stats['unmatched_lines'])}"
        )
        st.markdown("**Model**")
        st.markdown(
            "Sınıflandırıcı: Logistic Regression (seed 11)  \n"
            f"Karar eşiği: {_decimal(predictor.threshold, 4)}  \n"
            "Log ayrıştırıcı: Drain3"
        )
        st.caption("Anomali etiketi modelin tahminidir. Bloğun neden bozulduğunu kanıtlamaz.")


def _csv_bytes(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False).encode("utf-8-sig")


def _analyze_upload(predictor, uploaded_file, upload_sha256: str) -> None:
    _clear_analysis_state()
    try:
        with st.spinner("Loglar analiz ediliyor. Büyük dosyalarda uzun sürebilir."):
            with staged_upload(uploaded_file) as log_path:
                predictions, stats = predictor.predict_lines(decoded_lines(log_path))
        st.session_state["logpilot_predictions"] = predictions
        st.session_state["logpilot_stats"] = stats
        st.session_state["logpilot_analysis_sha256"] = upload_sha256
    except Exception as exc:
        # Drop the strong content-buffer reference on failed analyses. The
        # next rerun can safely recompute the fingerprint if needed.
        _clear_failed_analysis_state()
        _show_safe_prediction_error(exc)
        st.stop()


def render_sidebar_actions(predictions: pd.DataFrame, anomalies: pd.DataFrame) -> str:
    """Draw the menu and result actions; return the chosen view."""
    view = st.radio(
        "Menü", VIEWS, key="logpilot_view", width="stretch",
        format_func=lambda name: f"{VIEW_ICONS[name]} {name}",
    )
    st.markdown("**Sonuçlar**")
    # Callables build each CSV only on click, not on every rerun.
    if not anomalies.empty:
        st.download_button(
            "Anomalileri indir", icon=":material/download:", data=lambda: _csv_bytes(anomalies),
            file_name="logpilot_anomalies.csv", mime="text/csv", on_click="ignore",
            width="stretch",
        )
    st.download_button(
        "Tüm blokları indir", icon=":material/download:", data=lambda: _csv_bytes(predictions),
        file_name="logpilot_all_predictions.csv", mime="text/csv", on_click="ignore",
        width="stretch",
    )
    if st.button("Sonuçları temizle", icon=":material/delete:", width="stretch"):
        _clear_analysis_state()
        st.rerun()
    return view


def main() -> None:
    st.set_page_config(
        page_title="LogPilot AI", page_icon=_logo_icon(), layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_styles()

    try:
        predictor = load_predictor()
    except Exception as exc:
        _show_safe_model_load_error(exc)
        st.info("Paketi oluşturmak için proje klasöründe şunu çalıştırın: "
                "`python -m scripts.export_inference_bundle`")
        st.stop()

    with st.sidebar:
        # st.html strips inline SVG, so the logo goes in as an embedded image.
        logo = base64.b64encode(_logo_svg().encode()).decode()
        st.html(
            f'<p class="lp-brand"><img alt="" src="data:image/svg+xml;base64,{logo}">'
            "LogPilot AI</p>"
        )
        uploaded_file = st.file_uploader(
            "HDFS log dosyası",
            type=["log", "txt"],
            help="En fazla 2 GB, UTF-8 metin (.log veya .txt). Dosya yükleme sırasında "
                 "bellekte tutulur; büyük dosyalarda yeterli RAM ve disk alanı gerekir.",
        )
    if uploaded_file is None:
        _clear_analysis_state()
        _clear_upload_fingerprint()
        st.html(
            '<p class="lp-lead">HDFS loglarındaki anormal blokları bulun</p>'
            '<p class="lp-text">Soldaki panelden log dosyanızı seçin. LogPilot alışılmadık '
            "blokları işaretler, seçtiğiniz blokta neyin ters gitmiş olabileceğini açıklar. "
            "Dosya bu bilgisayarda işlenir.</p>"
        )
        return

    try:
        with st.spinner("Dosya kontrol ediliyor..."):
            upload_sha256 = uploaded_file_sha256(uploaded_file)
    except Exception:
        _clear_analysis_state()
        _clear_upload_fingerprint()
        st.error("Dosya okunamadı. Dosyayı kaldırıp yeniden yükleyin.")
        return
    _invalidate_for_upload(upload_sha256)

    if "logpilot_predictions" not in st.session_state:
        with st.sidebar:
            action = st.empty()
            start = action.button("Logları analiz et", type="primary", width="stretch")
        if not start:
            st.html(
                '<p class="lp-lead">Dosya hazır</p>'
                '<p class="lp-text">Başlamak için soldaki “Logları analiz et” düğmesine basın.</p>'
            )
            return
        action.empty()
        _analyze_upload(predictor, uploaded_file, upload_sha256)

    predictions = st.session_state["logpilot_predictions"]
    stats = st.session_state["logpilot_stats"]
    if predictions.empty:
        render_summary(predictions, stats)
        return

    anomalies = predictions.loc[predictions["prediction"] == 1].copy()
    with st.sidebar:
        view = render_sidebar_actions(predictions, anomalies)

    render_summary(predictions, stats)
    if view == VIEWS[1]:
        render_overview(predictor, predictions, stats)
    elif anomalies.empty:
        st.success("Bu dosyada anormal blok bulunmadı.")
    else:
        list_col, detail_col = st.columns([2, 3], gap="small")
        with list_col.container(border=True):
            st.markdown("**Anomaliler**")
            selection_index = _select_anomaly(
                anomalies, upload_sha256, st.session_state.get("logpilot_selected", 0)
            )
        with detail_col.container(border=True):
            if selection_index is not None:
                # The table forgets its row while the other view is open.
                st.session_state["logpilot_selected"] = selection_index
                render_block_detail(
                    predictor, uploaded_file, anomalies,
                    upload_sha256=upload_sha256, selection_index=selection_index,
                )


if __name__ == "__main__":
    main()
