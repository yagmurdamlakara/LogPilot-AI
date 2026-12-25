"""Streamlit dashboard for HDFS block-level anomaly detection."""
from __future__ import annotations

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
from PIL import Image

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
# Drawn locally: a ":material/..." icon would be fetched from Google's servers.
PAGE_ICON = Image.new("RGB", (32, 32), "#1F6F8B")
NORMAL_COLOR = "#A9C3CF"
ANOMALY_COLOR = "#B3401F"
CONFIDENCE_LABELS = {"düşük": "Düşük", "orta": "Orta", "yüksek": "Yüksek"}
_WARNING_LEVEL = re.compile(r"\b(?:WARN|ERROR|FATAL)\b")

_ANALYSIS_STATE_KEYS = (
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


def inject_styles() -> None:
    st.html(
        """
        <style>
        .block-container {max-width:1240px;padding-top:2.5rem;padding-bottom:4rem;}
        .lp-brand {font-size:1.05rem;font-weight:700;margin:0;}
        .lp-lead {font-size:2.1rem;line-height:1.2;font-weight:650;letter-spacing:-.015em;
                  margin:0;text-wrap:balance;}
        .lp-text {color:#4C6072;font-size:1rem;line-height:1.55;margin:.6rem 0 0;max-width:62ch;}
        .lp-ribbon {display:flex;height:10px;gap:2px;margin:1.1rem 0 .7rem;}
        .lp-ribbon span {display:block;min-width:4px;}
        .lp-facts {display:flex;flex-wrap:wrap;gap:.3rem 1.8rem;color:#4C6072;font-size:.92rem;}
        .lp-facts b {color:#13304A;font-variant-numeric:tabular-nums;}
        .lp-block {font-family:"Source Code Pro",monospace;font-size:1.15rem;font-weight:600;
                   margin:0;overflow-wrap:anywhere;}
        .lp-score {color:#4C6072;margin:.25rem 0 0;}
        .lp-score b {color:#B3401F;font-variant-numeric:tabular-nums;}
        .lp-log {background:#F2F6F8;border-radius:6px;max-height:340px;overflow:auto;
                 padding:.6rem 0;font-family:"Source Code Pro",monospace;font-size:.78rem;
                 line-height:1.5;}
        .lp-log:focus-visible {outline:2px solid #1F6F8B;outline-offset:2px;}
        .lp-log ol {list-style:none;margin:0;padding:0;}
        .lp-log li {display:flex;font-size:.8rem;margin:0;padding:.1rem 1rem .1rem 0;
                    white-space:pre-wrap;overflow-wrap:anywhere;}
        .lp-log i {flex:0 0 3.2rem;text-align:right;padding-right:1rem;color:#5F7383;
                   font-style:normal;user-select:none;}
        .lp-log .warn {color:#9A3412;font-weight:600;}
        .lp-log .cited {background:#FBE3B5;}
        .lp-explain {line-height:1.55;}
        .lp-explain p {margin:0;}
        .lp-explain h5 {font-size:1rem;font-weight:650;margin:1.1rem 0 .3rem;padding:0;}
        .lp-explain ul {margin:0;padding-left:1.2rem;}
        .lp-explain li {margin:.2rem 0;}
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


def render_summary(predictions: pd.DataFrame, stats: dict[str, int], filename: str) -> None:
    total = len(predictions)
    anomalies = int(predictions["prediction"].sum()) if total else 0
    if total == 0:
        st.warning("Bu dosyada HDFS blok kimliği (blk_...) içeren satır bulunamadı.")
        return
    rate = 100.0 * anomalies / total
    lead = (
        f"{_number(total)} blok incelendi, {_number(anomalies)} anomali bulundu"
        if anomalies
        else f"{_number(total)} blok incelendi, anomali bulunmadı"
    )
    segments = "".join(
        f'<span style="flex:{count} 1 0;background:{color}"></span>'
        for count, color in ((anomalies, ANOMALY_COLOR), (total - anomalies, NORMAL_COLOR))
        if count
    )
    unmatched = stats["unmatched_lines"]
    st.html(
        f'<p class="lp-lead">{lead}</p>'
        f'<div class="lp-ribbon" role="img" aria-label="Anomali oranı yüzde {_decimal(rate, 2)}">'
        f"{segments}</div>"
        '<div class="lp-facts">'
        f"<span>Anomali oranı <b>%{_decimal(rate, 2)}</b></span>"
        f"<span>Normal blok <b>{_number(total - anomalies)}</b></span>"
        f"<span>Okunan satır <b>{_number(stats['lines_seen'])}</b></span>"
        f"<span>Şablonla eşleşmeyen satır <b>{_number(unmatched)}</b></span>"
        f"<span>Dosya <b>{html.escape(filename)}</b></span>"
        "</div>"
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


def _select_anomaly(anomalies: pd.DataFrame, upload_sha256: str) -> int | None:
    """Return the chosen row's position in ``anomalies`` (never in the filtered view)."""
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
    row = rows[0] if rows and rows[0] < len(view) else 0
    return int(view.index[row])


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
        f'<p class="lp-score">Anomali skoru <b>{_decimal(float(block["anomaly_score"]), 4)}</b>, '
        f"karar eşiği {_decimal(predictor.threshold, 4)}</p>"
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
    if evidence is not None:
        cited = result["evidence"] if result else ()
        st.html(_log_html(evidence.lines, cited))
        note = f"{len(evidence.lines)} satır. Kimlik, IP ve yol bilgileri maskelendi."
        if len(evidence.lines) == 100:
            note = "İlk 100 satır. Kimlik, IP ve yol bilgileri maskelendi."
        if cited:
            note += " Sarı satırlar, açıklamanın dayandığı kanıtlardır."
        st.caption(note)

    st.markdown("#### Açıklama")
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
            "Bilgisayarınızdaki Qwen3:4b modeli yalnızca bu bloğun maskelenmiş loglarını "
            "okur. Anomali kararını ve skoru değiştirmez."
        )


def render_technical_details(predictor, predictions: pd.DataFrame, stats: dict[str, int]) -> None:
    with st.expander("Skor dağılımı ve model bilgisi"):
        chart_col, model_col = st.columns([3, 2], gap="large")
        with chart_col:
            render_score_chart(predictions, predictor.threshold)
            st.caption("Kırmızı çizgi karar eşiğidir. Sağında kalan bloklar anomali sayılır.")
        with model_col:
            st.markdown(
                "**Sınıflandırıcı:** Logistic Regression (seed 11)  \n"
                f"**Karar eşiği:** {_decimal(predictor.threshold, 6)}, doğrulama verisinde seçildi  \n"
                "**Log ayrıştırıcı:** Drain3, yalnızca eğitim loglarıyla kuruldu  \n"
                f"**Blok kimliği içeren satır:** {_number(stats['lines_with_block_ids'])}"
            )
            st.caption(
                "Anomali etiketi modelin tahminidir. Bloğun neden bozulduğunu kanıtlamaz."
            )


def _csv_bytes(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False).encode("utf-8-sig")


def main() -> None:
    st.set_page_config(page_title="LogPilot AI", page_icon=PAGE_ICON, layout="wide")
    inject_styles()
    st.html('<p class="lp-brand">LogPilot AI</p>')

    try:
        predictor = load_predictor()
    except Exception as exc:
        _show_safe_model_load_error(exc)
        st.info("Paketi oluşturmak için proje klasöründe şunu çalıştırın: "
                "`python -m scripts.export_inference_bundle`")
        st.stop()

    intro = st.empty()
    uploaded_file = st.file_uploader(
        "HDFS log dosyası (.log veya .txt, en fazla 2 GB)",
        type=["log", "txt"],
        help="Dosya UTF-8 metin olmalıdır. Yükleme sırasında bellekte tutulur; "
             "büyük dosyalarda yeterli RAM ve disk alanı gerekir.",
    )
    if uploaded_file is None:
        _clear_analysis_state()
        _clear_upload_fingerprint()
        intro.html(
            '<p class="lp-lead">HDFS loglarındaki anormal blokları bulun</p>'
            '<p class="lp-text">Log dosyanızı yükleyin. LogPilot satırları blok kimliğine '
            "göre gruplar, alışılmadık blokları işaretler ve seçtiğiniz blokta neyin ters "
            "gitmiş olabileceğini açıklar. Dosya bu bilgisayarda işlenir.</p>"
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

    analyzed = "logpilot_predictions" in st.session_state
    if not analyzed:
        action = st.empty()
        if not action.button("Logları analiz et", type="primary"):
            return
        action.empty()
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

    predictions = st.session_state["logpilot_predictions"]
    stats = st.session_state["logpilot_stats"]
    render_summary(predictions, stats, uploaded_file.name)
    if predictions.empty:
        return

    anomalies = predictions.loc[predictions["prediction"] == 1].copy()
    if not anomalies.empty:
        st.space("small")
        list_col, detail_col = st.columns([2, 3], gap="large")
        with list_col:
            selection_index = _select_anomaly(anomalies, upload_sha256)
        with detail_col:
            if selection_index is not None:
                render_block_detail(
                    predictor, uploaded_file, anomalies,
                    upload_sha256=upload_sha256, selection_index=selection_index,
                )

    st.space("small")
    render_technical_details(predictor, predictions, stats)
    with st.container(horizontal=True):
        # Callables build each CSV only on click, not on every rerun.
        if not anomalies.empty:
            st.download_button(
                "Anomalileri indir (CSV)", data=lambda: _csv_bytes(anomalies),
                file_name="logpilot_anomalies.csv", mime="text/csv", on_click="ignore",
            )
        st.download_button(
            "Tüm blokları indir (CSV)", data=lambda: _csv_bytes(predictions),
            file_name="logpilot_all_predictions.csv", mime="text/csv", on_click="ignore",
        )
        if st.button("Sonuçları temizle", type="tertiary"):
            _clear_analysis_state()
            st.rerun()


if __name__ == "__main__":
    main()
