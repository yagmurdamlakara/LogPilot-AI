"""Streamlit dashboard for HDFS block-level anomaly detection."""
from __future__ import annotations

import sys
import hashlib
import io
import tempfile
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from src.inference.predictor import LogPilotPredictor
from src.llm.analyzer import HDFSLogAnalyzer
from src.llm.client import OllamaError
from src.privacy import EvidenceRedactor, RedactedBlockEvidence

# The model bundle is unpickled by joblib, which can execute code. Its location is
# therefore fixed here and must never come from the browser (or any other request).
DEFAULT_ARTIFACTS = ROOT / "model_artifacts" / "seed_11"
UPLOAD_FINGERPRINT_CHUNK_SIZE = 8 * 1024 * 1024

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
    st.markdown(
        """
        <style>
        .block-container {padding-top:2.1rem;padding-bottom:3rem;max-width:1440px;}
        .lp-eyebrow {color:#8B9BB4;font-size:.76rem;letter-spacing:.16em;
                     font-weight:700;text-transform:uppercase;margin-bottom:.25rem;}
        .lp-subtitle {color:#A7B0BF;font-size:1rem;margin-top:-.45rem;}
        div[data-testid="stMetric"] {
            background:rgba(128,140,160,.08);
            border:1px solid rgba(128,140,160,.18);
            padding:1rem 1.1rem;border-radius:12px;
        }
        div[data-testid="stMetricLabel"] p {font-size:.86rem;}
        div[data-testid="stMetricValue"] {font-weight:700;}
        div[data-testid="stFileUploader"] {
            border:1px dashed rgba(128,150,180,.45);
            border-radius:12px;padding:.35rem;
        }
        .lp-note {color:#98A2B3;font-size:.82rem;}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_metrics(predictions: pd.DataFrame) -> None:
    total = len(predictions)
    anomalies = int(predictions["prediction"].sum()) if total else 0
    normal = total - anomalies
    anomaly_rate = (100.0 * anomalies / total) if total else 0.0
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Analiz edilen blok", f"{total:,}")
    col2.metric("Anomali", f"{anomalies:,}")
    col3.metric("Normal", f"{normal:,}")
    col4.metric("Anomali oranı", f"%{anomaly_rate:.2f}")


def render_score_chart(predictions: pd.DataFrame) -> None:
    if predictions.empty:
        st.info("Grafik oluşturmak için tahmin sonucu bulunmuyor.")
        return

    scores = pd.to_numeric(predictions["anomaly_score"], errors="coerce").dropna()
    unique_scores = scores.nunique()
    if unique_scores <= 12:
        # Preserve exact score values for small/discrete distributions. This avoids
        # misleading auto-expanded histogram edges when every score is identical.
        distribution = scores.round(4).value_counts().sort_index()
        chart_data = distribution.rename_axis("Anomali skoru").to_frame("Blok sayısı")
        chart_data.index = chart_data.index.map(lambda value: f"{value:.4f}")
    else:
        bins = pd.cut(scores, bins=10, include_lowest=True)
        distribution = bins.value_counts(sort=False)
        chart_data = distribution.rename_axis("Skor aralığı").to_frame("Blok sayısı")
        chart_data.index = chart_data.index.astype(str)

    st.bar_chart(chart_data, y="Blok sayısı", use_container_width=True)


def main() -> None:
    st.set_page_config(
        page_title="LogPilot AI | HDFS Log Intelligence",
        page_icon="🔎",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_styles()

    st.markdown('<div class="lp-eyebrow">HDFS INTELLIGENT LOG ANALYTICS</div>',
                unsafe_allow_html=True)
    st.title("🔎 LogPilot AI")
    st.markdown(
        '<div class="lp-subtitle">Blok seviyesinde log analizi · '
        'Drain3 event parsing · Logistic Regression</div>',
        unsafe_allow_html=True,
    )
    st.write("HDFS log dosyanızı yükleyin; blokları analiz edin, şüpheli kayıtları "
             "inceleyin ve kararın dayandığı ham log kanıtlarına ulaşın.")
    st.divider()

    with st.sidebar:
        st.header("⚙️ Analiz ayarları")
        st.caption("Aktif model: Seed 11 · Logistic Regression")
        st.caption("Karar eşiği model paketindeki doğrulanmış validation eşiğidir.")
        st.divider()
        st.subheader("İşleme hattı")
        st.markdown(
            "1. HDFS log ayrıştırma\n"
            "2. Dondurulmuş Drain3 şablon eşleştirme\n"
            "3. Block bazlı olay sayımı\n"
            "4. Logistic Regression tahmini"
        )
        st.divider()
        st.caption("Tahmin sırasında Drain3 yeni event template öğrenmez.")

    try:
        predictor = load_predictor()
    except Exception as exc:
        _show_safe_model_load_error(exc)
        st.info("Gerekirse python -m scripts.export_inference_bundle komutuyla "
                "model_artifacts/seed_11 paketi oluşturulmalıdır.")
        st.stop()

    st.subheader("📂 Log dosyası")
    uploaded_file = st.file_uploader(
        "HDFS log dosyası seçin",
        type=["log", "txt"],
        help="UTF-8 metin dosyaları desteklenir. Sunucu yükleme sınırı 2 GB olarak yapılandırılmıştır. Büyük dosyalar diske parça parça aktarılır; yükleme sırasında Streamlit dosyayı bellekte tutabilir.",
    )
    if uploaded_file is None:
        _clear_analysis_state()
        _clear_upload_fingerprint()
        st.info("Başlamak için bir .log veya .txt dosyası yükleyin.")
        return

    try:
        with st.spinner("Yükleme içeriği doğrulanıyor..."):
            upload_sha256 = uploaded_file_sha256(uploaded_file)
    except Exception:
        _clear_analysis_state()
        _clear_upload_fingerprint()
        st.error("Yüklenen dosyanın kimliği doğrulanamadı; analiz durduruldu.")
        return
    _invalidate_for_upload(upload_sha256)

    st.caption(f"Seçilen dosya: **{uploaded_file.name}** · "
               f"{uploaded_file.size / (1024 * 1024):.2f} MB")
    analyze_col, clear_col = st.columns([3, 1])
    with analyze_col:
        run_analysis = st.button("▶  Logları analiz et", type="primary",
                                 use_container_width=True)
    with clear_col:
        clear_analysis = st.button("Sonuçları temizle", use_container_width=True)

    if clear_analysis:
        _clear_analysis_state()
        st.rerun()

    if run_analysis:
        _clear_analysis_state()
        try:
            with st.spinner("Dosya geçici diske aktarılıyor ve log satırları analiz ediliyor..."):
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

    predictions = st.session_state.get("logpilot_predictions")
    if predictions is None:
        st.info("Analiz başlatıldığında özet, skor dağılımı ve block inceleme alanları burada görünecek.")
        return

    if st.session_state.get("logpilot_analysis_sha256") != upload_sha256:
        st.warning("Yeni dosya için güncel sonuçları görmek üzere analizi yeniden çalıştırın.")
        return

    analyzed_filename = uploaded_file.name
    stats = st.session_state["logpilot_stats"]
    st.divider()
    st.subheader("📊 Analiz özeti")
    render_metrics(predictions)
    st.caption(
        f"Dosya: {analyzed_filename}  ·  Okunan satır: {stats['lines_seen']:,}  ·  "
        f"Block ID içeren satır: {stats['lines_with_block_ids']:,}  ·  "
        f"Eşleşmeyen satır: {stats['unmatched_lines']:,}  ·  "
        f"Karar eşiği: {predictor.threshold:.6f}"
    )

    overview_tab, anomalies_tab, evidence_tab, explanation_tab = st.tabs(
        ["Genel görünüm", "Anomali inceleme", "Ham log kanıtı", "LLM açıklama"]
    )

    with overview_tab:
        chart_col, context_col = st.columns([1.35, 1])
        with chart_col:
            st.markdown("#### Anomali skor dağılımı")
            render_score_chart(predictions)
            if not predictions.empty and predictions["anomaly_score"].nunique() == 1:
                only_score = float(predictions["anomaly_score"].iloc[0])
                st.warning(
                    f"Bu dosyadaki tüm block'lar aynı anomali skorunu ({only_score:.4f}) "
                    "aldı. Bu veri seti için skorlar arasında ayrım yapılamıyor; "
                    "bu sonucu tek başına model performansı olarak yorumlamayın."
                )
            elif predictions["prediction"].nunique() == 1:
                st.warning(
                    "Bu dosyada model yalnızca tek bir sınıf tahmin etti. "
                    "Sonucu veri setinin özelliklerini dikkate alarak yorumlayın."
                )
        with context_col:
            st.markdown("#### Sınıf dağılımı")
            counts = predictions["prediction_label"].value_counts()
            class_data = pd.DataFrame({
                "Blok sayısı": [int(counts.get("Normal", 0)),
                                int(counts.get("Anomaly", 0))]
            }, index=["Normal", "Anomali"])
            st.bar_chart(class_data, y="Blok sayısı", use_container_width=True)
            st.markdown("#### Model bilgisi")
            st.write("**Model:** Logistic Regression")
            st.write("**Seed:** 11")
            st.write(f"**Karar eşiği:** {predictor.threshold:.6f}")
            st.write("**Parser:** Train-only, frozen Drain3")
        st.info("Anomali etiketi modelin sınıflandırma kararıdır; tek başına kök nedeni kanıtlamaz.")

    anomalies = predictions.loc[predictions["prediction"] == 1].copy()
    with anomalies_tab:
        st.markdown("#### Tespit edilen anomaliler")
        if anomalies.empty:
            st.success("Bu dosyada seçilen karar eşiğini aşan blok bulunamadı.")
        else:
            filter_col, score_col = st.columns([1.5, 1])
            with filter_col:
                search_text = st.text_input("Block ID ara", placeholder="blk_...")
            with score_col:
                min_score = st.slider("Minimum anomali skoru", 0.0, 1.0, 0.0, 0.01)
            filtered = anomalies[anomalies["anomaly_score"] >= min_score].copy()
            if search_text.strip():
                filtered = filtered[
                    filtered["block_id"].astype(str).str.contains(
                        search_text.strip(), case=False, regex=False
                    )
                ]
            st.caption(f"{len(filtered):,} / {len(anomalies):,} anomali gösteriliyor.")
            st.dataframe(
                filtered,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "block_id": st.column_config.TextColumn("Block ID"),
                    "anomaly_score": st.column_config.ProgressColumn(
                        "Anomali skoru", min_value=0.0, max_value=1.0, format="%.4f"
                    ),
                    "prediction": None,
                    "prediction_label": st.column_config.TextColumn("Sınıf"),
                },
            )
            csv = anomalies.to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                "⬇ Anomali listesini CSV indir", data=csv,
                file_name="logpilot_anomalies.csv", mime="text/csv",
            )
            all_csv = predictions.to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                "⬇ Tüm block sonuçlarını CSV indir", data=all_csv,
                file_name="logpilot_all_predictions.csv", mime="text/csv",
            )

    with evidence_tab:
        st.markdown("#### Block bazında ham log inceleme")
        if anomalies.empty:
            st.info("İncelenecek anomali bulunmuyor.")
        else:
            evidence_options = anomalies["block_id"].astype(str).tolist()
            evidence_selection = st.selectbox(
                "Log kanıtını görüntülemek için block seçin",
                options=list(range(len(evidence_options))),
                format_func=lambda index: evidence_options[index],
                key="logpilot_evidence_selection",
            )
            selected_block = evidence_options[evidence_selection]
            if st.button("Seçili block'un redakte edilmiş kanıtını getir", type="primary"):
                try:
                    _load_redacted_evidence(
                        predictor,
                        uploaded_file,
                        selected_block,
                        upload_sha256=upload_sha256,
                        selection_index=evidence_selection,
                    )
                except Exception:
                    _drop_cached_evidence(upload_sha256, evidence_selection)
                    st.error("Kanıt güvenli biçimde hazırlanamadı; ham log gösterilmedi.")

            safe_evidence = _cached_redacted_evidence(upload_sha256, evidence_selection)
            if safe_evidence is not None:
                st.markdown(f"**{safe_evidence.public_block_id} · Redakte edilmiş log kanıtı**")
                if safe_evidence.lines:
                    st.caption(f"{len(safe_evidence.lines)} redakte edilmiş satır gösteriliyor (blok başına en fazla 100).")
                    st.code("\n".join(safe_evidence.lines), language="text")
                else:
                    st.warning("Seçilen block için kanıt satırı bulunamadı.")
            else:
                st.caption("Kanıtı görüntülemek için bir block seçip butona basın.")

    with explanation_tab:
        st.markdown("#### Seçilen anomali için LLM destekli açıklama")
        st.caption(
            "LLM yalnızca seçilen anormal bloğun ham log kayıtlarını inceler. "
            "Sınıflandırıcının tahminini veya anomali skorunu değiştirmez."
        )
        if anomalies.empty:
            st.info("Açıklama üretmek için önce en az bir anormal blok tespit edilmelidir.")
        else:
            explanation_selection = st.selectbox(
                "Açıklanacak anormal blok",
                options=list(range(len(anomalies))),
                format_func=lambda index: str(anomalies.iloc[index]["block_id"]),
                key="logpilot_explanation_selection",
            )
            explanation_block = str(anomalies.iloc[explanation_selection]["block_id"])
            selected_prediction = anomalies.iloc[explanation_selection]
            info_col, score_col = st.columns(2)
            info_col.metric("Sınıflandırıcı kararı", "Anomaly")
            score_col.metric("Anomali skoru", f"{float(selected_prediction['anomaly_score']):.4f}")
            if st.button("Seçili blok için açıklama üret", type="primary", key="logpilot_explain_button"):
                st.session_state.pop("logpilot_explanation", None)
                try:
                    with st.spinner("Redakte edilmiş kanıt hazırlanıyor ve yerel LLM açıklama üretiyor..."):
                        # The evidence-only session cache deliberately contains no
                        # raw alias map. Re-extract this block for one short-lived
                        # shared redactor scope covering evidence and model output.
                        redactor = EvidenceRedactor()
                        try:
                            safe_evidence = _load_redacted_evidence(
                                predictor,
                                uploaded_file,
                                explanation_block,
                                upload_sha256=upload_sha256,
                                selection_index=explanation_selection,
                                redactor=redactor,
                            )
                            explanation = load_analyzer().explain_redacted_block(
                                evidence=safe_evidence,
                                prediction=int(selected_prediction["prediction"]),
                                anomaly_score=float(selected_prediction["anomaly_score"]),
                            )
                            explanation = _redact_model_explanation(
                                redactor, explanation
                            )
                            st.session_state["logpilot_explanation"] = {
                                "upload_sha256": upload_sha256,
                                "selection_index": explanation_selection,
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
                    st.error("Redakte edilmiş kanıtla açıklama üretilemedi; ham kanıt gönderilmedi.")

            explanation_state = st.session_state.get("logpilot_explanation")
            if (
                explanation_state
                and explanation_state.get("upload_sha256") == upload_sha256
                and explanation_state.get("selection_index") == explanation_selection
            ):
                result = explanation_state["result"]
                st.divider()
                st.markdown("##### Açıklama özeti")
                st.write(result["summary"])
                st.markdown("##### Olası nedenler")
                for item in result["possible_causes"]:
                    st.markdown(f"- {item}")
                st.markdown("##### Log kanıtları")
                if result["evidence"]:
                    for line in result["evidence"]:
                        st.code(line, language="text")
                else:
                    st.info("LLM belirli bir kanıt satırı seçmedi.")
                st.markdown("##### Önerilen inceleme adımları")
                for item in result["recommendations"]:
                    st.markdown(f"- {item}")
                if result["limitations"]:
                    st.markdown("##### Sınırlılıklar")
                    for item in result["limitations"]:
                        st.markdown(f"- {item}")
                confidence_labels = {"düşük": "Düşük", "orta": "Orta", "yüksek": "Yüksek"}
                st.metric("Kanıta göre sınırlandırılmış güven seviyesi", confidence_labels[result["confidence"]])
                if result["model_confidence"] != result["confidence"]:
                    st.caption(
                        f"Modelin ham güven beyanı: {confidence_labels[result['model_confidence']]}. "
                        "Gösterilen seviye, seçilen kanıt sayısına göre daha ihtiyatlı hale getirildi."
                    )
                st.warning(
                    "Bu açıklama olası nedenleri ve inceleme adımlarını sunar; "
                    "HDFS normal/anormal etiketi gerçek kök nedeni kanıtlamaz."
                )

    st.divider()
    st.markdown(
        '<div class="lp-note">LogPilot AI · HDFS block-level anomaly detection · '
        'Model tahmini ve log kanıtı ayrı değerlendirilmelidir.</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
