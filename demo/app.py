"""Streamlit demo for the SleepTCN graduation thesis."""

from __future__ import annotations

import hashlib
import html
import sys
import tempfile
from dataclasses import replace
from datetime import datetime
from pathlib import Path


WORKSPACE = Path(__file__).resolve().parents[1]
SRC = WORKSPACE / "src"
DEMO = WORKSPACE / "demo"
for folder in (SRC, DEMO):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import altair as alt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
import torch  # noqa: E402

from sleeptcn.demo import (  # noqa: E402
    EXPERIMENT_VARIANTS,
    STAGE_NAMES,
    DemoPrediction,
    DemoRecord,
    inspect_edf_demo,
    load_demo_hypnogram,
    load_demo_models,
    load_edf_demo_records,
    load_locked_prediction,
    load_processed_demo_record,
    predict_record,
    validate_asset_manifest,
)
from sleeptcn.demo_trace import NightTrace, trace_encoder, trace_night  # noqa: E402
from theatre import (  # noqa: E402
    night_view,
    pack_night,
    pack_prediction,
    pack_trace,
    recording_starts,
)


ASSET_ROOT = WORKSPACE / "demo/assets"
PROCESSED_ROOT = WORKSPACE / "data/processed"
REFERENCE_VARIANT_ROOT = PROCESSED_ROOT / "filtered_v2"
SAMPLE_RECORDS = ("SC4412E", "SC4612E", "SC4601E", "SC4331F")
MODEL_NAMES = {"E3": "Lọc+cắt", "E0": "Đối chứng"}
MODEL_SUMMARIES = {
    "E3": "ResNet-1D và TCN, tín hiệu lọc 0,5–30 Hz",
    "E0": "15 CNN và BiLSTM, tín hiệu gốc",
}
STAGE_COLORS = {
    "W": "#F2B84B",
    "N1": "#93CFF2",
    "N2": "#4F9BD9",
    "N3": "#5B5BE6",
    "REM": "#E0607A",
}
STAGE_DESCRIPTIONS = {
    "W": "Thức",
    "N1": "Ngủ nông",
    "N2": "Ngủ ổn định",
    "N3": "Ngủ sâu",
    "REM": "REM",
}
STAGE_LEVELS = {"W": 5, "REM": 4, "N1": 3, "N2": 2, "N3": 1}


st.set_page_config(
    page_title="SleepTCN Explorer",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    @font-face { font-family: Archivo; font-weight: 100 900; font-stretch: 62% 125%; font-display: block;
      src: url(component/theatre.sleeptcn_night/fonts/archivo-latin-wdth-normal.woff2) format("woff2"); }
    @font-face { font-family: Archivo; font-weight: 100 900; font-stretch: 62% 125%; font-display: block;
      src: url(component/theatre.sleeptcn_night/fonts/archivo-latin-ext-wdth-normal.woff2) format("woff2");
      unicode-range: U+0100-02BA, U+1E00-1E9F, U+1EF2-1EFF, U+2C60-2C7F; }
    @font-face { font-family: Archivo; font-weight: 100 900; font-stretch: 62% 125%; font-display: block;
      src: url(component/theatre.sleeptcn_night/fonts/archivo-vietnamese-wdth-normal.woff2) format("woff2");
      unicode-range: U+0102-0103, U+0110-0111, U+0128-0129, U+0168-0169, U+01A0-01A1, U+01AF-01B0,
        U+0300-0301, U+0303-0304, U+0308-0309, U+0323, U+0329, U+1EA0-1EF9, U+20AB; }

    #MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] { display: none; }
    header[data-testid="stHeader"] { display: none; }
    .stApp, .stApp button, .stApp input, .stApp label, .stApp p, .stApp div:not([data-testid="stIconMaterial"]) {
      font-family: Archivo, sans-serif; }
    .block-container { max-width: none; padding: 0 0 3rem; }
    [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] { gap: 0; }

    button[data-testid="stBaseButton-primary"] p { color: #0B112B; font-weight: 680; }
    .st-key-bar { min-height: 58px; padding: .55rem 1.5rem; background: #0B112B; }
    .wordmark { color: #F3F6FF; font-size: 1.3rem; font-weight: 640; font-stretch: 112%; line-height: 1.1; }
    .wordmark-note { color: #A9B4D8; font-size: .82rem; line-height: 1.3; }

    iframe[title="theatre.sleeptcn_night"] {
      display: block; width: 100%; height: calc(100vh - 66px) !important; min-height: 560px; border: 0;
    }
    .st-key-upload iframe[title="theatre.sleeptcn_night"] { width: 100vw; max-width: none; margin: 1.2rem 0 0 calc(50% - 50vw); }
    .st-key-details, .st-key-upload { max-width: 1240px; margin: 0 auto; padding: 2.2rem 1.5rem 0; }

    .sec-head { display: flex; align-items: baseline; gap: .8rem; margin: 1.9rem 0 .5rem; }
    .sec-title { color: #F3F6FF; font-size: 1.3rem; font-weight: 620; font-stretch: 108%; }
    .sec-badge { color: #A9B4D8; font-size: .92rem; }

    .epoch-card { border-left: 6px solid #A9B4D8; padding: .1rem 0 .1rem .95rem; margin: .2rem 0 1rem; }
    .epoch-card-label, .epoch-card-meta { color: #A9B4D8; font-size: .9rem; }
    .epoch-card-value { color: #F3F6FF; font-size: 1.55rem; font-weight: 640; font-stretch: 108%; }
    .demo-footer { margin-top: 2.2rem; color: #A9B4D8; font-size: .88rem; }
    @media (max-width: 900px) { .wordmark-note { display: none; } }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def cached_processed_record_variant(path: str, variant: str) -> DemoRecord:
    return load_processed_demo_record(Path(path), variant)


@st.cache_resource(show_spinner="Đang xác minh mô hình…")
def cached_asset_manifest() -> dict:
    return validate_asset_manifest(ASSET_ROOT)


@st.cache_data(show_spinner=False)
def cached_locked_prediction(experiment_id: str, record: DemoRecord) -> DemoPrediction:
    return load_locked_prediction(
        ASSET_ROOT,
        experiment_id,
        record,
        validated_manifest=cached_asset_manifest(),
    )


def _with_temporary_edf(data: bytes, filename: str, function):
    suffix = Path(filename).suffix or ".edf"
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as handle:
            temporary_path = Path(handle.name)
            handle.write(data)
        return function(temporary_path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


@st.cache_data(show_spinner=False)
def cached_edf_inspection(data: bytes, filename: str) -> dict:
    return _with_temporary_edf(data, filename, inspect_edf_demo)


@st.cache_data(show_spinner=False)
def cached_hypnogram(
    data: bytes, filename: str, inspection: dict, signal_filename: str
) -> np.ndarray:
    return _with_temporary_edf(
        data,
        filename,
        lambda path: load_demo_hypnogram(path, inspection, signal_filename, filename),
    )


@st.cache_data(show_spinner=False)
def cached_uploaded_records(data: bytes, filename: str) -> dict[str, DemoRecord]:
    loaded = _with_temporary_edf(data, filename, load_edf_demo_records)
    return {
        experiment_id: DemoRecord(
            record_key=Path(filename).stem,
            x=record.x,
            labels=None,
            original_epoch_index=record.original_epoch_index,
            source=record.source,
            note=record.note,
            data_variant=record.data_variant,
        )
        for experiment_id, record in loaded.items()
    }


@st.cache_resource(show_spinner=False)
def cached_models(experiment_id: str, device: str):
    return load_demo_models(
        ASSET_ROOT,
        experiment_id,
        device,
        validated_manifest=cached_asset_manifest(),
    )


@st.cache_data(show_spinner=False)
def cached_starts() -> dict[str, datetime]:
    return recording_starts(WORKSPACE / "data/manifests/edf_metadata_audit.csv")


@st.cache_data(show_spinner=False)
def cached_night(record: DemoRecord, start: datetime | None) -> tuple[dict, bytes]:
    return pack_night(record, start)


@st.cache_data(show_spinner=False, max_entries=8)
def cached_trace(experiment_id: str, record: DemoRecord, device: str) -> NightTrace:
    return trace_night(record, cached_models(experiment_id, device))


def show_night(
    model: str,
    record: DemoRecord,
    display_record: DemoRecord,
    prediction: DemoPrediction,
    *,
    start: datetime | None,
    identity: str,
) -> None:
    """The animated night. Every number it draws comes from the arrays passed here."""

    night_meta, night_bytes = cached_night(display_record, start)
    prediction_meta, prediction_bytes = pack_prediction(prediction, record.labels)
    asked = st.session_state.get("night") or {}
    trace_meta, trace_bytes, trace_error = None, b"", None
    if asked.get("night") == identity and asked.get("inspect") is not None:
        position = int(asked["inspect"])
        device = "cuda" if torch.cuda.is_available() else "cpu"
        try:
            trace = cached_trace(model, record, device)
            if prediction.predicted[position] >= 0 and not np.allclose(
                trace.probabilities[position], prediction.probabilities[position], atol=1e-3
            ):
                raise ValueError("Kích hoạt vừa tính không khớp dự đoán đang hiển thị.")
            scale = 1.0 if record.data_variant == "paper_raw_v1" else 100.0
            trace_meta, trace_bytes = pack_trace(
                trace,
                trace_encoder(record, cached_models(model, device), position),
                record.x[position],
                position,
                scale,
            )
        except (FileNotFoundError, OSError, RuntimeError, ValueError) as error:
            trace_error = str(error)
    night_view(
        key="night",
        night_id=identity,
        prediction_id=f"{identity}:{model}:{record.labels is not None}",
        model_name=MODEL_NAMES[model],
        model_summary=MODEL_SUMMARIES[model],
        record_name=record.record_key,
        stage_colors=list(STAGE_COLORS.values()),
        night=night_meta,
        # A request about this night proves the browser already holds its signal.
        night_bytes=b"" if asked.get("night") == identity else night_bytes,
        prediction=prediction_meta,
        prediction_bytes=prediction_bytes,
        trace=trace_meta,
        trace_bytes=trace_bytes,
        trace_error=trace_error,
    )


def stage_name(value: int) -> str:
    return STAGE_NAMES[value] if 0 <= value <= 4 else "Bỏ qua"


def stage_label(stage: str) -> str:
    description = STAGE_DESCRIPTIONS[stage]
    return stage if description == stage else f"{description} ({stage})"


def format_duration(epoch_count: int) -> str:
    minutes = epoch_count * 0.5
    if minutes >= 60:
        return f"{minutes / 60:.1f} giờ ({minutes:.0f} phút)"
    return f"{minutes:.0f} phút"


def brand() -> None:
    st.markdown(
        '<div class="wordmark">SleepTCN Explorer</div>'
        '<div class="wordmark-note">Một đêm ngủ qua một kênh EEG Fpz-Cz</div>',
        unsafe_allow_html=True,
    )


def section_header(title: str, badge: str | None = None) -> None:
    badge_html = f'<span class="sec-badge">{html.escape(badge)}</span>' if badge else ""
    st.markdown(
        f'<div class="sec-head"><span class="sec-title">{html.escape(title)}</span>{badge_html}</div>',
        unsafe_allow_html=True,
    )


def record_stage_summary(stages: np.ndarray) -> pd.DataFrame:
    valid_labels = stages[stages >= 0]
    counts = np.bincount(valid_labels, minlength=len(STAGE_NAMES))
    total = int(counts.sum())
    return pd.DataFrame(
        {
            "Giai đoạn": list(STAGE_NAMES),
            "Số đoạn": counts.astype(int),
            "Phút": counts.astype(float) * 0.5,
            "Tỷ lệ": counts / total if total else np.zeros(len(STAGE_NAMES)),
        }
    )


def stage_distribution_chart(summary: pd.DataFrame) -> alt.Chart:
    bars = alt.Chart(summary).mark_bar(cornerRadiusEnd=5, size=26).encode(
        y=alt.Y("Giai đoạn:N", sort=list(STAGE_NAMES), title=None),
        x=alt.X("Số đoạn:Q", title="Số đoạn (30 giây)", scale=alt.Scale(zero=True)),
        color=alt.Color(
            "Giai đoạn:N",
            scale=alt.Scale(domain=list(STAGE_COLORS), range=list(STAGE_COLORS.values())),
            legend=None,
        ),
        tooltip=[
            alt.Tooltip("Giai đoạn:N"),
            alt.Tooltip("Số đoạn:Q", format=".0f"),
            alt.Tooltip("Phút:Q", format=".1f"),
            alt.Tooltip("Tỷ lệ:Q", format=".1%"),
        ],
    )
    labels = bars.mark_text(align="left", baseline="middle", dx=5, color="#F3F6FF").encode(
        text=alt.Text("Số đoạn:Q", format=".0f")
    )
    return (bars + labels).properties(height=210).configure_view(stroke=None)


def sleep_timeline_chart(
    record: DemoRecord, stages: np.ndarray, label_source: str
) -> alt.Chart:
    positions = np.flatnonzero(stages >= 0)
    frame = pd.DataFrame(
        {
            "minute": record.original_epoch_index[positions].astype(float) * 0.5,
            "minute_end": record.original_epoch_index[positions].astype(float) * 0.5 + 0.5,
            "stage": [stage_name(int(value)) for value in stages[positions]],
            "band_low": [STAGE_LEVELS[stage_name(int(value))] - 0.36 for value in stages[positions]],
            "band_high": [STAGE_LEVELS[stage_name(int(value))] + 0.36 for value in stages[positions]],
            "epoch": record.original_epoch_index[positions].astype(int),
            "lane": label_source,
        }
    )
    zoom = alt.selection_interval(bind="scales", encodings=["x"])
    segments = (
        alt.Chart(frame)
        .mark_rect()
        .encode(
            x=alt.X("minute:Q", title="Thời gian (phút)", scale=alt.Scale(zero=False, nice=False)),
            x2="minute_end:Q",
            y=alt.Y(
                "band_high:Q",
                title=None,
                scale=alt.Scale(domain=[0.3, 5.4]),
                axis=alt.Axis(
                    values=[1, 2, 3, 4, 5],
                    labelExpr="datum.value === 5 ? 'W' : datum.value === 4 ? 'REM' : datum.value === 3 ? 'N1' : datum.value === 2 ? 'N2' : 'N3'",
                    labelFontWeight="bold",
                    labelPadding=8,
                ),
            ),
            y2="band_low:Q",
            color=alt.Color(
                "stage:N",
                scale=alt.Scale(domain=list(STAGE_COLORS), range=list(STAGE_COLORS.values())),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("minute:Q", title="Phút", format=".1f"),
                alt.Tooltip("epoch:Q", title="Chỉ số đoạn gốc", format=".0f"),
                alt.Tooltip("stage:N", title="Giai đoạn"),
            ],
        )
    )
    return (
        segments.add_params(zoom)
        .properties(height=230)
        .configure_view(stroke=None)
        .configure_axis(gridColor="#27315C", labelColor="#A9B4D8", titleColor="#A9B4D8")
    )


def eeg_chart(record: DemoRecord, position: int) -> alt.Chart:
    scale = 1.0 if record.data_variant == "paper_raw_v1" else 100.0
    signal = record.x[position] * scale
    frame = pd.DataFrame({"second": np.arange(3000) / 100.0, "amplitude_uv": signal})
    zoom = alt.selection_interval(bind="scales", encodings=["x"])
    return (
        alt.Chart(frame)
        .mark_line(color="#F3F6FF", strokeWidth=1)
        .encode(
            x=alt.X("second:Q", title="Giây"),
            y=alt.Y("amplitude_uv:Q", title="Biên độ (µV)"),
            tooltip=[
                alt.Tooltip("second:Q", title="Giây", format=".2f"),
                alt.Tooltip("amplitude_uv:Q", title="µV", format=".1f"),
            ],
        )
        .add_params(zoom)
        .properties(height=235)
        .configure_view(stroke=None)
    )


def epoch_stage_html(
    record: DemoRecord,
    stages: np.ndarray,
    position: int,
    label_source: str,
    confidence: float | None = None,
) -> str:
    stage = stage_name(int(stages[position]))
    if stage == "Bỏ qua":
        return (
            '<div class="epoch-card" style="border-left-color:#A9B4D8">'
            f'<div class="epoch-card-label">{html.escape(label_source)}</div>'
            '<div class="epoch-card-value">Không có nhãn</div>'
            '<div class="epoch-card-meta">Bỏ khỏi thống kê</div></div>'
        )
    minute = record.original_epoch_index[position] * 0.5
    meta = f"Phút {minute:g}–{minute + 0.5:g}"
    if confidence is not None:
        meta += f", xác suất {confidence:.0%}"
    return (
        f'<div class="epoch-card" style="border-left-color:{STAGE_COLORS[stage]}">'
        f'<div class="epoch-card-label">{html.escape(label_source)}</div>'
        f'<div class="epoch-card-value">{stage_label(stage)}</div>'
        f'<div class="epoch-card-meta">{meta}</div></div>'
    )


def render_stage_record(
    record: DemoRecord,
    stages: np.ndarray,
    label_source: str,
    *,
    slider_key: str,
    display_record: DemoRecord | None = None,
    probabilities: np.ndarray | None = None,
    compare_labels: bool = False,
) -> None:
    if len(stages) != len(record.x):
        st.error("Số dự đoán không khớp số đoạn của bản ghi.")
        return
    if probabilities is not None and probabilities.shape != (len(record.x), len(STAGE_NAMES)):
        st.error("Bảng xác suất không khớp số đoạn hoặc số lớp dự đoán.")
        return
    display_record = display_record or record
    if (
        len(display_record.x) != len(record.x)
        or not np.array_equal(display_record.original_epoch_index, record.original_epoch_index)
    ):
        st.error("Tín hiệu EEG hiển thị không khớp vị trí thời gian của dự đoán.")
        return

    summary = record_stage_summary(stages)
    valid_epochs = int((stages >= 0).sum())
    c1, c2, c3 = st.columns(3)
    c1.metric("Bản ghi", record.record_key)
    c2.metric("Thời lượng", format_duration(valid_epochs))
    c3.metric("Số đoạn (30 s)", f"{valid_epochs:,}")

    section_header("Phân bố giai đoạn ngủ", label_source)
    chart_col, table_col = st.columns([1.1, 0.9])
    with chart_col:
        st.altair_chart(stage_distribution_chart(summary), width="stretch")
    with table_col:
        st.dataframe(
            summary.style.format({"Phút": "{:.1f}", "Tỷ lệ": "{:.1%}"}),
            width="stretch",
            hide_index=True,
        )

    section_header("Hypnogram toàn đêm", label_source)
    st.altair_chart(sleep_timeline_chart(record, stages, label_source), width="stretch")

    section_header("Sóng EEG 30 giây")
    valid_positions = np.flatnonzero(stages >= 0)
    if len(valid_positions) == 0:
        st.info("Bản ghi không có đoạn phù hợp để hiển thị.")
        return

    show_compare = bool(compare_labels and record.labels is not None)
    if show_compare:
        f_col1, f_col2, f_col3 = st.columns([1.0, 1.0, 1.4], vertical_alignment="bottom")
    else:
        f_col1, f_col3 = st.columns([1.0, 1.8], vertical_alignment="bottom")
        f_col2 = None

    with f_col1:
        stage_filter = st.selectbox(
            "Giai đoạn",
            ["Tất cả", *STAGE_NAMES],
            format_func=lambda v: v if v == "Tất cả" else stage_label(v),
            key=f"{slider_key}_stage_filter",
        )
    positions = (
        valid_positions
        if stage_filter == "Tất cả"
        else np.flatnonzero(stages == STAGE_NAMES.index(stage_filter))
    )

    comparison = "Tất cả"
    if show_compare and f_col2 is not None:
        with f_col2:
            comparison = st.selectbox(
                "Đối chiếu chuyên gia",
                ["Tất cả", "Dự đoán đúng", "Dự đoán sai"],
                key=f"{slider_key}_comparison",
            )
        if comparison != "Tất cả":
            eligible = record.labels[positions] >= 0
            matches = stages[positions] == record.labels[positions]
            positions = positions[eligible & (matches if comparison == "Dự đoán đúng" else ~matches)]

    if len(positions) == 0:
        st.info("Không có đoạn phù hợp với bộ lọc.")
        return

    if len(positions) == 1:
        selection = 1
        auto_note = " (chọn tự động)"
    else:
        with f_col3:
            selection = st.slider(
                "Chọn đoạn",
                min_value=1,
                max_value=len(positions),
                value=(len(positions) + 1) // 2,
                step=1,
                key=f"{slider_key}_epoch_{stage_filter}_{comparison}",
            )
        auto_note = ""

    position = int(positions[selection - 1])
    confidence = (
        float(probabilities[position, int(stages[position])])
        if probabilities is not None
        else None
    )
    st.caption(
        f"Đoạn {selection}/{len(positions)}{auto_note}, chỉ số đoạn gốc {int(record.original_epoch_index[position])}"
    )

    signal_col, stage_col = st.columns([1.45, 0.55])
    with signal_col:
        st.altair_chart(eeg_chart(display_record, position), width="stretch")
    with stage_col:
        st.markdown(
            epoch_stage_html(record, stages, position, label_source, confidence),
            unsafe_allow_html=True,
        )
        if show_compare and record.labels is not None:
            actual = int(record.labels[position])
            if actual < 0:
                st.info("Đoạn này không có nhãn chuyên gia hợp lệ.")
            else:
                st.markdown(
                    epoch_stage_html(record, record.labels, position, "Nhãn chuyên gia"),
                    unsafe_allow_html=True,
                )
                if actual == int(stages[position]):
                    st.success("Dự đoán khớp nhãn chuyên gia.")
                else:
                    st.warning("Dự đoán khác nhãn chuyên gia.")

    st.markdown(
        '<div class="demo-footer">Công cụ trực quan hóa nghiên cứu, EEG gốc Fpz-Cz 100 Hz. Không phải hệ thống chẩn đoán lâm sàng.</div>',
        unsafe_allow_html=True,
    )


def render_uploaded_record_explorer(selected_model: str | None = None) -> None:
    if selected_model is None:
        model_col, _ = st.columns([1, 2])
        with model_col:
            model = st.segmented_control(
                "Mô hình",
                list(MODEL_NAMES),
                format_func=MODEL_NAMES.get,
                default="E3",
                key="uploaded_model",
                width="stretch",
            )
    else:
        model = selected_model
    if model is None:
        st.info("Chọn một mô hình để tiếp tục.")
        return

    uploaded = st.file_uploader("Tải tệp EEG (.edf)", type=["edf", "rec"])
    if uploaded is None:
        st.caption(f"Yêu cầu kênh EEG Fpz–Cz, 100 Hz, đơn vị µV. Mô hình: {MODEL_NAMES[model]}.")
        return

    payload = uploaded.getvalue()
    try:
        inspection = cached_edf_inspection(payload, uploaded.name)
    except (OSError, RuntimeError, ValueError):
        st.error("Không đọc được tệp EDF. Vui lòng chọn tệp EEG hợp lệ.")
        return
    if not inspection["ready"]:
        st.error("EDF không đạt yêu cầu (cần EEG Fpz–Cz, 100 Hz, µV, tối thiểu 1 đoạn 30 s).")
        return

    ann_col, run_col = st.columns([1.4, 0.6], vertical_alignment="bottom")
    with ann_col:
        annotation_file = st.file_uploader(
            "Nhãn chuyên gia, tùy chọn (.edf)",
            type=["edf"],
            key="expert_hypnogram",
            help="Tệp Hypnogram.edf đi kèm; chỉ dùng để đối chiếu sau suy luận.",
        )
    expert_labels = None
    if annotation_file is not None:
        try:
            expert_labels = cached_hypnogram(
                annotation_file.getvalue(), annotation_file.name, inspection, uploaded.name
            )
        except ValueError as error:
            st.error(f"Không thể đối chiếu nhãn: {error}")
            return
        except (OSError, RuntimeError):
            st.error("Không đọc được tệp nhãn Hypnogram EDF.")
            return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if inspection["trailing_samples"]:
        st.warning(f"Bỏ {inspection['trailing_samples']:,} mẫu cuối chưa đủ 30 giây.")

    digest = hashlib.sha256(payload).hexdigest()
    run_key = f"{digest}:{model}:{device}"
    with run_col:
        run_clicked = st.button("Phân tích bản ghi", type="primary", width="stretch")

    if run_clicked:
        st.session_state.pop("simple_edf_result", None)
        try:
            with st.spinner(f"Đang chạy mô hình {MODEL_NAMES[model]}…"):
                records = cached_uploaded_records(payload, uploaded.name)
                record = records[model]
                display_record = records["E0"]
                prediction = predict_record(record, cached_models(model, device))
            st.session_state["simple_edf_result"] = (
                run_key,
                record,
                display_record,
                prediction,
            )
        except (FileNotFoundError, OSError, RuntimeError, ValueError) as error:
            st.error(f"Không thể hoàn tất suy luận với mô hình {MODEL_NAMES[model]}.")
            st.caption(str(error))
            return

    stored = st.session_state.get("simple_edf_result")
    if not stored or len(stored) != 4 or stored[0] != run_key:
        st.caption(f"Sẵn sàng: {inspection['complete_epochs']:,} đoạn, mô hình {MODEL_NAMES[model]}, chạy trên {device.upper()}")
        return

    _, record, display_record, prediction = stored
    st.caption(
        f"Đã chạy trực tiếp mô hình {MODEL_NAMES[model]} trên {device.upper()}, suy luận {prediction.elapsed_seconds:.2f} s"
    )

    compare_labels = False
    if expert_labels is not None:
        # Labels are attached only AFTER inference, never passed to predict_record.
        record = replace(record, labels=expert_labels)
        valid = expert_labels >= 0
        accuracy = float(np.mean(prediction.predicted[valid] == expert_labels[valid]))
        m_col, t_col = st.columns([1, 2], vertical_alignment="center")
        with m_col:
            st.metric("Tỷ lệ khớp nhãn chuyên gia", f"{accuracy:.1%}")
        with t_col:
            compare_labels = st.checkbox(
                "Đối chiếu với nhãn chuyên gia", value=True, key="uploaded_compare_labels"
            )

    show_night(
        model,
        record,
        display_record,
        prediction,
        start=datetime.fromisoformat(inspection["start_datetime"]),
        identity=f"upload:{digest[:16]}",
    )
    render_stage_record(
        record,
        prediction.predicted,
        f"Dự đoán của {MODEL_NAMES[model]}",
        slider_key=f"uploaded_{model}_{digest[:12]}",
        display_record=display_record,
        probabilities=prediction.probabilities,
        compare_labels=compare_labels,
    )


def render_sleep_record_explorer() -> None:
    paths = {path.stem: path for path in sorted(REFERENCE_VARIANT_ROOT.glob("*.npz"))}
    suggested = [key for key in SAMPLE_RECORDS if key in paths]
    with st.container(key="bar"):
        name_col, src_col, rec_col, mod_col = st.columns(
            [1.5, 1.0, 0.8, 1.0], vertical_alignment="center", gap="medium"
        )
        with name_col:
            brand()
        with src_col:
            source = st.segmented_control(
                "Nguồn",
                ["Bản ghi mẫu", "Tải EDF"],
                default="Bản ghi mẫu",
                label_visibility="collapsed",
                width="stretch",
            )
        with mod_col:
            model = st.segmented_control(
                "Mô hình",
                list(MODEL_NAMES),
                format_func=MODEL_NAMES.get,
                default="E3",
                key="selected_model",
                label_visibility="collapsed",
                width="stretch",
            )
        selected_key = None
        if source != "Tải EDF" and paths:
            with rec_col:
                selected_key = st.selectbox(
                    "Bản ghi Sleep-EDF",
                    suggested or list(paths),
                    format_func=lambda key: f"Bản ghi {key}",
                    label_visibility="collapsed",
                )

    if model is None:
        st.info("Chọn một mô hình để tiếp tục.")
        return
    if source == "Tải EDF":
        with st.container(key="upload"):
            render_uploaded_record_explorer(selected_model=model)
        return
    if selected_key is None:
        st.error("Không tìm thấy bản ghi trong data/processed/filtered_v2.")
        return

    variant = EXPERIMENT_VARIANTS[model]
    model_path = PROCESSED_ROOT / variant / f"{selected_key}.npz"
    if not model_path.is_file():
        st.error(f"Không tìm thấy dữ liệu {variant} cho {selected_key}.")
        return
    raw_path = PROCESSED_ROOT / "paper_raw_v1" / f"{selected_key}.npz"
    if not raw_path.is_file():
        st.error(f"Không tìm thấy EEG gốc cho {selected_key}.")
        return

    record = cached_processed_record_variant(str(model_path), variant)
    display_record = cached_processed_record_variant(str(raw_path), "paper_raw_v1")
    try:
        prediction = cached_locked_prediction(model, record)
    except (FileNotFoundError, ValueError) as error:
        st.error("Không nạp được kết quả dự đoán mẫu.")
        st.code(
            "python scripts/prepare_demo_assets.py --ref run-in-docker --fold 0 --seed 123",
            language="powershell",
        )
        st.caption(str(error))
        return

    show_night(
        model,
        record,
        display_record,
        prediction,
        start=cached_starts().get(selected_key),
        identity=f"sample:{selected_key}",
    )
    with st.container(key="details"):
        section_header("Tra cứu từng đoạn", f"dự đoán lưu sẵn của {MODEL_NAMES[model]} trên {selected_key}")
        compare_labels = st.checkbox("Đối chiếu với nhãn chuyên gia", value=False)
        render_stage_record(
            record,
            prediction.predicted,
            f"Dự đoán của {MODEL_NAMES[model]}",
            slider_key=f"sample_{model}_{record.record_key}",
            display_record=display_record,
            probabilities=prediction.probabilities,
            compare_labels=compare_labels,
        )
    # Warm the activations now, so the first look inside the model opens at once.
    cached_trace(model, record, "cuda" if torch.cuda.is_available() else "cpu")


render_sleep_record_explorer()
