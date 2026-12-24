"""Streamlit demo for the SleepTCN graduation thesis."""

from __future__ import annotations

import hashlib
import html
import importlib.util
import sys
import tempfile
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]
SRC = WORKSPACE / "src"
DEMO = WORKSPACE / "demo"
for folder in (SRC, DEMO):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))
if importlib.util.find_spec("pyedflib") is None:
    sys.path.append(str(DEMO / "compat"))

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
# The model names on screen, by language. Keys are the internal configuration codes.
MODEL_NAMES = {"E3": ("Lọc+cắt", "Filter+clip"), "E0": ("Đối chứng", "Baseline")}
# Measured: one fold model, one CPU thread, a 932-epoch night, inference only (thesis, whole-night CPU table).
EPOCHS_PER_SECOND = {"E3": 676, "E0": 216}
STAGE_COLORS = {
    "W": "#F0AE3C",
    "N1": "#A3CDEB",
    "N2": "#4A90D6",
    "N3": "#1E3F86",
    "REM": "#B93C78",
}
# English for the messages that the EDF reader raises in Vietnamese.
READER_MESSAGES_EN = {
    "Số lượng chú giải hoặc số đoạn tín hiệu không hợp lệ.": "The number of annotations or signal epochs is invalid.",
    "Tệp chứa chú giải không thuộc bộ nhãn Sleep-EDF được hỗ trợ.": "The file contains annotations outside the supported Sleep-EDF label set.",
    "Thời điểm hoặc thời lượng chú giải không hợp lệ.": "An annotation has an invalid onset or duration.",
    "Các chú giải bị chồng lấn hoặc không theo thứ tự thời gian.": "Annotations overlap or are not in chronological order.",
    "Chú giải không khớp ranh giới đoạn 30 giây; không tự làm tròn hoặc dịch nhãn.": "Annotations do not align with 30 s epoch boundaries; labels are never rounded or shifted.",
    "Không có nhãn chuyên gia hợp lệ trong khoảng thời gian của tín hiệu.": "There are no valid expert labels within the duration of the signal.",
    "Mã bản ghi trong tên tệp EEG và tệp nhãn không khớp. Hãy chọn đúng cặp PSG và Hypnogram.": "The recording codes in the EEG and label file names differ. Choose a matching PSG and Hypnogram pair.",
    "Thời điểm bắt đầu của tệp nhãn và EEG không khớp. Ứng dụng không tự dịch thời gian.": "The label file and the EEG start at different times. The application never shifts time stamps.",
}
STAGE_LEVELS = {"W": 5, "REM": 4, "N1": 3, "N2": 2, "N3": 1}


def tr(vietnamese: str, english: str) -> str:
    """The wording in the language chosen on screen."""

    return english if st.session_state.get("choice", {}).get("lang") == "en" else vietnamese


def model_name(key: str) -> str:
    return tr(*MODEL_NAMES[key])


st.set_page_config(
    page_title="SleepTCN",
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

    button[data-testid="stBaseButton-primary"] p { color: #FFFFFF; font-weight: 680; }
    .st-key-bar { padding: 1.1rem 1.75rem; background: #FFFFFF; }
    .wordmark { color: #121A3A; font-size: 1.75rem; font-weight: 780; letter-spacing: -.01em; line-height: 1.1; }
    .stApp button[data-testid^="stBaseButton-"] { border: 0; border-radius: 0; min-height: 42px; background: #E3E9F5; color: #121A3A; }
    .stApp button[data-testid^="stBaseButton-"]:hover { background: #D3DCEF; color: #121A3A; }
    .stApp button[data-testid="stBaseButton-primary"] { background: #121A3A; color: #FFFFFF; }
    .stApp button[data-testid="stBaseButton-primary"]:hover { background: #27356F; color: #FFFFFF; }
    .stApp button[role="radio"] { border: 0; border-radius: 0; min-height: 42px; background: #E3E9F5; color: #121A3A; }
    .stApp button[role="radio"][aria-checked="true"] { background: #121A3A; }
    .stApp button[role="radio"][aria-checked="true"] p { color: #FFFFFF; font-weight: 660; }
    .stApp .st-key-bar button[data-testid="stBaseButton-tertiary"] { background: none; color: #A9B3CF; }
    .stApp .st-key-bar button[data-testid="stBaseButton-tertiary"]:hover { color: #121A3A; }
    [data-testid="stFileUploaderDropzone"] { border-radius: 0; background: #FFFFFF; }

    iframe[title="theatre.sleeptcn_night"] {
      display: block; width: 100%; height: 100vh !important; min-height: 560px; border: 0;
    }
    .st-key-upload iframe[title="theatre.sleeptcn_night"] { width: 100vw; max-width: none; margin: 1.2rem 0 0 calc(50% - 50vw); }
    .st-key-details, .st-key-upload { max-width: 1240px; margin: 0 auto; padding: 2.2rem 1.5rem 0; }

    .sec-head { display: flex; align-items: baseline; gap: .8rem; margin: 1.9rem 0 .5rem; }
    .sec-title { color: #121A3A; font-size: 1.3rem; font-weight: 620; font-stretch: 108%; }
    .sec-badge { color: #55608A; font-size: .92rem; }

    .epoch-card { border-left: 6px solid #55608A; padding: .1rem 0 .1rem .95rem; margin: .2rem 0 1rem; }
    .epoch-card-label, .epoch-card-meta { color: #55608A; font-size: .9rem; }
    .epoch-card-value { color: #121A3A; font-size: 1.55rem; font-weight: 640; font-stretch: 108%; }
    .demo-footer { margin-top: 2.2rem; color: #55608A; font-size: .88rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def cached_processed_record_variant(path: str, variant: str) -> DemoRecord:
    return load_processed_demo_record(Path(path), variant)


@st.cache_resource(show_spinner=tr("Đang xác minh mô hình…", "Verifying the model…"))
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
def cached_hypnogram(data: bytes, filename: str, inspection: dict, signal_filename: str) -> np.ndarray:
    return _with_temporary_edf(
        data,
        filename,
        lambda path: load_demo_hypnogram(path, inspection, signal_filename, filename),
    )


@st.cache_data(show_spinner=False, max_entries=2)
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
def cached_nights(keys: tuple[str, ...]) -> list[dict]:
    """What the night picker draws: each sample night's start time and expert stages, one digit per epoch."""

    nights = []
    for key in keys:
        with np.load(REFERENCE_VARIANT_ROOT / f"{key}.npz") as archive:
            stages = "".join(str(int(v)) if 0 <= v <= 4 else "-" for v in archive["y"])
            first = int(archive["original_epoch_index"][0])
        start = cached_starts().get(key)
        start = start and start + timedelta(seconds=30 * first)
        nights.append({"key": key, "start": start and f"{start:%H:%M}", "stages": stages})
    return nights


@st.cache_data(show_spinner=False, max_entries=6)
def cached_night(record: DemoRecord, start: datetime | None) -> tuple[dict, bytes]:
    return pack_night(record, start)


@st.cache_data(show_spinner=False, max_entries=8)
def cached_trace(experiment_id: str, record: DemoRecord, device: str) -> NightTrace:
    return trace_night(record, cached_models(experiment_id, device))


def show_night(
    focus: str,
    records: dict[str, DemoRecord],
    predictions: dict[str, DemoPrediction],
    display_record: DemoRecord,
    *,
    start: datetime | None,
    identity: str,
    nights: list[dict],
    opening: bool = False,
) -> None:
    """The comparison view. Every number it draws comes from the arrays passed here.

    ``predictions`` holds one or both models; all of them scored the same epochs.
    """

    order = [model for model in MODEL_NAMES if model in predictions]
    labels = records[focus].labels
    night_meta, night_bytes = cached_night(display_record, start)
    packed = [pack_prediction(predictions[model], labels) for model in order]
    asked = st.session_state.get("night") or {}
    traces, trace_error = [], None
    if asked.get("night") == identity and asked.get("inspect") is not None:
        position = int(asked["inspect"])
        try:
            traces = [
                pack_epoch_trace(model, records[model], predictions[model], position, index)
                for index, model in enumerate(order)
            ]
        except (FileNotFoundError, OSError, RuntimeError, ValueError) as error:
            traces, trace_error = [], str(error)
    marks = "".join(hashlib.sha256(blob).hexdigest()[:12] for _, blob in packed)
    night_view(
        key="night",
        night_id=identity,
        result_id=f"{identity}:{'+'.join(order)}:{marks}",
        focus=focus,
        nights=nights,
        opening=opening,
        rate=EPOCHS_PER_SECOND,
        record_name=display_record.record_key,
        lang=tr("vi", "en"),
        stage_colors=list(STAGE_COLORS.values()),
        night=night_meta,
        # A request about this night proves the browser already holds its signal.
        night_bytes=b"" if asked.get("night") == identity else night_bytes,
        models=[{"key": model, **meta} for model, (meta, _) in zip(order, packed)],
        traces=[meta for meta, _ in traces],
        trace_error=trace_error,
        **{f"result_bytes_{index}": blob for index, (_, blob) in enumerate(packed)},
        **{f"trace_bytes_{index}": blob for index, (_, blob) in enumerate(traces)},
    )


def pack_epoch_trace(
    model: str, record: DemoRecord, prediction: DemoPrediction, position: int, index: int
) -> tuple[dict, bytes]:
    """Real activations of one epoch, refused if they do not reproduce the shown prediction."""

    device = "cuda" if torch.cuda.is_available() else "cpu"
    trace = cached_trace(model, record, device)
    if prediction.predicted[position] >= 0 and not np.allclose(
        trace.probabilities[position], prediction.probabilities[position], atol=1e-3
    ):
        raise ValueError(
            tr(
                f"Kích hoạt của {model_name(model)} không khớp dự đoán đang hiển thị.",
                f"The activations of {model_name(model)} do not reproduce the prediction on screen.",
            )
        )
    scale = 1.0 if record.data_variant == "paper_raw_v1" else 100.0
    encoder = trace_encoder(record, cached_models(model, device), position)
    meta, blob = pack_trace(trace, encoder, record.x[position], position, scale)
    return {**meta, "index": index}, blob


def stage_name(value: int) -> str:
    return STAGE_NAMES[value] if 0 <= value <= 4 else "Bỏ qua"


def stage_label(stage: str) -> str:
    return tr("Thức (W)", "Wake (W)") if stage == "W" else stage


def format_duration(epoch_count: int) -> str:
    minutes = epoch_count * 0.5
    if minutes >= 60:
        return tr(f"{minutes / 60:.1f} giờ ({minutes:.0f} phút)", f"{minutes / 60:.1f} h ({minutes:.0f} min)")
    return tr(f"{minutes:.0f} phút", f"{minutes:.0f} min")


def take_choice(default_record: str | None) -> dict:
    """The night, model and source chosen so far. New choices arrive through the component's value."""

    choice = st.session_state.setdefault(
        "choice",
        {
            "source": "sample",
            "record": default_record,
            "model": next(iter(MODEL_NAMES)),
            "lang": "vi",
            "at": None,
        },
    )
    asked = st.session_state.get("night") or {}
    if asked.get("at") != choice["at"] and asked.get("at") is not None:
        choice.update(
            {key: asked[key] for key in ("source", "record", "model", "lang", "at") if key in asked}
        )
        if "model" in asked:
            st.session_state["uploaded_model"] = asked["model"]
    return choice


def back_to_samples() -> None:
    st.session_state["choice"]["source"] = "sample"


def switch_language() -> None:
    st.session_state["choice"]["lang"] = tr("en", "vi")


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
            "Số epoch": counts.astype(int),
            "Phút": counts.astype(float) * 0.5,
            "Tỷ lệ": counts / total if total else np.zeros(len(STAGE_NAMES)),
        }
    )


def stage_distribution_chart(summary: pd.DataFrame) -> alt.Chart:
    bars = (
        alt.Chart(summary)
        .mark_bar(cornerRadiusEnd=5, size=26)
        .encode(
            y=alt.Y("Giai đoạn:N", sort=list(STAGE_NAMES), title=None),
            x=alt.X(
                "Số epoch:Q",
                title=tr("Số epoch (30 giây)", "Number of 30 s epochs"),
                scale=alt.Scale(zero=True),
            ),
            color=alt.Color(
                "Giai đoạn:N",
                scale=alt.Scale(domain=list(STAGE_COLORS), range=list(STAGE_COLORS.values())),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("Giai đoạn:N", title=tr("Giai đoạn", "Stage")),
                alt.Tooltip("Số epoch:Q", title=tr("Số epoch", "Epochs"), format=".0f"),
                alt.Tooltip("Phút:Q", title=tr("Phút", "Minutes"), format=".1f"),
                alt.Tooltip("Tỷ lệ:Q", title=tr("Tỷ lệ", "Share"), format=".1%"),
            ],
        )
    )
    labels = bars.mark_text(align="left", baseline="middle", dx=5, color="#121A3A").encode(
        text=alt.Text("Số epoch:Q", format=".0f"), color=alt.value("#121A3A")
    )
    return (bars + labels).properties(height=210).configure_view(stroke=None)


def sleep_timeline_chart(record: DemoRecord, stages: np.ndarray, label_source: str) -> alt.Chart:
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
            x=alt.X(
                "minute:Q",
                title=tr("Thời gian (phút)", "Time (min)"),
                scale=alt.Scale(zero=False, nice=False),
            ),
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
                alt.Tooltip("minute:Q", title=tr("Phút", "Minute"), format=".1f"),
                alt.Tooltip("epoch:Q", title=tr("Chỉ số epoch gốc", "Original epoch index"), format=".0f"),
                alt.Tooltip("stage:N", title=tr("Giai đoạn", "Stage")),
            ],
        )
    )
    return (
        segments.add_params(zoom)
        .properties(height=230)
        .configure_view(stroke=None)
        .configure_axis(gridColor="#D6DDEC", labelColor="#55608A", titleColor="#55608A")
    )


def eeg_chart(record: DemoRecord, position: int) -> alt.Chart:
    scale = 1.0 if record.data_variant == "paper_raw_v1" else 100.0
    signal = record.x[position] * scale
    frame = pd.DataFrame({"second": np.arange(3000) / 100.0, "amplitude_uv": signal})
    zoom = alt.selection_interval(bind="scales", encodings=["x"])
    return (
        alt.Chart(frame)
        .mark_line(color="#121A3A", strokeWidth=1)
        .encode(
            x=alt.X("second:Q", title=tr("Thời gian (giây)", "Time (s)")),
            y=alt.Y("amplitude_uv:Q", title=tr("Biên độ (µV)", "Amplitude (µV)")),
            tooltip=[
                alt.Tooltip("second:Q", title=tr("Thời gian (giây)", "Time (s)"), format=".2f"),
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
            '<div class="epoch-card" style="border-left-color:#55608A">'
            f'<div class="epoch-card-label">{html.escape(label_source)}</div>'
            f'<div class="epoch-card-value">{tr("Không có nhãn", "Not scored")}</div>'
            f'<div class="epoch-card-meta">{tr("Không tính vào thống kê", "Excluded from the statistics")}</div></div>'
        )
    minute = record.original_epoch_index[position] * 0.5
    meta = tr(f"Phút {minute:g}–{minute + 0.5:g}", f"Minutes {minute:g}–{minute + 0.5:g}")
    if confidence is not None:
        meta += tr(f", xác suất {confidence:.0%}", f", probability {confidence:.0%}")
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
        st.error(
            tr(
                "Số dự đoán không khớp số epoch của bản ghi.",
                "The number of predictions does not match the number of epochs.",
            )
        )
        return
    if probabilities is not None and probabilities.shape != (len(record.x), len(STAGE_NAMES)):
        st.error(
            tr(
                "Bảng xác suất không khớp số epoch hoặc số lớp dự đoán.",
                "The probability table does not match the number of epochs or classes.",
            )
        )
        return
    display_record = display_record or record
    if len(display_record.x) != len(record.x) or not np.array_equal(
        display_record.original_epoch_index, record.original_epoch_index
    ):
        st.error(
            tr(
                "Tín hiệu EEG hiển thị không khớp vị trí thời gian của dự đoán.",
                "The displayed EEG does not align in time with the predictions.",
            )
        )
        return

    summary = record_stage_summary(stages)
    valid_epochs = int((stages >= 0).sum())
    c1, c2, c3 = st.columns(3)
    c1.metric(tr("Bản ghi", "Recording"), record.record_key)
    c2.metric(tr("Thời lượng", "Duration"), format_duration(valid_epochs))
    c3.metric(tr("Số epoch (30 s)", "Epochs (30 s)"), f"{valid_epochs:,}")

    section_header(tr("Phân bố giai đoạn ngủ", "Sleep stage distribution"), label_source)
    chart_col, table_col = st.columns([1.1, 0.9])
    with chart_col:
        st.altair_chart(stage_distribution_chart(summary), width="stretch")
    with table_col:
        st.dataframe(
            summary.rename(
                columns=lambda name: tr(
                    name,
                    {"Giai đoạn": "Stage", "Số epoch": "Epochs", "Phút": "Minutes", "Tỷ lệ": "Share"}[name],
                )
            ).style.format({tr("Phút", "Minutes"): "{:.1f}", tr("Tỷ lệ", "Share"): "{:.1%}"}),
            width="stretch",
            hide_index=True,
        )

    section_header(tr("Hypnogram toàn đêm", "Whole-night hypnogram"), label_source)
    st.altair_chart(sleep_timeline_chart(record, stages, label_source), width="stretch")

    section_header(tr("Sóng EEG 30 giây", "EEG of one 30 s epoch"))
    valid_positions = np.flatnonzero(stages >= 0)
    if len(valid_positions) == 0:
        st.info(tr("Bản ghi không có epoch để hiển thị.", "The recording has no epoch to display."))
        return

    show_compare = bool(compare_labels and record.labels is not None)
    if show_compare:
        f_col1, f_col2, f_col3 = st.columns([1.0, 1.0, 1.4], vertical_alignment="bottom")
    else:
        f_col1, f_col3 = st.columns([1.0, 1.8], vertical_alignment="bottom")
        f_col2 = None

    # A selectbox keeps the text it showed, so each language has its own.
    language = tr("vi", "en")
    with f_col1:
        stage_filter = st.selectbox(
            tr("Giai đoạn", "Stage"),
            ["Tất cả", *STAGE_NAMES],
            format_func=lambda v: tr(v, "All") if v == "Tất cả" else stage_label(v),
            key=f"{slider_key}_stage_filter_{language}",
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
                tr("Đối chiếu nhãn chuyên gia", "Comparison with expert labels"),
                ["Tất cả", "Dự đoán đúng", "Dự đoán sai"],
                format_func=lambda v: tr(
                    v, {"Tất cả": "All", "Dự đoán đúng": "Correct predictions", "Dự đoán sai": "Errors"}[v]
                ),
                key=f"{slider_key}_comparison_{language}",
            )
        if comparison != "Tất cả":
            eligible = record.labels[positions] >= 0
            matches = stages[positions] == record.labels[positions]
            positions = positions[eligible & (matches if comparison == "Dự đoán đúng" else ~matches)]

    if len(positions) == 0:
        st.info(tr("Không có epoch phù hợp với bộ lọc.", "No epoch matches the filter."))
        return

    if len(positions) == 1:
        selection = 1
        auto_note = tr(" (chọn tự động)", " (selected automatically)")
    else:
        with f_col3:
            selection = st.slider(
                tr("Chọn epoch", "Select an epoch"),
                min_value=1,
                max_value=len(positions),
                value=(len(positions) + 1) // 2,
                step=1,
                key=f"{slider_key}_epoch_{stage_filter}_{comparison}",
            )
        auto_note = ""

    position = int(positions[selection - 1])
    confidence = float(probabilities[position, int(stages[position])]) if probabilities is not None else None
    st.caption(
        tr(
            f"Epoch {selection}/{len(positions)}{auto_note}, chỉ số epoch gốc {int(record.original_epoch_index[position])}",
            f"Epoch {selection}/{len(positions)}{auto_note}, original index {int(record.original_epoch_index[position])}",
        )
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
                st.info(
                    tr("Epoch này không có nhãn chuyên gia hợp lệ.", "This epoch has no valid expert label.")
                )
            else:
                st.markdown(
                    epoch_stage_html(record, record.labels, position, tr("Nhãn chuyên gia", "Expert label")),
                    unsafe_allow_html=True,
                )
                if actual == int(stages[position]):
                    st.success(
                        tr("Dự đoán khớp nhãn chuyên gia.", "The prediction agrees with the expert label.")
                    )
                else:
                    st.warning(
                        tr("Dự đoán khác nhãn chuyên gia.", "The prediction differs from the expert label.")
                    )

    st.markdown(
        '<div class="demo-footer">'
        + tr(
            "Công cụ trực quan hóa phục vụ nghiên cứu, EEG gốc Fpz-Cz 100 Hz. Không phải hệ thống chẩn đoán lâm sàng.",
            "Visualisation tool for research, raw Fpz-Cz EEG at 100 Hz. Not a clinical diagnostic system.",
        )
        + "</div>",
        unsafe_allow_html=True,
    )


def render_uploaded_record_explorer(selected_model: str | None = None) -> None:
    if selected_model is None:
        st.session_state.setdefault("uploaded_model", next(iter(MODEL_NAMES)))
        model_col, _ = st.columns([1, 2])
        with model_col:
            model = st.segmented_control(
                tr("Mô hình", "Model"),
                list(MODEL_NAMES),
                format_func=model_name,
                key="uploaded_model",
                width="stretch",
            )
    else:
        model = selected_model
    if model is None:
        st.info(tr("Chọn một mô hình để tiếp tục.", "Select a model to continue."))
        return

    uploaded = st.file_uploader(
        tr("Tải tệp EEG (.edf)", "EEG file (.edf)"), type=["edf", "rec"], key="eeg_file"
    )
    if uploaded is None:
        st.caption(
            tr(
                f"Yêu cầu kênh EEG Fpz-Cz, 100 Hz, đơn vị µV. Mô hình: {model_name(model)}.",
                f"Requires an EEG Fpz-Cz channel at 100 Hz in µV. Model: {model_name(model)}.",
            )
        )
        return

    payload = uploaded.getvalue()
    try:
        inspection = cached_edf_inspection(payload, uploaded.name)
    except (OSError, RuntimeError, ValueError):
        st.error(
            tr(
                "Không đọc được tệp EDF. Vui lòng chọn tệp EEG hợp lệ.",
                "The EDF file could not be read. Select a valid EEG file.",
            )
        )
        return
    if not inspection["ready"]:
        st.error(
            tr(
                "EDF không đạt yêu cầu (cần EEG Fpz-Cz, 100 Hz, µV, tối thiểu một epoch 30 s).",
                "The EDF file does not meet the requirements (EEG Fpz-Cz, 100 Hz, µV, at least one 30 s epoch).",
            )
        )
        return

    ann_col, run_col = st.columns([1.4, 0.6], vertical_alignment="bottom")
    with ann_col:
        annotation_file = st.file_uploader(
            tr("Nhãn chuyên gia, tùy chọn (.edf)", "Expert labels, optional (.edf)"),
            type=["edf"],
            key="expert_hypnogram",
            help=tr(
                "Tệp Hypnogram.edf đi kèm; chỉ dùng để đối chiếu sau suy luận.",
                "The accompanying Hypnogram.edf file, used only for comparison after inference.",
            ),
        )
    expert_labels = None
    if annotation_file is not None:
        try:
            expert_labels = cached_hypnogram(
                annotation_file.getvalue(), annotation_file.name, inspection, uploaded.name
            )
        except ValueError as error:
            st.error(
                tr(
                    f"Không thể đối chiếu nhãn: {error}",
                    f"The labels cannot be compared: {READER_MESSAGES_EN.get(str(error), error)}",
                )
            )
            return
        except (OSError, RuntimeError):
            st.error(
                tr(
                    "Không đọc được tệp nhãn Hypnogram EDF.",
                    "The Hypnogram EDF label file could not be read.",
                )
            )
            return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if inspection["trailing_samples"]:
        st.warning(
            tr(
                f"Bỏ {inspection['trailing_samples']:,} mẫu cuối chưa đủ 30 giây.",
                f"The last {inspection['trailing_samples']:,} samples do not fill a 30 s epoch and were discarded.",
            )
        )

    digest = hashlib.sha256(payload).hexdigest()
    run_key = f"{digest}:{model}:{device}"
    with run_col:
        run_clicked = st.button(tr("Phân tích bản ghi", "Run inference"), type="primary", width="stretch")

    if run_clicked:
        st.session_state.pop("simple_edf_result", None)
        try:
            with st.spinner(tr(f"Đang chạy mô hình {model_name(model)}…", f"Running {model_name(model)}…")):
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
            st.error(
                tr(
                    f"Không thể hoàn tất suy luận với mô hình {model_name(model)}.",
                    f"Inference with {model_name(model)} could not be completed.",
                )
            )
            st.caption(str(error))
            return

    stored = st.session_state.get("simple_edf_result")
    second_result = st.session_state.get("second_edf_result")
    if stored and second_result and stored[0] != run_key and second_result[0] == run_key:
        # Both models have scored this file: switching between them only swaps the two results.
        first_key, first_record, raw_record, first_prediction = stored
        stored = (run_key, second_result[1], raw_record, second_result[2])
        st.session_state["simple_edf_result"] = stored
        st.session_state["second_edf_result"] = (first_key, first_record, first_prediction)
    if not stored or len(stored) != 4 or stored[0] != run_key:
        st.caption(
            tr(
                f"Sẵn sàng: {inspection['complete_epochs']:,} epoch, mô hình {model_name(model)}, thiết bị {device.upper()}",
                f"Ready: {inspection['complete_epochs']:,} epochs, model {model_name(model)}, device {device.upper()}",
            )
        )
        return

    _, record, display_record, prediction = stored
    st.caption(
        tr(
            f"Đã chạy trực tiếp mô hình {model_name(model)} trên {device.upper()}, suy luận {prediction.elapsed_seconds:.2f} s",
            f"Live inference with {model_name(model)} on {device.upper()}, {prediction.elapsed_seconds:.2f} s",
        )
    )

    compare_labels = False
    if expert_labels is not None:
        # Labels are attached only AFTER inference, never passed to predict_record.
        record = replace(record, labels=expert_labels)
        valid = expert_labels >= 0
        accuracy = float(np.mean(prediction.predicted[valid] == expert_labels[valid]))
        m_col, t_col = st.columns([1, 2], vertical_alignment="center")
        with m_col:
            st.metric(tr("Tỷ lệ khớp nhãn chuyên gia", "Accuracy against expert labels"), f"{accuracy:.1%}")
        with t_col:
            compare_labels = st.checkbox(
                tr("Đối chiếu với nhãn chuyên gia", "Compare with expert labels"),
                value=True,
                key="uploaded_compare_labels",
            )

    records = {model: record}
    predictions = {model: prediction}
    other = next(key for key in MODEL_NAMES if key != model)
    other_key = f"{digest}:{other}:{device}"
    if st.session_state.get("second_edf_result", (None,))[0] != other_key:
        if st.button(
            tr(
                f"Chạy thêm {model_name(other)} để so hai mô hình",
                f"Also run {model_name(other)} to compare both models",
            )
        ):
            try:
                with st.spinner(
                    tr(f"Đang chạy mô hình {model_name(other)}…", f"Running {model_name(other)}…")
                ):
                    second = cached_uploaded_records(payload, uploaded.name)[other]
                    st.session_state["second_edf_result"] = (
                        other_key,
                        second,
                        predict_record(second, cached_models(other, device)),
                    )
                st.rerun()
            except (FileNotFoundError, OSError, RuntimeError, ValueError) as error:
                st.error(
                    tr(
                        f"Không thể hoàn tất suy luận với mô hình {model_name(other)}.",
                        f"Inference with {model_name(other)} could not be completed.",
                    )
                )
                st.caption(str(error))
    else:
        _, records[other], predictions[other] = st.session_state["second_edf_result"]

    show_night(
        model,
        records,
        predictions,
        display_record,
        start=datetime.fromisoformat(inspection["start_datetime"]),
        identity=f"upload:{digest[:16]}",
        nights=cached_nights(sample_keys()),
    )
    render_stage_record(
        record,
        prediction.predicted,
        tr(f"Dự đoán của {model_name(model)}", f"Predictions of {model_name(model)}"),
        slider_key=f"uploaded_{model}_{digest[:12]}",
        display_record=display_record,
        probabilities=prediction.probabilities,
        compare_labels=compare_labels,
    )


def sample_keys() -> tuple[str, ...]:
    keys = [path.stem for path in sorted(REFERENCE_VARIANT_ROOT.glob("*.npz"))]
    return tuple(key for key in SAMPLE_RECORDS if key in keys) or tuple(keys[:4])


def render_sleep_record_explorer() -> None:
    keys = sample_keys()
    choice = take_choice(keys[0] if keys else None)
    if choice["source"] == "upload" or not keys:
        with st.container(key="bar"):
            name_col, language_col, back_col = st.columns([5, 0.5, 1.4], vertical_alignment="center")
            name_col.markdown('<div class="wordmark">SleepTCN</div>', unsafe_allow_html=True)
            language_col.button(tr("EN", "VI"), type="tertiary", on_click=switch_language)
            if keys:
                back_col.button(
                    tr("Về bản ghi mẫu", "Back to sample recordings"),
                    on_click=back_to_samples,
                    width="stretch",
                )
        if not keys:
            st.error(
                tr(
                    "Không tìm thấy bản ghi trong data/processed/filtered_v2.",
                    "No recording was found in data/processed/filtered_v2.",
                )
            )
        with st.container(key="upload"):
            render_uploaded_record_explorer()
        return
    model, selected_key = choice["model"], choice["record"]

    raw_path = PROCESSED_ROOT / "paper_raw_v1" / f"{selected_key}.npz"
    if not raw_path.is_file():
        st.error(
            tr(f"Không tìm thấy EEG gốc cho {selected_key}.", f"No raw EEG was found for {selected_key}.")
        )
        return
    display_record = cached_processed_record_variant(str(raw_path), "paper_raw_v1")
    records, predictions = {}, {}
    for key in MODEL_NAMES:
        variant = EXPERIMENT_VARIANTS[key]
        path = PROCESSED_ROOT / variant / f"{selected_key}.npz"
        try:
            records[key] = cached_processed_record_variant(str(path), variant)
            predictions[key] = cached_locked_prediction(key, records[key])
        except (FileNotFoundError, ValueError) as error:
            if key != model:
                records.pop(key, None)
                continue
            st.error(
                tr(
                    f"Không nạp được dữ liệu hoặc dự đoán của {model_name(key)} cho {selected_key}.",
                    f"The data or predictions of {model_name(key)} for {selected_key} could not be loaded.",
                )
            )
            st.code(
                "python scripts/prepare_demo_assets.py --ref run-in-docker --fold 0 --seed 123",
                language="powershell",
            )
            st.caption(str(error))
            return
    record, prediction = records[model], predictions[model]

    show_night(
        model,
        records,
        predictions,
        display_record,
        start=cached_starts().get(selected_key),
        identity=f"sample:{selected_key}",
        nights=cached_nights(keys),
        opening=choice["at"] is None,
    )
    with st.container(key="details"):
        section_header(
            tr("Tra cứu theo epoch", "Epoch browser"),
            tr(
                f"dự đoán đã lưu của {model_name(model)} trên {selected_key}",
                f"stored predictions of {model_name(model)} on {selected_key}",
            ),
        )
        compare_labels = st.checkbox(
            tr("Đối chiếu với nhãn chuyên gia", "Compare with expert labels"),
            value=False,
            key="sample_compare_labels",
        )
        render_stage_record(
            record,
            prediction.predicted,
            tr(f"Dự đoán của {model_name(model)}", f"Predictions of {model_name(model)}"),
            slider_key=f"sample_{model}_{record.record_key}",
            display_record=display_record,
            probabilities=prediction.probabilities,
            compare_labels=compare_labels,
        )
    # Warm the activations now, so the first look inside the models opens at once.
    for key in predictions:
        cached_trace(key, records[key], "cuda" if torch.cuda.is_available() else "cpu")


render_sleep_record_explorer()
