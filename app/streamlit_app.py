"""TraceGuard — four-tab demo app.

Tabs
----
Data          What ADFA-LD looks like, the six attack families, demo traces.
Prediction    Score one trace (demo, pasted ids, or uploaded .txt).
Evaluation    Held-out test metrics + 20-trace reproducibility check.
Visualization Per-transition surprisal chart and suspicious runs.

Run:
    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import html
import json
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core import (  # noqa: E402
    DEFAULT_TOP_FEATURES,
    DEFAULT_TOP_SEGMENTS,
    REPORTS_DIR,
    VALIDATION_PATH,
    TraceParseError,
    analyze_tokens,
    champion_bundle,
    default_threshold,
    demo_manifest,
    demo_trace,
    load_validation_cases,
    measure_latency,
    model_config,
    parse_trace_text,
    run_consistency,
    runner_bundle,
    series_frame,
    syscall_name,
    threshold_source,
)

st.set_page_config(
    page_title="TraceGuard — syscall anomaly detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# --------------------------------------------------------------------------- #
# style
# --------------------------------------------------------------------------- #
st.markdown(
    """
<style>
  :root {
    --ink: #14201e; --muted: #5f5b55; --paper: #f5f4ef; --card: #ffffff;
    --line: #e4e1d8; --teal: #0f766e; --teal-soft: #d9f3ee;
    --red: #b42318; --red-soft: #fee4e2;
  }
  .stApp { background: var(--paper); }
  .block-container { padding-top: 3rem; padding-bottom: 2.5rem; max-width: 1180px; }
  h1, h2, h3 { color: var(--ink); letter-spacing: -0.025em; }
  .tg-hero { margin-bottom: 1rem; }
  .tg-kicker { font-size: .72rem; letter-spacing: .16em; text-transform: uppercase;
    color: var(--teal); font-weight: 700; margin-bottom: .35rem; }
  .tg-hero h1 { font-size: 2.25rem; line-height: 1.1; margin: 0 0 .45rem 0; }
  .tg-hero p { color: var(--muted); font-size: 1rem; max-width: 78ch; margin: 0; }
  .tg-stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(155px, 1fr));
    gap: .65rem; margin: .55rem 0 .9rem 0; }
  .tg-stat { background: var(--card); border: 1px solid var(--line); border-radius: 12px;
    padding: .75rem .85rem; }
  .tg-stat-label { font-size: .67rem; text-transform: uppercase; letter-spacing: .09em;
    color: var(--muted); font-weight: 700; }
  .tg-stat-value { font-size: 1.5rem; font-weight: 700; color: var(--ink);
    line-height: 1.25; margin-top: .12rem; font-variant-numeric: tabular-nums; }
  .tg-stat-sub { font-size: .73rem; color: var(--muted); margin-top: .08rem; }
  .tg-badge { display: inline-block; padding: .16rem .6rem; border-radius: 999px;
    font-size: .72rem; font-weight: 800; letter-spacing: .06em; text-transform: uppercase; }
  .tg-badge-normal { background: var(--teal-soft); color: #0b5c55; }
  .tg-badge-attack { background: var(--red-soft); color: var(--red); }
  .tg-gauge { position: relative; height: 10px; background: #ece9e1; border-radius: 999px;
    overflow: hidden; margin: .45rem 0 .2rem 0; }
  .tg-gauge-fill { height: 100%; border-radius: 999px; }
  .tg-gauge-tick { position: absolute; top: -3px; width: 2px; height: 16px;
    background: var(--ink); opacity: .65; }
  .tg-gauge-legend { display: flex; justify-content: space-between; font-size: .7rem;
    color: var(--muted); }
  .tg-callout { background: var(--card); border: 1px solid var(--line);
    border-left: 4px solid var(--teal); border-radius: 10px; padding: .8rem 1rem; color: var(--ink); }
  .tg-callout-red { border-left-color: var(--red); }
  .tg-seg { background: var(--card); border: 1px solid var(--line); border-radius: 10px;
    padding: .65rem .8rem; margin-bottom: .45rem; }
  .tg-seg-head { display: flex; align-items: baseline; gap: .5rem; flex-wrap: wrap; }
  .tg-rank { display: inline-flex; width: 1.25rem; height: 1.25rem; align-items: center;
    justify-content: center; border-radius: 999px; background: var(--ink); color: white;
    font-size: .68rem; font-weight: 700; }
  .tg-seg-title { font-weight: 700; color: var(--ink); font-size: .86rem; }
  .tg-seg-meta { color: var(--muted); font-size: .76rem; }
  .tg-code { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: .78rem; color: #0b5c55; background: #f2f7f5; border-radius: 6px;
    padding: .3rem .45rem; margin-top: .35rem; word-break: break-word; }
  .tg-small { color: var(--muted); font-size: .78rem; }
  .tg-footer { margin-top: 2rem; padding-top: 1rem; border-top: 1px solid var(--line);
    color: var(--muted); font-size: .76rem; }
  .stTabs [data-baseweb="tab-list"] { gap: .3rem; border-bottom: 1px solid var(--line); }
  .stTabs [data-baseweb="tab"] { padding: .55rem 1rem; }
  .stTabs [aria-selected="true"] { background: var(--card); border-radius: 8px 8px 0 0; }
  code { color: #0b5c55; }
</style>
""",
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------- #
# cached files
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def _manifest() -> list[dict]:
    return demo_manifest()


@st.cache_data(show_spinner=False)
def _validation_file() -> dict:
    if not VALIDATION_PATH.exists():
        return {}
    return json.loads(VALIDATION_PATH.read_text())


@st.cache_data(show_spinner=False)
def _consistency_csv() -> pd.DataFrame:
    path = REPORTS_DIR / "app_consistency.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


@st.cache_data(show_spinner=False)
def _cases() -> list[dict]:
    try:
        return load_validation_cases()
    except FileNotFoundError:
        return []


# --------------------------------------------------------------------------- #
# small HTML helpers
# --------------------------------------------------------------------------- #
def _json_bytes(obj) -> bytes:
    return (json.dumps(obj, indent=2, default=float) + "\n").encode()


def _badge(label: str) -> str:
    cls = "tg-badge-attack" if label == "attack" else "tg-badge-normal"
    return f'<span class="tg-badge {cls}">{html.escape(label)}</span>'


def _stat(label: str, value: str, sub: str = "") -> str:
    return (
        f'<div class="tg-stat"><div class="tg-stat-label">{html.escape(label)}</div>'
        f'<div class="tg-stat-value">{value}</div>'
        f'<div class="tg-stat-sub">{html.escape(sub)}</div></div>'
    )


def _stats_block(*cards: str) -> None:
    st.markdown('<div class="tg-stats">' + "".join(cards) + "</div>", unsafe_allow_html=True)


def _gauge(score: float, threshold: float) -> str:
    hi = max(score, threshold) * 1.35
    hi = max(hi, 1e-9)
    pct = min(max(score / hi, 0.0), 1.0) * 100.0
    tick = min(max(threshold / hi, 0.0), 1.0) * 100.0
    color = "#b42318" if score >= threshold else "#0f766e"
    return (
        '<div class="tg-gauge">'
        f'<div class="tg-gauge-fill" style="width:{pct:.2f}%;background:{color};"></div>'
        f'<div class="tg-gauge-tick" style="left:{tick:.2f}%;"></div></div>'
        f'<div class="tg-gauge-legend"><span>0</span>'
        f'<span>threshold {threshold:.2f}</span></div>'
    )


# --------------------------------------------------------------------------- #
# model bundles (loaded once)
# --------------------------------------------------------------------------- #
try:
    champion_bundle()
    runner_bundle()
    CONFIG = model_config()
except Exception as exc:  # pragma: no cover - deployment sanity
    st.error(f"Could not load the frozen model bundles: {exc}")
    st.stop()

FROZEN_THRESHOLD = default_threshold()


# --------------------------------------------------------------------------- #
# charts
# --------------------------------------------------------------------------- #
def _surprisal_chart(df: pd.DataFrame, q95: float, segments: list[dict]) -> alt.Chart:
    base = alt.Chart(df)
    line = base.mark_line(color="#0f766e", strokeWidth=1.5).encode(
        x=alt.X("position:Q", title="syscall position", axis=alt.Axis(tickMinStep=1)),
        y=alt.Y("surprisal:Q", title="surprisal  −log P(next | context)"),
        tooltip=[
            alt.Tooltip("position:Q"),
            alt.Tooltip("syscall:N"),
            alt.Tooltip("surprisal:Q", format=".3f"),
            alt.Tooltip("above_q95:N", title="above q95"),
        ],
    )
    layers = [line]
    if len(df) <= 2500:
        layers.append(
            base.transform_filter(alt.datum.above_q95)
            .mark_point(size=26, filled=True, color="#b42318", opacity=0.85)
            .encode(
                x="position:Q",
                y="surprisal:Q",
                tooltip=[
                    alt.Tooltip("position:Q"),
                    alt.Tooltip("syscall:N"),
                    alt.Tooltip("surprisal:Q", format=".3f"),
                ],
            )
        )
    layers.append(
        alt.Chart(pd.DataFrame({"q95": [q95]}))
        .mark_rule(color="#b45309", strokeDash=[5, 4], strokeWidth=1.2)
        .encode(y="q95:Q")
    )
    if segments:
        bands = pd.DataFrame(
            [
                {
                    "start": int(s["start"]) + 1,
                    "end": min(int(s["end"]) + 2, len(df) + 1),
                }
                for s in segments
            ]
        )
        layers.insert(
            0,
            alt.Chart(bands)
            .mark_rect(color="#b42318", opacity=0.075)
            .encode(x=alt.X("start:Q", title=None), x2="end:Q"),
        )
    return (
        alt.layer(*layers)
        .properties(height=310)
        .configure_view(stroke=None)
        .configure_axis(gridColor="#e8e5dd", domain=False, labelColor="#5f5b55",
                        titleColor="#5f5b55")
        .interactive()
    )


def _transition_chart(features: list[dict]) -> alt.Chart | None:
    if not features or features[0].get("kind") != "transition":
        return None
    df = pd.DataFrame(
        [
            {"transition": f["transition"], "surprisal": float(f["surprisal"])}
            for f in features
        ]
    )
    return (
        alt.Chart(df)
        .mark_bar(color="#0f766e", cornerRadiusEnd=4)
        .encode(
            y=alt.Y("transition:N", sort="-x", title=None),
            x=alt.X("surprisal:Q", title="surprisal"),
            tooltip=["transition:N", alt.Tooltip("surprisal:Q", format=".2f")],
        )
        .properties(height=max(180, 28 * len(df)))
        .configure_view(stroke=None)
    )


def _comparison_chart() -> alt.Chart | None:
    finals = CONFIG.get("final_models", {})
    rows = []
    for key, label in (("markov", "Markov (champion)"), ("knn", "kNN (runner-up)")):
        metrics = finals.get(key, {}).get("metrics", {}).get("test_seed0", {})
        for metric, title in (
            ("pr_auc", "PR-AUC"),
            ("roc_auc", "ROC-AUC"),
            ("precision", "Precision"),
            ("recall", "Recall"),
            ("f1", "F1"),
            ("fpr", "FPR"),
        ):
            if metric in metrics:
                rows.append({"model": label, "metric": title, "value": float(metrics[metric])})
    if not rows:
        return None
    df = pd.DataFrame(rows)
    return (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("metric:N", sort=["PR-AUC", "ROC-AUC", "Precision", "Recall", "F1", "FPR"],
                    title=None),
            xOffset=alt.X("model:N", title=None),
            y=alt.Y("value:Q", title="score", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color(
                "model:N",
                scale=alt.Scale(domain=["Markov (champion)", "kNN (runner-up)"],
                                range=["#0f766e", "#94a3b8"]),
                title=None,
            ),
            tooltip=["model:N", "metric:N", alt.Tooltip("value:Q", format=".3f")],
        )
        .properties(height=280)
        .configure_view(stroke=None)
        .configure_axis(gridColor="#e8e5dd", domain=False)
    )


def _consistency_chart(df: pd.DataFrame) -> alt.Chart:
    lo = 0.0
    hi = float(max(df["reference_score"].max(), df["app_score"].max()) * 1.08 + 1e-9)
    identity = pd.DataFrame({"x": [lo, hi], "y": [lo, hi]})
    line = (
        alt.Chart(identity)
        .mark_line(color="#a8a29e", strokeDash=[5, 4])
        .encode(x="x:Q", y="y:Q")
    )
    points = (
        alt.Chart(df)
        .mark_circle(size=85, opacity=0.85)
        .encode(
            x=alt.X("reference_score:Q", title="frozen reference score",
                    scale=alt.Scale(domain=[lo, hi])),
            y=alt.Y("app_score:Q", title="app score", scale=alt.Scale(domain=[lo, hi])),
            color=alt.Color(
                "true_label:N",
                title="true label",
                scale=alt.Scale(domain=["normal", "attack"], range=["#0f766e", "#b42318"]),
            ),
            tooltip=[
                alt.Tooltip("trace_id:N", title="trace"),
                alt.Tooltip("attack_type:N"),
                alt.Tooltip("reference_score:Q", format=".6f"),
                alt.Tooltip("app_score:Q", format=".6f"),
                alt.Tooltip("abs_diff:Q", format=".1e", title="|diff|"),
            ],
        )
    )
    return (
        alt.layer(line, points)
        .properties(height=320)
        .configure_view(stroke=None)
        .configure_axis(gridColor="#e8e5dd", domain=False)
    )


# --------------------------------------------------------------------------- #
# shared renderers
# --------------------------------------------------------------------------- #
def _render_segments(segments: list[dict], *, empty_note: str = "") -> None:
    if not segments:
        if empty_note:
            st.markdown(f'<div class="tg-callout">{html.escape(empty_note)}</div>',
                        unsafe_allow_html=True)
        return
    for i, seg in enumerate(segments, 1):
        seq = " → ".join(seg["syscalls"]) + (" …" if seg.get("truncated") else "")
        start, end = seg["start"] + 1, seg["end"] + 1
        where = f"position {start}" if start == end else f"positions {start}–{end}"
        steps = "1 step" if seg["length"] == 1 else f'{seg["length"]} steps'
        st.markdown(
            f'<div class="tg-seg"><div class="tg-seg-head">'
            f'<span class="tg-rank">{i}</span>'
            f'<span class="tg-seg-title">{where}</span>'
            f'<span class="tg-seg-meta">{steps} · mean {seg["mean_surprisal"]:.2f} '
            f'· peak {seg["peak_surprisal"]:.2f}</span></div>'
            f'<div class="tg-code">{html.escape(seq)}</div></div>',
            unsafe_allow_html=True,
        )


def _render_features(features: list[dict]) -> None:
    if not features:
        st.caption("No standout transition in this trace.")
        return
    if features[0].get("kind") == "transition":
        table = pd.DataFrame(
            [
                {
                    "position": f["position"],
                    "transition": f["transition"],
                    "surprisal": round(float(f["surprisal"]), 2),
                    "above q95": "yes" if f["above_q95"] else "no",
                }
                for f in features
            ]
        )
    else:
        table = pd.DataFrame(
            [
                {"feature": f["name"], "z-score": round(float(f["z"]), 2), "count": f["count"]}
                for f in features
            ]
        )
    st.dataframe(table, hide_index=True, width="stretch")


def _render_prediction(res: dict, source_note: str) -> None:
    champ = res["champion"]
    score = float(champ["score"])
    thr = float(champ["threshold"])
    verdict = champ["verdict"]

    _stats_block(
        _stat("Anomaly score", f"{score:.2f}", "mean surprisal per transition"),
        _stat("Verdict", _badge(verdict), f"threshold {thr:.2f}"),
        _stat("Trace length", f"{len(res['tokens']):,}", "syscalls scored"),
        _stat("Latency", f"{champ['meta'].get('latency_ms', 0):.1f} ms", "one request"),
    )
    st.markdown(_gauge(score, thr), unsafe_allow_html=True)

    runner = res.get("runner")
    if runner:
        st.caption(
            f"Runner-up kNN: score {float(runner['score']):.4f}, verdict "
            f"**{runner['verdict']}**, threshold {float(runner['threshold']):.4f}. "
            "The two scores use different scales; compare verdicts, not raw values."
        )

    for warning in res.get("warnings", []):
        st.warning(warning)

    left, right = st.columns([1.1, 1.0])
    with left:
        st.markdown("##### Most suspicious transitions")
        _render_features(champ.get("top_features", []))
    with right:
        st.markdown("##### Suspicious runs")
        _render_segments(
            champ.get("top_segments", []),
            empty_note="No run crosses the normal 95th percentile. The score comes from "
            "the overall level of surprise.",
        )

    with st.expander("Raw trace and download"):
        st.caption(source_note)
        preview = " ".join(str(t) for t in res["tokens"][:140])
        st.code(preview + (" …" if len(res["tokens"]) > 140 else ""), language=None)
        st.download_button(
            "Download result as JSON",
            _json_bytes({"tokens": res["tokens"], **res}),
            file_name="traceguard_result.json",
            mime="application/json",
        )


# --------------------------------------------------------------------------- #
# header + tabs
# --------------------------------------------------------------------------- #
st.markdown(
    """
<div class="tg-hero">
  <div class="tg-kicker">TraceGuard · ADFA-LD · i386 syscalls</div>
  <h1>Normal or attack?</h1>
  <p>TraceGuard learns what normal system-call behavior looks like, then scores a
  trace by how surprising its transitions are. Explore the data, make a prediction,
  check the evaluation, then see exactly where the trace looks unusual.</p>
</div>
""",
    unsafe_allow_html=True,
)

tab_data, tab_prediction, tab_evaluation, tab_visualization = st.tabs(
    ["Data", "Prediction", "Evaluation", "Visualization"]
)

ITEMS = _manifest()
ITEMS_BY_FILE = {item["file"]: item for item in ITEMS}

# --------------------------------------------------------------------------- #
# DATA
# --------------------------------------------------------------------------- #
with tab_data:
    st.markdown("### The data behind TraceGuard")
    st.caption(
        "ADFA-LD is a public host-based intrusion-detection benchmark collected on a "
        "32-bit Ubuntu server. Each file is one trace of integer syscall ids."
    )

    _stats_block(
        _stat("Total traces", "5,951", "after parsing"),
        _stat("Normal", "5,205", "training + validation folders"),
        _stat("Attack", "746", "12.5% prevalence"),
        _stat("Attack families", "6", "Adduser to Web Shell"),
    )

    split_rows = pd.DataFrame(
        [
            {"folder": "Training_Data_Master", "label": "normal", "traces": 833},
            {"folder": "Validation_Data_Master", "label": "normal", "traces": 4372},
            {"folder": "Attack_Data_Master", "label": "attack", "traces": 746},
        ]
    )
    family_rows = pd.DataFrame(
        [
            {"family": "Adduser", "traces": 91, "description": "Hidden account / privilege escalation"},
            {"family": "Hydra_FTP", "traces": 162, "description": "FTP password brute force"},
            {"family": "Hydra_SSH", "traces": 176, "description": "SSH password brute force"},
            {"family": "Java_Meterpreter", "traces": 124, "description": "In-memory Meterpreter payload"},
            {"family": "Meterpreter", "traces": 75, "description": "Interactive attacker shell"},
            {"family": "Web_Shell", "traces": 118, "description": "Commands through a PHP backdoor"},
        ]
    )

    left, right = st.columns([1.0, 1.25])
    with left:
        st.markdown("##### Folder composition")
        st.dataframe(split_rows, hide_index=True, width="stretch")
        st.caption("Train contains normals only; the test split is untouched until evaluation.")
    with right:
        st.markdown("##### Attack families")
        family_chart = (
            alt.Chart(family_rows)
            .mark_bar(color="#b42318", cornerRadiusEnd=4)
            .encode(
                y=alt.Y("family:N", sort="-x", title=None),
                x=alt.X("traces:Q", title="traces"),
                tooltip=["family:N", "traces:Q", "description:N"],
            )
            .properties(height=245)
            .configure_view(stroke=None)
            .configure_axis(gridColor="#e8e5dd", domain=False)
        )
        st.altair_chart(family_chart, width="stretch")

    st.markdown("##### Demo traces")
    if ITEMS:
        demo_table = pd.DataFrame(
            [
                {
                    "demo": item["label"],
                    "true label": item["true_label"],
                    "attack type": item["attack_type"],
                    "syscalls": item["n_tokens"],
                    "frozen score": f'{item["score"]:.2f}',
                    "description": item["description"],
                }
                for item in ITEMS
            ]
        )
        st.dataframe(demo_table, hide_index=True, width="stretch")

        preview_labels = {
            f'{item["label"]} · {item["n_tokens"]} syscalls': item["file"]
            for item in ITEMS
        }
        picked_label = st.selectbox(
            "Preview a demo trace",
            list(preview_labels),
            key="data_demo_file",
        )
        picked_file = preview_labels[picked_label]
        picked = ITEMS_BY_FILE[picked_file]
        text = demo_trace(picked)
        tokens = parse_trace_text(text, source=picked_file).tokens
        decoded = " → ".join(syscall_name(t) for t in tokens[:14])
        st.markdown(
            f'{_badge(picked["true_label"])} '
            f'<span class="tg-small">{html.escape(picked["description"])}</span>',
            unsafe_allow_html=True,
        )
        st.code(decoded + (" …" if len(tokens) > 14 else ""), language=None)
        d1, d2 = st.columns(2)
        with d1:
            st.download_button(
                "Download this demo trace",
                text.encode(),
                file_name=picked_file,
                mime="text/plain",
                width="stretch",
            )
        with d2:
            sample_path = ROOT / "test_trace.txt"
            if sample_path.exists():
                st.download_button(
                    "Download test_trace.txt",
                    sample_path.read_bytes(),
                    file_name="test_trace.txt",
                    mime="text/plain",
                    width="stretch",
                )
    else:
        st.info("Demo traces are missing. Run `python -m app.make_demo_samples`.")

# --------------------------------------------------------------------------- #
# PREDICTION
# --------------------------------------------------------------------------- #
with tab_prediction:
    st.markdown("### Score one trace")
    st.caption(
        "Use a held-out demo, paste syscall ids, or upload a `.txt` file. The champion "
        "model is frozen; no training happens here."
    )

    mode = st.radio(
        "Input",
        ["Demo trace", "Paste syscall ids", "Upload file"],
        horizontal=True,
        label_visibility="collapsed",
        key="prediction_mode",
    )

    text: str | None = None
    source_note = ""

    if mode == "Demo trace":
        if ITEMS:
            labels = {
                f'{item["label"]} · {item["n_tokens"]} syscalls': item["file"]
                for item in ITEMS
            }
            picked_label = st.selectbox(
                "Choose a held-out trace",
                list(labels),
                key="prediction_demo_file",
            )
            picked_file = labels[picked_label]
            picked = ITEMS_BY_FILE[picked_file]
            st.caption(picked["description"])
            text = demo_trace(picked)
            source_note = f'Demo: {picked["label"]} ({picked["trace_id"]})'
        else:
            st.info("Demo traces are missing.")
    elif mode == "Paste syscall ids":
        text = st.text_area(
            "Syscall ids",
            height=150,
            placeholder="11 6 6 12 33 33 45 …\nOne integer per syscall, separated by spaces, commas or newlines.",
            help="ADFA-LD uses i386 syscall numbers. Non-integers are rejected.",
            key="prediction_paste",
        )
        source_note = "Pasted trace"
    else:
        upload = st.file_uploader(
            "Upload a trace (.txt)",
            type=["txt"],
            help="Whitespace-, comma- or newline-separated syscall ids.",
            key="prediction_upload",
        )
        if upload is not None:
            text = upload.getvalue().decode("utf-8", errors="replace")
            source_note = f"Uploaded: {upload.name}"

    with st.expander("Advanced options"):
        threshold = st.slider(
            "Decision threshold",
            min_value=0.0,
            max_value=10.0,
            value=round(FROZEN_THRESHOLD, 2),
            step=0.05,
            help=f"Frozen threshold = {FROZEN_THRESHOLD:.4f} "
            f"({threshold_source()}, the 95th percentile of validation normal scores).",
            key="prediction_threshold",
        )
        threshold = (
            FROZEN_THRESHOLD
            if abs(threshold - round(FROZEN_THRESHOLD, 2)) < 1e-9
            else threshold
        )
        compare = st.toggle("Compare with runner-up (kNN)", value=False,
                            key="prediction_compare")
        top_segments = st.slider("Suspicious runs", 1, 6, DEFAULT_TOP_SEGMENTS,
                                 key="prediction_segments")
        top_features = st.slider("Top transitions", 3, 10, DEFAULT_TOP_FEATURES,
                                 key="prediction_features")

    if text is None or not str(text).strip():
        st.info("Pick a demo trace, paste syscall ids, or upload a `.txt` file to score it.")
    else:
        try:
            parsed = parse_trace_text(text, source=source_note)
        except TraceParseError as exc:
            st.error(str(exc))
        else:
            res = analyze_tokens(
                parsed.tokens,
                threshold=threshold,
                compare=compare,
                top_segments=top_segments,
                top_features=top_features,
                source=source_note,
            )
            st.session_state["last_result"] = {"result": res, "source": source_note}
            _render_prediction(res, source_note)

# --------------------------------------------------------------------------- #
# EVALUATION
# --------------------------------------------------------------------------- #
with tab_evaluation:
    st.markdown("### Evaluation")
    st.caption(
        "Held-out test metrics come from `models/final_config.json`; the consistency "
        "check compares the app path with the frozen bundle on 20 held-out traces."
    )

    finals = CONFIG.get("final_models", {})
    markov = finals.get("markov", {}).get("metrics", {}).get("test_seed0", {})
    knn = finals.get("knn", {}).get("metrics", {}).get("test_seed0", {})

    if markov:
        _stats_block(
            _stat("PR-AUC", f'{markov.get("pr_auc", 0):.3f}', "champion · test seed 0"),
            _stat("ROC-AUC", f'{markov.get("roc_auc", 0):.3f}', "champion · test seed 0"),
            _stat("Precision", f'{markov.get("precision", 0):.3f}', "at the frozen threshold"),
            _stat("Recall", f'{markov.get("recall", 0):.3f}', "at the frozen threshold"),
            _stat("False-positive rate", f'{markov.get("fpr", 0):.2%}', "validation q95 threshold"),
        )

    compare_chart = _comparison_chart()
    if compare_chart is not None:
        st.markdown("##### Champion vs runner-up")
        st.altair_chart(compare_chart, width="stretch")
        metric_rows = []
        for key, label in (("markov", "Markov (champion)"), ("knn", "kNN (runner-up)")):
            item = finals.get(key, {})
            metrics = item.get("metrics", {}).get("test_seed0", {})
            if metrics:
                metric_rows.append(
                    {
                        "model": label,
                        "PR-AUC": f'{metrics.get("pr_auc", 0):.3f}',
                        "ROC-AUC": f'{metrics.get("roc_auc", 0):.3f}',
                        "precision": f'{metrics.get("precision", 0):.3f}',
                        "recall": f'{metrics.get("recall", 0):.3f}',
                        "F1": f'{metrics.get("f1", 0):.3f}',
                        "FPR": f'{metrics.get("fpr", 0):.2%}',
                        "threshold": f'{item.get("threshold", 0):.4f}',
                        "bundle": item.get("file", ""),
                    }
                )
        if metric_rows:
            st.dataframe(pd.DataFrame(metric_rows), hide_index=True, width="stretch")
        st.caption("Seed-0 held-out test metrics; the test split was not used for tuning.")

    st.markdown("##### 20-trace reproducibility check")
    saved = _validation_file()
    cases = _cases()
    consistency = _consistency_csv()

    b1, b2 = st.columns(2)
    with b1:
        run_now = st.button("Re-run consistency check", type="primary", width="stretch")
    with b2:
        time_now = st.button("Measure latency (50 runs)", width="stretch")

    if "eval_live" not in st.session_state:
        st.session_state["eval_live"] = None
    if "latency_live" not in st.session_state:
        st.session_state["latency_live"] = None

    if run_now:
        if not cases:
            st.error("Validation cases are missing. Run `python -m app.make_validation`.")
        else:
            with st.spinner("Scoring 20 held-out traces through the app…"):
                st.session_state["eval_live"] = run_consistency(cases)

    if time_now:
        with st.spinner("Timing a typical trace…"):
            st.session_state["latency_live"] = measure_latency(n_runs=50)

    live = st.session_state.get("eval_live")
    df = live if isinstance(live, pd.DataFrame) and not live.empty else consistency

    if isinstance(df, pd.DataFrame) and not df.empty:
        max_diff = float(df["abs_diff"].max())
        matches = int(df["match"].sum())
        detected = int(((df["true_label"] == "attack") & (df["app_verdict"] == "attack")).sum())
        false_alarms = int(((df["true_label"] == "normal") & (df["app_verdict"] == "attack")).sum())
        _stats_block(
            _stat("Max score difference", f"{max_diff:.1e}", "app vs frozen bundle"),
            _stat("Verdicts matching", f"{matches}/{len(df)}", "at the frozen threshold"),
            _stat("Attack types covered", f'{df.loc[df.true_label == "attack", "attack_type"].nunique()}', "held-out cases"),
            _stat("Detected attacks", f"{detected}/10", f"{false_alarms}/10 false alarms"),
        )
        if max_diff < 1e-9:
            st.success("Exact score equality: the app calls the same frozen function.")
        else:
            st.warning(
                f"Scores differ by up to {max_diff:.2e}; verdicts are still checked separately."
            )
        st.caption(
            "These 20 traces test reproducibility, not recall: the sample is small and fixed. "
            "The held-out test metrics above are the detection estimate."
        )

        left, right = st.columns([1.1, 1.0])
        with left:
            st.markdown("##### App score vs frozen reference")
            st.altair_chart(_consistency_chart(df), width="stretch")
        with right:
            st.markdown("##### Latency")
            latency = st.session_state.get("latency_live") or saved.get("latency") or {}
            if latency:
                _stats_block(
                    _stat("Median", f'{latency["median_ms"]:.2f} ms', f'{latency["n_tokens"]} syscalls'),
                    _stat("p95", f'{latency["p95_ms"]:.2f} ms', f'{latency["n_runs"]} timed runs'),
                    _stat("Throughput", f'{latency["traces_per_second"]:.0f}/s', "single process"),
                )
            else:
                st.info("Press **Measure latency** to time a typical held-out trace.")

            st.markdown("##### Test protocol")
            protocol = saved.get("protocol", {})
            st.json(
                protocol
                if protocol
                else {
                    "dataset": "ADFA-LD",
                    "split": "seed 0, held-out test only",
                    "n_normal": 10,
                    "n_attack": 10,
                    "comparison": "app path vs direct frozen bundle",
                }
            )

        with st.expander("Per-trace results"):
            show = df[
                [
                    "trace_id",
                    "true_label",
                    "attack_type",
                    "n_tokens",
                    "app_score",
                    "reference_score",
                    "abs_diff",
                    "app_verdict",
                    "reference_verdict",
                    "match",
                    "latency_ms",
                ]
            ].copy()
            show["abs_diff"] = show["abs_diff"].map(lambda x: f"{x:.1e}")
            show["app_score"] = show["app_score"].map(lambda x: f"{x:.6f}")
            show["reference_score"] = show["reference_score"].map(lambda x: f"{x:.6f}")
            show["latency_ms"] = show["latency_ms"].map(lambda x: f"{x:.2f}")
            st.dataframe(show, hide_index=True, width="stretch")
            st.download_button(
                "Download consistency results CSV",
                df.to_csv(index=False).encode(),
                file_name="traceguard_consistency_results.csv",
                mime="text/csv",
            )
    else:
        st.info(
            "No consistency artefacts found. Run `python -m app.make_validation` in the "
            "repository, then reload this page."
        )

# --------------------------------------------------------------------------- #
# VISUALIZATION
# --------------------------------------------------------------------------- #
with tab_visualization:
    st.markdown("### Visualization")
    st.caption(
        "Every point is one syscall's surprisal given its context. Red points and shaded "
        "runs cross the normal 95th percentile — these are the moments the model finds unusual."
    )

    last = st.session_state.get("last_result")
    options: dict[str, str] = {}
    if last is not None:
        options["Last prediction"] = "__last__"
    for item in ITEMS:
        options[f'Demo · {item["label"]} ({item["n_tokens"]} syscalls)'] = item["file"]

    if not options:
        st.info("Make a prediction or add demo traces to populate this tab.")
    else:
        choice_label = st.selectbox(
            "Trace to visualize",
            list(options),
            key="visualization_trace",
        )
        choice = options[choice_label]
        if choice == "__last__":
            res = last["result"]
            source_note = last["source"]
        else:
            item = ITEMS_BY_FILE[choice]
            parsed = parse_trace_text(demo_trace(item), source=item["file"])
            with st.spinner("Scoring trace…"):
                res = analyze_tokens(parsed.tokens, source=item["trace_id"])
            source_note = f'Demo: {item["label"]} ({item["trace_id"]})'

        champ = res["champion"]
        score = float(champ["score"])
        thr = float(champ["threshold"])
        _stats_block(
            _stat("Anomaly score", f"{score:.2f}", "mean surprisal"),
            _stat("Verdict", _badge(champ["verdict"]), f"threshold {thr:.2f}"),
            _stat("Syscalls", f"{len(res['tokens']):,}", "scored"),
        )
        st.caption(source_note)
        st.markdown(_gauge(score, thr), unsafe_allow_html=True)

        df_series = series_frame(res)
        if not df_series.empty:
            q95 = float(df_series.attrs.get("q95", 0.0))
            st.altair_chart(
                _surprisal_chart(df_series, q95, champ.get("top_segments", [])),
                width="stretch",
            )

        left, right = st.columns([1.0, 1.0])
        with left:
            st.markdown("##### Top surprising transitions")
            chart = _transition_chart(champ.get("top_features", []))
            if chart is not None:
                st.altair_chart(chart, width="stretch")
            else:
                _render_features(champ.get("top_features", []))
        with right:
            st.markdown("##### Suspicious runs")
            _render_segments(
                champ.get("top_segments", []),
                empty_note="No run crosses the normal 95th percentile. The score comes "
                "from the overall level of surprise.",
            )

        with st.expander("Raw trace"):
            st.caption(source_note)
            preview = " ".join(str(t) for t in res["tokens"][:140])
            st.code(preview + (" …" if len(res["tokens"]) > 140 else ""), language=None)

st.markdown(
    '<div class="tg-footer">TraceGuard · classical ML only · frozen bundles loaded once and '
    "reused · ADFA-LD i386 syscall traces</div>",
    unsafe_allow_html=True,
)
