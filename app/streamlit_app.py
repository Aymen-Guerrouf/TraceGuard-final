"""TraceGuard demo app — score a syscall trace and see why.

Run locally:   streamlit run app/streamlit_app.py
Deployed on:   Hugging Face Spaces (see deploy/hf_space/README.md)

The page is intentionally thin: every score, explanation and validation number
comes from app/core.py, which reuses src/explain.py and the frozen bundles.
"""
from __future__ import annotations

import html
import json
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:  # package import when launched from the repo root
    from app.core import (
        DEFAULT_TOP_FEATURES,
        DEFAULT_TOP_SEGMENTS,
        REPORTS_DIR,
        VALIDATION_PATH,
        TraceParseError,
        analyze_tokens,
        batch_score,
        champion_bundle,
        default_threshold,
        demo_manifest,
        demo_trace,
        load_validation_cases,
        measure_latency,
        model_config,
        parse_trace_text,
        read_batch_csv,
        run_consistency,
        runner_bundle,
        series_frame,
        threshold_source,
    )
except ModuleNotFoundError:  # Streamlit registers the script as module "app"
    from core import (  # type: ignore[no-redef]
        DEFAULT_TOP_FEATURES,
        DEFAULT_TOP_SEGMENTS,
        REPORTS_DIR,
        VALIDATION_PATH,
        TraceParseError,
        analyze_tokens,
        batch_score,
        champion_bundle,
        default_threshold,
        demo_manifest,
        demo_trace,
        load_validation_cases,
        measure_latency,
        model_config,
        parse_trace_text,
        read_batch_csv,
        run_consistency,
        runner_bundle,
        series_frame,
        threshold_source,
    )

st.set_page_config(
    page_title="TraceGuard — syscall anomaly detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------- #
# style
# --------------------------------------------------------------------------- #
st.markdown(
    """
<style>
  :root {
    --ink: #14201e;
    --muted: #5f5b55;
    --paper: #f5f4ef;
    --card: #ffffff;
    --line: #e4e1d8;
    --teal: #0f766e;
    --teal-soft: #d9f3ee;
    --red: #b42318;
    --red-soft: #fee4e2;
    --amber: #b45309;
  }
  .stApp { background: var(--paper); }
  [data-testid="stSidebar"] {
    background: #fbfaf6;
    border-right: 1px solid var(--line);
  }
  .block-container { padding-top: 4.4rem; padding-bottom: 3rem; max-width: 1240px; }
  h1, h2, h3 { color: var(--ink); letter-spacing: -0.025em; }
  h1 { font-weight: 700; }
  .tg-hero { margin-bottom: 1.1rem; }
  .tg-kicker {
    font-size: 0.72rem; letter-spacing: 0.16em; text-transform: uppercase;
    color: var(--teal); font-weight: 700; margin-bottom: 0.35rem;
  }
  .tg-hero h1 { font-size: 2.15rem; line-height: 1.12; margin: 0 0 0.5rem 0; }
  .tg-hero p { color: var(--muted); font-size: 1rem; max-width: 70ch; margin: 0; }
  .tg-pills { margin-top: 0.75rem; display: flex; gap: 0.45rem; flex-wrap: wrap; }
  .tg-pill {
    display: inline-block; padding: 0.18rem 0.62rem; border-radius: 999px;
    background: var(--card); border: 1px solid var(--line);
    color: var(--muted); font-size: 0.75rem; font-weight: 600;
  }
  .tg-pill-accent { background: var(--teal-soft); border-color: #b7e4dc; color: #0b5c55; }
  .tg-stats { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 0.7rem; margin: 0.7rem 0 1rem 0; }
  .tg-stat {
    background: var(--card); border: 1px solid var(--line); border-radius: 12px;
    padding: 0.8rem 0.9rem; box-shadow: 0 1px 0 rgba(20,32,30,0.03);
  }
  .tg-stat-label { font-size: 0.68rem; text-transform: uppercase; letter-spacing: 0.09em; color: var(--muted); font-weight: 700; }
  .tg-stat-value { font-size: 1.55rem; font-weight: 700; color: var(--ink); line-height: 1.25; margin-top: 0.15rem; font-variant-numeric: tabular-nums; }
  .tg-stat-sub { font-size: 0.74rem; color: var(--muted); margin-top: 0.1rem; }
  .tg-badge { display: inline-block; padding: 0.16rem 0.6rem; border-radius: 999px; font-size: 0.72rem; font-weight: 800; letter-spacing: 0.06em; text-transform: uppercase; }
  .tg-badge-normal { background: var(--teal-soft); color: #0b5c55; }
  .tg-badge-attack { background: var(--red-soft); color: var(--red); }
  .tg-gauge { position: relative; height: 12px; background: #ece9e1; border-radius: 999px; overflow: hidden; margin: 0.65rem 0 0.25rem 0; }
  .tg-gauge-fill { height: 100%; border-radius: 999px; }
  .tg-gauge-tick { position: absolute; top: -3px; width: 2px; height: 18px; background: var(--ink); opacity: 0.65; }
  .tg-gauge-legend { display: flex; justify-content: space-between; font-size: 0.7rem; color: var(--muted); }
  .tg-callout { background: var(--card); border: 1px solid var(--line); border-left: 4px solid var(--teal); border-radius: 10px; padding: 0.8rem 1rem; color: var(--ink); }
  .tg-callout-red { border-left-color: var(--red); }
  .tg-seg { background: var(--card); border: 1px solid var(--line); border-radius: 12px; padding: 0.8rem 1rem; margin-bottom: 0.55rem; }
  .tg-seg-head { display: flex; align-items: baseline; gap: 0.55rem; flex-wrap: wrap; }
  .tg-rank { display: inline-flex; width: 1.35rem; height: 1.35rem; align-items: center; justify-content: center; border-radius: 999px; background: var(--ink); color: white; font-size: 0.72rem; font-weight: 700; }
  .tg-seg-title { font-weight: 700; color: var(--ink); font-size: 0.9rem; }
  .tg-seg-meta { color: var(--muted); font-size: 0.78rem; }
  .tg-code { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 0.8rem; color: #0b5c55; background: #f2f7f5; border-radius: 6px; padding: 0.35rem 0.5rem; margin-top: 0.4rem; word-break: break-word; }
  .tg-small { color: var(--muted); font-size: 0.78rem; }
  .tg-footer { margin-top: 2rem; padding-top: 1rem; border-top: 1px solid var(--line); color: var(--muted); font-size: 0.76rem; }
  div[data-testid="stMetricValue"] { font-size: 1.4rem; }
  .stTabs [data-baseweb="tab-list"] { gap: 0.25rem; border-bottom: 1px solid var(--line); }
  .stTabs [data-baseweb="tab"] { padding: 0.5rem 0.9rem; }
  .stTabs [aria-selected="true"] { background: var(--card); border-radius: 8px 8px 0 0; }
  code { color: #0b5c55; }
</style>
""",
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------- #
# cached helpers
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


def _json_bytes(obj) -> bytes:
    return (json.dumps(obj, indent=2, default=float) + "\n").encode()


def _badge(verdict: str) -> str:
    cls = "tg-badge-attack" if verdict == "attack" else "tg-badge-normal"
    return f'<span class="tg-badge {cls}">{html.escape(verdict)}</span>'


def _stat(label: str, value: str, sub: str = "") -> str:
    return (
        f'<div class="tg-stat"><div class="tg-stat-label">{html.escape(label)}</div>'
        f'<div class="tg-stat-value">{value}</div>'
        f'<div class="tg-stat-sub">{html.escape(sub)}</div></div>'
    )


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
        f'<span>threshold {threshold:.2f}</span><span>scale {hi:.1f}</span></div>'
    )


# --------------------------------------------------------------------------- #
# sidebar
# --------------------------------------------------------------------------- #
try:
    champ_bundle = champion_bundle()
    run_bundle = runner_bundle()
    config = model_config()
except Exception as exc:  # pragma: no cover - deployment sanity
    st.error(f"Could not load the frozen model bundles: {exc}")
    st.stop()

FROZEN_THRESHOLD = default_threshold()

with st.sidebar:
    st.markdown(
        '<div class="tg-kicker">TraceGuard</div>'
        '<div style="font-size:1.05rem;font-weight:700;color:#14201e;line-height:1.2;">'
        "Detection settings</div>",
        unsafe_allow_html=True,
    )
    st.caption("The score is fixed; only the decision line moves.")
    threshold_slider = st.slider(
        "Decision threshold",
        min_value=0.0,
        max_value=10.0,
        value=round(FROZEN_THRESHOLD, 2),
        step=0.05,
        help=f"Frozen threshold = {FROZEN_THRESHOLD:.4f} "
        f"({threshold_source()}, the 95th percentile of validation normal scores).",
        key="threshold_slider",
    )
    # keep the exact frozen threshold while the slider sits at its default
    threshold = (
        FROZEN_THRESHOLD
        if abs(threshold_slider - round(FROZEN_THRESHOLD, 2)) < 1e-9
        else threshold_slider
    )
    compare = st.toggle("Compare with runner-up (kNN)", value=False, key="compare_toggle")
    with st.expander("Explanation detail", expanded=False):
        top_segments = st.slider(
            "Suspicious segments", 1, 6, DEFAULT_TOP_SEGMENTS, key="segments_slider"
        )
        top_features = st.slider(
            "Top transitions", 3, 10, DEFAULT_TOP_FEATURES, key="features_slider"
        )

    st.divider()
    st.markdown("**Frozen model**")
    st.markdown(
        f"**Markov order 8** · mean surprisal<br>"
        f'<span class="tg-small">threshold {FROZEN_THRESHOLD:.2f} · '
        f"trained on {config.get('fitted_on', {}).get('split', 'train normals')}</span>",
        unsafe_allow_html=True,
    )
    if compare:
        st.markdown(
            f"**kNN · cosine** · runner-up<br>"
            f'<span class="tg-small">threshold {float(run_bundle["threshold"]):.4f} · '
            "different score scale</span>",
            unsafe_allow_html=True,
        )
    st.divider()
    st.markdown(
        '<span class="tg-small">Local fallback: <code>streamlit run app/streamlit_app.py</code><br>'
        "Report: <code>reports/TraceGuard_Report.pdf</code></span>",
        unsafe_allow_html=True,
    )

# --------------------------------------------------------------------------- #
# header
# --------------------------------------------------------------------------- #
st.markdown(
    """
<div class="tg-hero">
  <div class="tg-kicker">System-call anomaly detection · ADFA-LD</div>
  <h1>Read a syscall trace like a story.</h1>
  <p>TraceGuard learns what normal program behavior looks like, then flags traces that
  deviate from it. Paste a sequence, upload a file, or open a held-out demo trace to see
  the score, the decision, and the exact transitions that drove it.</p>
  <div class="tg-pills">
    <span class="tg-pill tg-pill-accent">Markov champion</span>
    <span class="tg-pill">mean surprisal</span>
    <span class="tg-pill">threshold = validation q95</span>
    <span class="tg-pill">CPU only · no deep learning</span>
  </div>
</div>
""",
    unsafe_allow_html=True,
)

tab_analyze, tab_batch, tab_validation, tab_about = st.tabs(
    ["Analyze a trace", "Batch scoring", "Validation", "Method & limits"]
)

# --------------------------------------------------------------------------- #
# helpers for analysis
# --------------------------------------------------------------------------- #
def _render_result(res: dict, parsed, source_note: str) -> None:
    champ = res["champion"]
    runner = res.get("runner")
    score = float(champ["score"])
    thr = float(champ["threshold"])
    verdict = champ["verdict"]
    verdict_html = _badge(verdict)
    color = "var(--red)" if verdict == "attack" else "var(--teal)"

    st.markdown(
        '<div class="tg-stats">'
        + _stat("Anomaly score", f"{score:.2f}", "mean surprisal per transition")
        + _stat("Verdict", verdict_html, f"threshold {thr:.2f}")
        + _stat("Trace length", f"{len(res['tokens']):,}", "syscalls scored")
        + _stat("Latency", f"{champ['meta'].get('latency_ms', 0):.2f} ms", "single trace, this request")
        + "</div>",
        unsafe_allow_html=True,
    )
    st.markdown(_gauge(score, thr), unsafe_allow_html=True)
    if abs(thr - FROZEN_THRESHOLD) > 1e-9:
        st.caption(f"Threshold slider is overriding the frozen value ({FROZEN_THRESHOLD:.2f}).")

    if runner:
        r_thr = float(runner["threshold"])
        r_score = float(runner["score"])
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(
                f'<div class="tg-callout"><strong>Champion · Markov</strong><br>'
                f'<span style="font-size:1.5rem;font-weight:700;">{score:.2f}</span> '
                f"{_badge(verdict)}<br>"
                f'<span class="tg-small">threshold {thr:.2f} · mean surprisal</span></div>',
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                f'<div class="tg-callout"><strong>Runner-up · kNN</strong><br>'
                f'<span style="font-size:1.5rem;font-weight:700;">{r_score:.4f}</span> '
                f"{_badge(runner['verdict'])}<br>"
                f'<span class="tg-small">threshold {r_thr:.4f} · nearest-normal distance</span></div>',
                unsafe_allow_html=True,
            )
        st.caption(
            "The two scores live on different scales (Markov surprisal vs kNN distance); "
            "compare verdicts, not raw values."
        )

    if res["warnings"]:
        for warning in res["warnings"]:
            st.warning(warning)

    # chart ---------------------------------------------------------------- #
    df = series_frame(res)
    if not df.empty:
        q95 = float(df.attrs.get("q95", 0.0))
        segs = champ.get("top_segments", [])
        st.markdown("#### Where the trace looks unusual")
        st.caption(
            "Each scored position is one syscall conditioned on the previous five. "
            f"The dashed line is the training-normal 95th percentile ({q95:.2f}); "
            "red points and shaded bands are the segments the explanation ranks highest."
        )
        chart = _surprisal_chart(df, q95, segs)
        st.altair_chart(chart, width="stretch")

    left, right = st.columns([1.05, 1.0])
    with left:
        st.markdown("#### Suspicious segments")
        segs = champ.get("top_segments", [])
        if not segs:
            st.markdown(
                '<div class="tg-callout">No contiguous run crosses the training q95 line. '
                "The score comes from the overall level of surprise, not one hot spot.</div>",
                unsafe_allow_html=True,
            )
        for i, seg in enumerate(segs, 1):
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
    with right:
        st.markdown("#### Top surprising transitions")
        feats = champ.get("top_features", [])
        if feats and feats[0].get("kind") == "transition":
            table = pd.DataFrame(
                [
                    {
                        "position": f["position"],
                        "transition": f["transition"],
                        "surprisal": round(float(f["surprisal"]), 2),
                        "≥ q95": "yes" if f["above_q95"] else "no",
                    }
                    for f in feats
                ]
            )
            st.dataframe(table, hide_index=True, width="stretch")
        elif feats:
            table = pd.DataFrame(
                [
                    {
                        "feature": f["name"],
                        "z-score": round(float(f["z"]), 2),
                        "count": f["count"],
                    }
                    for f in feats
                ]
            )
            st.dataframe(table, hide_index=True, width="stretch")
            st.caption("Runner-up view: features whose count deviates most from training normals.")

        with st.expander("Raw trace and download", expanded=False):
            st.caption(source_note)
            preview = " ".join(str(t) for t in res["tokens"][:120])
            st.code(preview + (" …" if len(res["tokens"]) > 120 else ""), language=None)
            st.download_button(
                "Download result as JSON",
                _json_bytes({"tokens": res["tokens"], **res}),
                file_name="traceguard_result.json",
                mime="application/json",
                width="stretch",
            )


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
        points = (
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
        layers.append(points)
    qline = (
        alt.Chart(pd.DataFrame({"q95": [q95]}))
        .mark_rule(color="#b45309", strokeDash=[5, 4], strokeWidth=1.2)
        .encode(y="q95:Q")
    )
    layers.append(qline)
    if segments:
        bands_df = pd.DataFrame(
            [
                {
                    "start": int(s["start"]) + 1,
                    "end": min(int(s["end"]) + 2, len(df) + 1),
                    "rank": f"#{i}",
                }
                for i, s in enumerate(segments, 1)
            ]
        )
        bands = (
            alt.Chart(bands_df)
            .mark_rect(color="#b42318", opacity=0.075)
            .encode(x=alt.X("start:Q", title=None), x2="end:Q")
        )
        layers.insert(0, bands)
    chart = (
        alt.layer(*layers)
        .properties(height=330)
        .configure_view(stroke=None)
        .configure_axis(gridColor="#e8e5dd", domain=False, labelColor="#5f5b55", titleColor="#5f5b55")
        .interactive()
    )
    return chart


# --------------------------------------------------------------------------- #
# tab 1 — analyze
# --------------------------------------------------------------------------- #
with tab_analyze:
    mode = st.radio(
        "Input source",
        ["Demo trace", "Paste syscall ids", "Upload file"],
        horizontal=True,
        label_visibility="collapsed",
    )

    text: str | None = None
    source_note = ""

    if mode == "Demo trace":
        items = _manifest()
        if not items:
            st.error("Demo samples are missing. Run `python -m app.make_demo_samples`.")
        else:
            labels = {item["file"]: f'{item["label"]} · {item["n_tokens"]} syscalls' for item in items}
            c1, c2 = st.columns([1.6, 1.0])
            with c1:
                picked = st.selectbox(
                    "Held-out demo trace",
                    list(labels),
                    format_func=lambda k: labels[k],
                    help="All demo traces come from the held-out seed-0 test split.",
                )
            item = next(i for i in items if i["file"] == picked)
            with c2:
                st.markdown(
                    f'<div style="padding-top:1.75rem;">{_badge(item["true_label"])} '
                    f'<span class="tg-small">true label · frozen score {item["score"]:.2f}</span></div>',
                    unsafe_allow_html=True,
                )
            st.caption(item["description"] + f"  ·  source: `{item['trace_id']}`")
            text = demo_trace(item)
            source_note = f"Demo: {item['label']} ({item['trace_id']})"
    elif mode == "Paste syscall ids":
        text = st.text_area(
            "Syscall ids",
            height=170,
            placeholder="11 6 6 12 33 33 45 …\nOne integer per syscall, separated by spaces, commas or newlines.",
            help="ADFA-LD uses i386 syscall numbers. Unknown ids are smoothed; non-integers are rejected.",
        )
        source_note = "Pasted trace"
    else:
        upload = st.file_uploader(
            "Upload a trace (.txt)",
            type=["txt"],
            help="Whitespace-, comma- or newline-separated syscall ids. Use Batch scoring for CSV.",
        )
        if upload is not None:
            text = upload.getvalue().decode("utf-8", errors="replace")
            source_note = f"Uploaded: {upload.name}"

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
            _render_result(res, parsed, source_note)

# --------------------------------------------------------------------------- #
# tab 2 — batch
# --------------------------------------------------------------------------- #
with tab_batch:
    st.markdown("#### Score many traces at once")
    st.caption(
        "Upload a CSV with a `trace_id` column and a `trace` column (whitespace-separated ids), "
        "or select several `.txt` traces. Results include the verdict at the current threshold "
        f"({threshold:.2f}) and can be downloaded as CSV."
    )

    template_items = _manifest()
    if template_items:
        template = pd.DataFrame(
            [
                {
                    "trace_id": item["id"],
                    "trace": " ".join(demo_trace(item).split()),
                }
                for item in template_items
            ]
        )
        st.download_button(
            "Download CSV template (the 7 demo traces)",
            template.to_csv(index=False).encode(),
            file_name="traceguard_batch_template.csv",
            mime="text/csv",
        )

    uploads = st.file_uploader(
        "Batch files",
        type=["csv", "txt"],
        accept_multiple_files=True,
        help="One CSV, or one or more .txt traces. CSV needs a trace/tokens/syscalls column.",
    )

    items: list[tuple[str, str]] = []
    if uploads:
        csv_files = [u for u in uploads if u.name.lower().endswith(".csv")]
        txt_files = [u for u in uploads if not u.name.lower().endswith(".csv")]
        if csv_files:
            if len(csv_files) > 1:
                st.error("Upload one CSV at a time (or use several .txt files).")
            else:
                try:
                    items = read_batch_csv(csv_files[0])
                except TraceParseError as exc:
                    st.error(str(exc))
        else:
            for upload in txt_files:
                items.append((upload.name, upload.getvalue().decode("utf-8", errors="replace")))

    if items:
        st.caption(f"{len(items):,} trace(s) ready to score.")
        if st.button("Score batch", type="primary"):
            bar = st.progress(0.0, text="Scoring traces…")
            df, errors = batch_score(
                items, threshold=threshold, compare=compare, progress=lambda p: bar.progress(p)
            )
            bar.empty()
            st.session_state["batch_df"] = df
            st.session_state["batch_errors"] = errors
            st.session_state["batch_n"] = len(items)

    df = st.session_state.get("batch_df")
    if isinstance(df, pd.DataFrame) and not df.empty:
        errors = st.session_state.get("batch_errors", [])
        n_total = st.session_state.get("batch_n", len(df))
        flagged = int((df["verdict"] == "attack").sum()) if "verdict" in df else 0
        med_ms = float(df["latency_ms"].median()) if "latency_ms" in df else 0.0
        st.markdown(
            '<div class="tg-stats">'
            + _stat("Traces scored", f"{len(df):,}", f"{len(errors)} rejected")
            + _stat("Flagged as attack", f"{flagged:,}", f"threshold {threshold:.2f}")
            + _stat("Median latency", f"{med_ms:.2f} ms", "per trace")
            + _stat("Batch size", f"{n_total:,}", "uploaded rows/files")
            + "</div>",
            unsafe_allow_html=True,
        )
        show = df.copy()
        if "runner_score" in show and not compare:
            show = show.drop(columns=[c for c in ("runner_score", "runner_verdict") if c in show])
        st.dataframe(show, hide_index=True, width="stretch")
        st.download_button(
            "Download results CSV",
            df.to_csv(index=False).encode(),
            file_name="traceguard_batch_results.csv",
            mime="text/csv",
            type="primary",
        )
        if errors:
            with st.expander(f"{len(errors)} rejected row(s)", expanded=False):
                st.dataframe(pd.DataFrame(errors), hide_index=True, width="stretch")
    elif items:
        st.info("Press **Score batch** to run the model.")
    else:
        st.info("Upload files or use the CSV template to try batch scoring.")

# --------------------------------------------------------------------------- #
# tab 3 — validation
# --------------------------------------------------------------------------- #
with tab_validation:
    st.markdown("#### Reproducibility checks")
    st.caption(
        "The app must reproduce the frozen notebook/model scores exactly. The test scores 10 held-out "
        "normals and 10 held-out attacks (at least one per attack type) through the app path and compares "
        "them with the direct frozen-bundle path. Latency is measured after a warm-up."
    )

    saved = _validation_file()
    cases = _cases()
    saved_csv = _consistency_csv()

    c1, c2 = st.columns([1, 1])
    with c1:
        run_now = st.button("Re-run 20-trace consistency test", type="primary", width="stretch")
    with c2:
        latency_now = st.button("Measure latency (50 runs)", width="stretch")

    if "validation_live" not in st.session_state:
        st.session_state["validation_live"] = None
    if "latency_live" not in st.session_state:
        st.session_state["latency_live"] = None

    if run_now:
        if not cases:
            st.error("Validation cases are missing. Run `python -m app.make_validation`.")
        else:
            with st.spinner("Scoring 20 held-out traces through the app…"):
                live = run_consistency(cases)
                st.session_state["validation_live"] = live

    if latency_now:
        with st.spinner("Timing a typical trace…"):
            st.session_state["latency_live"] = measure_latency(n_runs=50)

    df = st.session_state.get("validation_live")
    if not isinstance(df, pd.DataFrame) or df.empty:
        df = saved_csv

    if isinstance(df, pd.DataFrame) and not df.empty:
        max_diff = float(df["abs_diff"].max())
        matches = int(df["match"].sum())
        detected = int(((df["true_label"] == "attack") & (df["app_verdict"] == "attack")).sum())
        false_alarms = int(((df["true_label"] == "normal") & (df["app_verdict"] == "attack")).sum())
        st.markdown(
            '<div class="tg-stats">'
            + _stat("Max score difference", f"{max_diff:.1e}", "app vs frozen bundle")
            + _stat("Verdicts matching", f"{matches}/{len(df)}", "at the frozen threshold")
            + _stat("Attack coverage", f"{df.loc[df.true_label == 'attack', 'attack_type'].nunique()}", "attack types")
            + _stat("Detected attacks", f"{detected}/10", f"{false_alarms}/10 false alarms")
            + "</div>",
            unsafe_allow_html=True,
        )
        if max_diff < 1e-9:
            st.success("Exact score equality: the app calls the same frozen function, not a reimplementation.")
        else:
            st.warning(
                f"Scores differ by up to {max_diff:.2e}. This can happen if the deployment installed "
                "different numeric library versions; verdicts are checked separately."
            )

        left, right = st.columns([1.1, 1.0])
        with left:
            st.markdown("##### App score vs frozen reference")
            lo = 0.0
            hi = float(max(df["reference_score"].max(), df["app_score"].max()) * 1.08 + 1e-9)
            identity = pd.DataFrame({"x": [lo, hi], "y": [lo, hi]})
            pts = (
                alt.Chart(df)
                .mark_circle(size=80, opacity=0.85)
                .encode(
                    x=alt.X("reference_score:Q", title="frozen reference score", scale=alt.Scale(domain=[lo, hi])),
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
            line = (
                alt.Chart(identity)
                .mark_line(color="#a8a29e", strokeDash=[5, 4])
                .encode(x="x:Q", y="y:Q")
            )
            chart = (
                alt.layer(line, pts)
                .properties(height=320)
                .configure_view(stroke=None)
                .configure_axis(gridColor="#e8e5dd", domain=False)
            )
            st.altair_chart(chart, width="stretch")
        with right:
            st.markdown("##### Latency")
            latency = st.session_state.get("latency_live") or saved.get("latency") or {}
            if latency:
                st.markdown(
                    '<div class="tg-stats" style="grid-template-columns:repeat(2,minmax(0,1fr));">'
                    + _stat("Median", f"{latency['median_ms']:.2f} ms", f"{latency['n_tokens']} syscalls")
                    + _stat("p95", f"{latency['p95_ms']:.2f} ms", f"{latency['n_runs']} timed runs")
                    + _stat("Throughput", f"{latency['traces_per_second']:.0f}/s", "single process")
                    + _stat("Warm-up", "excluded", "first call not timed")
                    + "</div>",
                    unsafe_allow_html=True,
                )
                st.caption(
                    "Measured on this deployment with `time.perf_counter`, scoring one trace at a time. "
                    "Model loading is cached and excluded from the timed loop."
                )
            else:
                st.info("Press **Measure latency** to time a typical held-out trace.")

        st.markdown("##### Per-trace results")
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

        with st.expander("Test protocol", expanded=False):
            protocol = saved.get("protocol", {})
            st.json(protocol if protocol else {
                "dataset": "ADFA-LD",
                "split": "seed 0, held-out test only",
                "n_normal": 10,
                "n_attack": 10,
                "attack_coverage": "at least one trace per attack type",
                "comparison": "app path vs direct frozen bundle",
            })
            st.caption(
                "The 20 traces and their frozen reference scores are stored in "
                "`reports/app_consistency_cases.json`, so the check runs on the deployed app "
                "without shipping the full ADFA pickle. The detection counts on this small, "
                "fixed sample are not an estimate of test recall."
            )
    else:
        st.info(
            "No validation artefacts found. Run `python -m app.make_validation` in the repository "
            "to build them, then reload this page."
        )

# --------------------------------------------------------------------------- #
# tab 4 — method
# --------------------------------------------------------------------------- #
with tab_about:
    st.markdown("#### What the model is doing")
    a, b = st.columns([1.15, 1.0])
    with a:
        st.markdown(
            """
**Champion — smoothed Markov chain (order 8).** The model learns
`P(next syscall | previous 8 syscalls)` from normal training traces only, with
hierarchical interpolation toward shorter contexts and the unigram prior. Each
transition in a new trace gets a surprisal, `−log P`. The trace score is the
**mean surprisal** over all transitions, so a long run of ordinary behavior cannot
hide a few strange steps completely — but a very long attack with only a short
malicious section can still be diluted. That is the main failure mode.

The decision threshold is the **95th percentile of validation-normal scores**,
which targets a 5% false-positive rate by construction. The slider changes only
this decision line; the underlying score does not move.

**Runner-up — kNN on relative syscall frequencies.** The trace becomes a
relative-frequency vector with an UNK column, is scaled and reduced with SVD
(95% variance), and is scored by distance to its nearest normal training trace
(cosine). It is useful as a second opinion, but its score is a distance, not a
surprisal, so the raw numbers are not comparable with the champion's.
"""
        )
        st.markdown("#### Validation summary")
        saved = _validation_file()
        if saved:
            st.markdown(
                f"- **Score equality:** max difference `{saved.get('max_abs_diff', 0):.1e}` "
                "between app and frozen bundle.\n"
                f"- **Verdict agreement:** {saved.get('verdict_matches', 0)}/"
                f"{saved.get('n_cases', 0)} held-out traces.\n"
                f"- **Latency:** median {saved.get('latency', {}).get('median_ms', 0):.2f} ms, "
                f"p95 {saved.get('latency', {}).get('p95_ms', 0):.2f} ms "
                f"for a {saved.get('latency', {}).get('n_tokens', 0)}-syscall trace."
            )
        else:
            st.caption("Run `python -m app.make_validation` to populate this section.")
    with b:
        st.markdown("#### Frozen model card")
        finals = config.get("final_models", {})
        rows = []
        for key in ("markov", "knn"):
            item = finals.get(key)
            if not item:
                continue
            test = item.get("metrics", {}).get("test_seed0", {})
            rows.append(
                {
                    "model": "Markov (champion)" if key == "markov" else "kNN (runner-up)",
                    "PR-AUC": test.get("pr_auc"),
                    "ROC-AUC": test.get("roc_auc"),
                    "precision": test.get("precision"),
                    "recall": test.get("recall"),
                    "FPR": test.get("fpr"),
                }
            )
        if rows:
            card = pd.DataFrame(rows)
            for col in ("PR-AUC", "ROC-AUC", "precision", "recall", "FPR"):
                card[col] = card[col].map(lambda x: f"{x:.3f}" if isinstance(x, (int, float)) else x)
            st.dataframe(card, hide_index=True, width="stretch")
            st.caption("Seed-0 held-out test metrics from `models/final_config.json`.")
        st.markdown(
            f"""
**Dataset.** ADFA-LD: {5205:,} normal and {746:,} attack traces, six attack
families (Adduser, Hydra FTP/SSH, Java Meterpreter, Meterpreter, Web shell).
Traces are syscall-number sequences. Train contains normals only; the test split
is untouched until the final evaluation.

**Decision threshold.** `{FROZEN_THRESHOLD:.4f}` — {threshold_source()}.
"""
        )
        st.markdown("#### Limits")
        st.markdown(
            "- ADFA-LD is a simulated lab dataset; absolute scores will shift on real hosts.\n"
            "- At the frozen threshold the test recall is about 36% with a 4.5% false-positive rate: "
            "TraceGuard is a triage signal, not an autonomous blocklist.\n"
            "- Very short traces (<10 syscalls) are unstable.\n"
            "- Unseen syscall ids are smoothed, so novelty is not the same as malice.\n"
            "- The mean aggregation dilutes localized attacks in very long traces."
        )
        st.markdown("#### Reproduce")
        st.code(
            "python -m app.make_validation\n"
            "streamlit run app/streamlit_app.py",
            language="bash",
        )

st.markdown(
    '<div class="tg-footer">TraceGuard · classical ML only · frozen bundles are loaded once and reused · '
    "the report lives at <code>reports/TraceGuard_Report.pdf</code></div>",
    unsafe_allow_html=True,
)
