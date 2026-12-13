"""TraceGuard — minimal demo interface.

Run:
    streamlit run app/streamlit_app.py

Upload a .txt file containing integer syscall ids separated by spaces,
commas or newlines. The app scores it with the frozen model and shows the
verdict plus the most suspicious transitions. No training, tabs or charts.
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core import (  # noqa: E402
    TraceParseError,
    analyze_tokens,
    parse_trace_text,
)

st.set_page_config(
    page_title="TraceGuard — trace test",
    page_icon="🛡️",
    layout="centered",
)

st.title("TraceGuard")
st.write(
    "Upload a syscall trace and check whether it looks like **normal** behavior "
    "or an **attack**."
)

uploaded = st.file_uploader(
    "Syscall trace (.txt)",
    type=["txt"],
    help="Integer syscall ids separated by spaces, commas or newlines.",
)

if uploaded is None:
    st.info("No file selected yet. Upload `test_trace.txt` from the repository root to try it.")
    st.caption("Sample trace `test_trace.txt` is expected to come back as **ATTACK**.")
    st.stop()

try:
    text = uploaded.getvalue().decode("utf-8", errors="replace")
    parsed = parse_trace_text(text, source=uploaded.name)
    with st.spinner("Scoring trace…"):
        result = analyze_tokens(parsed.tokens)
except TraceParseError as exc:
    st.error(str(exc))
    st.stop()
except Exception as exc:  # keep the demo from crashing on a bad bundle
    st.error(f"Could not score this trace: {exc}")
    st.stop()

champ = result["champion"]
score = float(champ["score"])
threshold = float(champ["threshold"])
verdict = champ["verdict"]

if verdict == "attack":
    st.error("**Attack** — this trace looks unusual compared with normal system behavior.")
else:
    st.success("**Normal** — this trace looks consistent with normal system behavior.")

col1, col2, col3 = st.columns(3)
col1.metric("Verdict", verdict.upper())
col2.metric("Anomaly score", f"{score:.3f}")
col3.metric("Threshold", f"{threshold:.3f}")

st.caption(
    f"{parsed.n_tokens:,} syscalls · model: {champ['meta']['model']} · "
    f"{champ['meta'].get('latency_ms', 0):.1f} ms"
)

for warning in result.get("warnings", []):
    st.warning(warning)

features = champ.get("top_features") or []
if features:
    st.subheader("Most suspicious transitions")
    st.caption("Higher surprisal means the transition is rarer under normal behavior.")
    st.table(
        [
            {
                "position": item.get("position"),
                "transition": item.get("transition"),
                "surprisal": item.get("surprisal"),
                "above normal limit": "yes" if item.get("above_q95") else "no",
            }
            for item in features
        ]
    )
else:
    st.write("No individual suspicious transition stood out.")

with st.expander("Trace details"):
    st.write(f"File: `{uploaded.name}`")
    st.write(f"Scored syscalls: **{parsed.n_tokens:,}**")
    st.write(f"Threshold source: `{champ['meta'].get('threshold_strategy', 'frozen config')}`")
    preview = " ".join(str(token) for token in parsed.tokens[:80])
    st.code(preview + (" …" if parsed.n_tokens > 80 else ""), language=None)
