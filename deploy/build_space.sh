#!/usr/bin/env bash
# Stage the minimal Hugging Face Space in a temp directory.
#
#   ./deploy/build_space.sh [OUT_DIR]
#
# The Space only needs the serving code (app/), the frozen bundles, the syscall
# name table, demo traces and the validation artefacts. It deliberately does not
# ship the ADFA pickle or the notebooks.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${1:-/tmp/traceguard_space}"
HERE="$ROOT/deploy/hf_space"

rm -rf "$OUT"
mkdir -p "$OUT"/{app,src,models,data/demo_samples,reports,.streamlit}

cp "$HERE/README.md" "$HERE/requirements.txt" "$HERE/runtime.txt" "$HERE/Dockerfile" "$OUT/"
cp "$ROOT/app/__init__.py" "$ROOT/app/core.py" "$ROOT/app/streamlit_app.py" "$OUT/app/"
cp "$ROOT/src/__init__.py" "$ROOT/src/data.py" "$ROOT/src/explain.py" \
   "$ROOT/src/models.py" "$ROOT/src/features.py" "$OUT/src/"
cp "$ROOT/models/final_pipeline.joblib" "$ROOT/models/runnerup_pipeline.joblib" \
   "$ROOT/models/final_config.json" "$OUT/models/"
cp "$ROOT/data/syscall_names_i386.json" "$OUT/data/"
cp "$ROOT"/data/demo_samples/*.txt "$ROOT"/data/demo_samples/manifest.json "$OUT/data/demo_samples/"
cp "$ROOT"/reports/app_consistency.csv "$ROOT"/reports/app_consistency_cases.json \
   "$ROOT"/reports/app_latency.json "$ROOT"/reports/app_validation.json "$OUT/reports/"
cp "$ROOT/.streamlit/config.toml" "$OUT/.streamlit/"

echo "staged $OUT ($(find "$OUT" -type f | wc -l) files, $(du -sh "$OUT" | cut -f1))"
echo "next:"
echo "  hf repos create aymen-grrf/TraceGuard --repo-type space --sdk docker --public"
echo "  hf upload aymen-grrf/TraceGuard $OUT --repo-type space"
