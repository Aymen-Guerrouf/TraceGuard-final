---
title: TraceGuard
emoji: 🛡️
colorFrom: indigo
colorTo: green
sdk: docker
app_port: 8501
pinned: false
license: mit
short_description: Score syscall traces and see which transitions look unusual.
---

# TraceGuard

Anomaly detection for system-call traces. The app loads a frozen Markov model,
scores a pasted/uploaded/demo trace, and shows the per-transition surprise, the
most suspicious segments, and the top contributing transitions.

- **Analyze:** demo trace, paste, or `.txt` upload; threshold slider; optional
  winner-vs-runner comparison.
- **Batch scoring:** CSV or multiple `.txt` files with a results CSV download.
- **Validation:** 10 held-out normals + 10 held-out attacks reproduce the frozen
  bundle scores exactly; latency is measured live.
- **Method:** smoothed order-5 Markov chain, mean surprisal, threshold = 95th
  percentile of validation-normal scores.

Full project, report and reproduction steps:
<https://github.com/Aymen-Guerrouf/TraceGuard-final>
