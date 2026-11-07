# Draft email to Dr. N. Dif — Phase 0 action item

> One of us sends this now (Phase 0 requires it before heavy investment).
> To: n.dif@esi-sba.dz

**Subject:** ML Mini Project topic confirmation — anomaly detection in system-call traces (TraceGuard)

Dear Dr. Dif,

We would like to confirm our mini-project topic before starting the experiments.

- **Topic:** anomaly detection in software behavior — learning what normal execution looks like from Linux system-call sequences and flagging traces that deviate (intrusions, malicious payloads, abnormal runs).
- **Paradigm:** semi-supervised — one-class models trained on normal traces only, unsupervised baselines, a sequence-aware Markov/n-gram model, and self-training / label spreading with a small fraction of labeled attacks.
- **Datasets:** ADFA-LD (primary) + HDFS from Loghub (secondary, generalization check); classical ML only, deployed as a web app that scores user-provided traces.

Does this topic and paradigm fit the brief's expectation of "unsupervised (association) / semi-supervised" work?

Thank you,

Aymen Guerrouf (and team),
2nd year, ESI-SBA
