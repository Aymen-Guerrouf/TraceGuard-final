# Data — sources, verification, terms

Raw data is never committed (`data/raw/*` is git-ignored). This file records exactly
where each dataset came from and what was verified on download (Phase 1 requirement).

---

## ADFA-LD (primary dataset) — verified 2026-11-13

Linux host-based intrusion detection dataset: system-call traces, one file = one trace =
one line of space-separated integers. Published by UNSW Canberra (Creech & Hu).

### Folder structure (canonical)

```
ADFA-LD/
├── ADFA-LD+Syscall+List.txt     # syscall id -> name mapping (keep! used in Phase 13)
├── Training_Data_Master/        #   833 files, normal, flat
├── Validation_Data_Master/      # 4,372 files, normal, flat
└── Attack_Data_Master/          #   746 files in 60 numbered subfolders (6 attack types x 10 rounds)
```

### Syscall numbering platform (verified 2026-11-13 — matters for every name/label!)

The dataset's syscall ids follow the **32-bit i386 table** (`data/raw/syscall_32.tbl`,
from Linux `arch/x86/entry/syscalls/syscall_32.tbl`), NOT x86-64 and NOT the
asm-generic header (`ADFA-LD+Syscall+List.txt`) shipped with some mirrors.

Evidence: all 175 distinct ids in the traces exist in the i386 table (0 unmatched);
top ids are the profile of a 32-bit web/db server — 3 read, 4 write, 5 open, 6 close,
168 poll, 192 mmap2 (i386-only), 195 stat64, 197 fstat64, 240 futex, 265 clock_gettime;
max id 340 = open_by_handle_at (kernel 2.6.39, 2011 — matches the collection era).

Notable: **`rt_sigreturn` (id 173) appears ONLY in attack traces (Java_Meterpreter)** —
consistent with sigreturn-oriented payload behavior; good explainability material.

### Sources used

| What | Where |
|---|---|
| Zip actually extracted (`data/raw/adfa-ld/`) | GitHub mirror: https://github.com/verazuo/a-labelled-version-of-the-ADFA-LD-dataset (`ADFA-LD.zip`) |
| Cross-check copy | Kaggle: https://www.kaggle.com/datasets/yianqaq/adfa-ld |
| Original publisher | UNSW: https://research.unsw.edu.au/projects/adfa-ids-datasets |

### Cross-verification result

- Both copies: **5,952 files each, 0 byte-differences** on all common files (md5).
- Kaggle copy had one extra non-trace file (`Validation_Data_Master/.DS_Store`, macOS junk) — ignored.
- The Kaggle dataset additionally bundles third-party coursework (`TRAINING/`, `VALIDATE/`,
  `run.py`, an assignment PDF) — **not part of the dataset, not used**.

### Parse results (`src/data.py`, cached in `data/processed/adfa_traces.pkl`)

| Split folder | Label | Traces |
|---|---|---|
| Training_Data_Master | 0 (normal) | 833 |
| Validation_Data_Master | 0 (normal) | 4,372 |
| Attack_Data_Master | 1 (attack) | 746 |
| **Total** | | **5,951** (0 corrupted, 0 empty, 0 non-integer tokens) |

Attack traces by type: Adduser 91 · Hydra_FTP 162 · Hydra_SSH 176 ·
Java_Meterpreter 124 · Meterpreter 75 · Web_Shell 118.

**Important:** 2,467 of 5,205 normal traces (47.4%) are members of exact-duplicate groups
(+24 attack duplicates). Deduplication before splitting is therefore mandatory — see plan §3.3.

Vocabulary: 174 distinct syscall ids appear in normal traces.

### Terms / citation

Research-use dataset; verify the current terms on the UNSW page before publishing. Cite:
- G. Creech & J. Hu, *A Semantic Approach to Host-based Intrusion Detection Systems Using
  Contiguous and Discontiguous System Call Patterns*, IEEE Trans. Computers, 2013.
- G. Creech & J. Hu, *Generation of a new IDS test dataset: Time to retire the KDD collection*, IEEE WCNC 2013.

---

## HDFS (Loghub) — secondary dataset — verified 2026-11-13

- Kaggle: https://www.kaggle.com/datasets/tamaniwilliams/hdfs-v1-loghub-dataset-archive
- Upstream: https://github.com/logpai/loghub (HDFS folder; block-level anomaly labels).
- Role: generalization check (E9) on log-event sequences instead of syscalls.

### Files used (preprocessed — the 1.5 GB raw `HDFS.log` is NOT needed)

| File | Content |
|---|---|
| `Event_traces.csv` | BlockId → EventId sequence (`Features` column) — the traces |
| `anomaly_label.csv` | BlockId → Normal/Anomaly — **the** anomaly labels |
| `HDFS.log_templates.csv` | EventId → log template text (explainability) |

Caution: `Event_traces.csv` also carries a `Label` column ("Success") which is a job-status
label, not the anomaly label — ignored.

### Subsample (cached in `data/processed/hdfs_traces.pkl`)

50,000 normal blocks (seeded sample) + **all 16,838 anomalies** = 66,838 blocks.
Trace length: 2–284 events (median 19). 29 distinct event ids in the subsample.
**88% of blocks are exact duplicates** (59,152 repeat copies) — dedupe-train is essential;
with train-only dedupe the train side holds only unique sequences (report this).
