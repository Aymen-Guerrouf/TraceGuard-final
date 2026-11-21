# Findings

Every number on this page is copied from `AGENTS.md`, `reports/results.csv`, or earlier printed outputs and is **[verified]** unless marked otherwise.

## Dataset and EDA

- ADFA-LD pool: 5205 normal traces, 746 attacks; no empty files **[verified]**.
- Attack counts: Hydra_SSH 176, Hydra_FTP 162, Java_Meterpreter 124, Web_Shell 118, Adduser 91, Meterpreter 75; attacks are 12.5% of the pool **[verified]**.
- Vocabulary: 175 distinct syscalls; 85 appear only in normal traces; only ID 173 appears only in attacks, in exactly 1 Java_Meterpreter trace **[verified]**.
- Duplicates: 2083/5205 normal traces and 14/746 attack traces are exact duplicates **[verified]**.
- One normal trace of length 343 appears 968 times; the next most repeated traces occur 40, 38, 36 and 28 times **[verified]**.
- Two sequences occur in both classes: length 180 (1 normal, 5 attacks across 4 types) and length 77 (1 normal, 1 Web_Shell); 6 attack traces (0.8%) are therefore identical to normal traces **[verified]**.
- Length is a weak signal; only Hydra_FTP and Hydra_SSH are visibly shorter, with medians about 196 and 160 **[verified]**.
- ID 168 is about 0.25 of calls in Adduser, Web_Shell and Meterpreter versus about 0.04 in normal; ID 265 is elevated in Adduser, Meterpreter and Java_Meterpreter; ID 78 marks Java_Meterpreter **[verified]**.
- Hydra_FTP and Hydra_SSH are closest to normal in frequency profiles **[verified]**.
- Syscall numbering is x86 32-bit (i386), verified for IDs 3, 5, 6, 168, 173, 192, 195 and 265; other IDs are assumed to follow the same table **[verified for those 8 IDs; assumption for the rest]**.

## Phase 5

- Transition probabilities are normalized over all next syscalls; maximum is 0.746 for `P(192|197)` **[verified]**.
- B2 SVD-50 nearest-train distance medians: novel normals 0.0031, attacks 0.0142 **[verified]**.
- Hydra_FTP and Hydra_SSH are far from train normals in that space: 0.091 and 0.065; Adduser, Meterpreter and Web_Shell sit near normal level **[verified]**.
- Web_Shell has a heavy tail: median 0.00250, p95 0.25404 **[verified]**.
- 2 of 224 validation attacks coincide with train normals in B2 SVD-50 space at distance <= 1e-9 **[verified]**.
- `n_distinct <= 10` covers 64.7% of validation attacks (145/224) and 26.3% of novel validation normals (152/578) **[verified]**.
- `n_distinct` has local spikes at 10, 16 and 26 in train, with counts 97, 108 and 104; the next integers have counts 60, 66 and 47 **[verified]**.
- Near-duplicates are not an issue in B2 space; there is one train group of 60 **[verified]**.

## E0 baselines

Validation only, `threshold_strategy=pct99`, mean ± std over seeds 0–4; copied from `reports/results.csv` **[verified]**:

| model | view | ROC-AUC | PR-AUC | Recall@1%FPR | Recall@5%FPR | Prevalence | n_pos | n_neg |
|---|---|---|---:|---:|---:|---:|---:|---:|
| random | full | 0.5102 ± 0.0085 | 0.1923 ± 0.0071 | 0.0125 ± 0.0049 | 0.0705 ± 0.0143 | 0.1771 ± 0.0000 | 224.0 ± 0.0 | 1041.0 ± 0.0 |
| random | novel | 0.5097 ± 0.0105 | 0.2983 ± 0.0082 | 0.0135 ± 0.0064 | 0.0727 ± 0.0147 | 0.2752 ± 0.0052 | 222.8 ± 0.8 | 587.0 ± 15.0 |
| length | full | 0.4798 ± 0.0211 | 0.1733 ± 0.0083 | 0.0027 ± 0.0040 | 0.0250 ± 0.0040 | 0.1771 ± 0.0000 | 224.0 ± 0.0 | 1041.0 ± 0.0 |
| length | novel | 0.4385 ± 0.0256 | 0.2370 ± 0.0087 | 0.0000 ± 0.0000 | 0.0135 ± 0.0055 | 0.2752 ± 0.0052 | 222.8 ± 0.8 | 587.0 ± 15.0 |
| neg_n_distinct | full | 0.8074 ± 0.0094 | 0.4236 ± 0.0158 | 0.0018 ± 0.0024 | 0.1955 ± 0.0287 | 0.1771 ± 0.0000 | 224.0 ± 0.0 | 1041.0 ± 0.0 |
| neg_n_distinct | novel | 0.7386 ± 0.0207 | 0.4745 ± 0.0242 | 0.0036 ± 0.0037 | 0.0745 ± 0.0593 | 0.2752 ± 0.0052 | 222.8 ± 0.8 | 587.0 ± 15.0 |
| unseen_ngram_ratio | full | 0.6135 ± 0.0149 | 0.3541 ± 0.0299 | 0.1509 ± 0.0399 | 0.2759 ± 0.0324 | 0.1771 ± 0.0000 | 224.0 ± 0.0 | 1041.0 ± 0.0 |
| unseen_ngram_ratio | novel | 0.5859 ± 0.0160 | 0.4235 ± 0.0293 | 0.1194 ± 0.0311 | 0.2334 ± 0.0273 | 0.2752 ± 0.0052 | 222.8 ± 0.8 | 587.0 ± 15.0 |

Bar to beat on validation, novel view: ROC-AUC 0.74 and PR-AUC 0.47 (`neg_n_distinct`); recall at 1% / 5% FPR 0.12 / 0.23 (`unseen_ngram_ratio`) **[verified]**.

## Caveats

- The `full` view is inflated by exact copies of training traces; the `novel` view removes them **[verified]**.
- Integer-valued scorers have score ties. `neg_n_distinct` realizes FPR 0.043 at `pct95` and 0.007 at `pct99`, distorting `recall_at_fpr` and percentile thresholds **[verified]**.
- `f1best` is selected and evaluated on the same validation traces, so it is in-sample and optimistic **[verified]**.
- At 1% FPR on the novel validation view, seed 0 has 578 normal traces, so the operating point is about 5.8 false positives, i.e. about 6 normals **[verified]**.
- Compare recall at fixed FPR only between continuous scorers; integer-valued baselines are not directly comparable on that metric **[verified]**.
