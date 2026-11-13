# Split sizes (pooled protocol, per seed)

| seed | train normal | val normal | test normal | val attack | test attack | train dupes removed |
|---|---|---|---|---|---|---|
| 0 | 2003 | 1041 | 1041 | 223 | 523 | 1120 |
| 1 | 2034 | 1041 | 1041 | 223 | 523 | 1089 |
| 2 | 1994 | 1041 | 1041 | 223 | 523 | 1129 |
| 3 | 1987 | 1041 | 1041 | 223 | 523 | 1136 |
| 4 | 2009 | 1041 | 1041 | 223 | 523 | 1114 |

Protocol: all normals pooled 60/20/20 (train/val/test, dedupe train only);
attacks 30% val / 70% test stratified by type; no attacks in train.
Files: `data/processed/splits/seed_{k}.json` (trace_id lists).
