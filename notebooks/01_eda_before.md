# 01 - EDA before preprocessing
ADFA-LD system-call traces. Run from the repo root (the first cell handles this when launched from `notebooks/`).


```python
import os
if os.path.basename(os.getcwd()) == "notebooks":
    os.chdir("..")

import pandas as pd, numpy as np, matplotlib.pyplot as plt, seaborn as sns
from collections import Counter
from src.config import PROCESSED, FIGURES

FIGURES.mkdir(parents=True, exist_ok=True)
df = pd.read_pickle(PROCESSED / "adfa_traces.pkl")
df["cls"] = df.label.map({0: "normal", 1: "attack"})
sns.set_theme(style="whitegrid")

def save(name):
    plt.tight_layout()
    plt.savefig(FIGURES / f"before_{name}.png", dpi=200)
    plt.show()

print(df.groupby("source_folder").size())
print(df.attack_type.value_counts())
```

    source_folder
    Attack_Data_Master         746
    Training_Data_Master       833
    Validation_Data_Master    4372
    dtype: int64
    attack_type
    normal              5205
    Hydra_SSH            176
    Hydra_FTP            162
    Java_Meterpreter     124
    Web_Shell            118
    Adduser               91
    Meterpreter           75
    Name: count, dtype: int64


## 1. Class balance


```python
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
df.cls.value_counts().plot.bar(ax=ax[0], color=["tab:blue", "tab:red"], rot=0)
ax[0].set_title("Normal vs. attack")
df.attack_type.value_counts().plot.bar(ax=ax[1], rot=45)
ax[1].set_title("Traces per class (attack types)")
save("class_balance")
print("attack share: %.1f%%" % (100 * df.label.mean()))
```


    
![png](01_eda_before_files/01_eda_before_3_0.png)
    


    attack share: 12.5%



```python
df.columns

```




    Index(['trace_id', 'tokens', 'length', 'label', 'attack_type', 'source_folder',
           'cls'],
          dtype='str')



## 2. Trace length


```python
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
sns.histplot(data=df, x="length", hue="cls", bins=60, log_scale=True, element="step", ax=ax[0])
sns.boxplot(data=df, x="attack_type", y="length", ax=ax[1])
ax[1].set_yscale("log"); ax[1].tick_params(axis="x", rotation=45)
save("length")
print(df.groupby("attack_type").length.describe().round(1))
```


    
![png](01_eda_before_files/01_eda_before_6_0.png)
    


                       count   mean    std   min    25%    50%    75%     max
    attack_type                                                              
    Adduser             91.0  460.8  354.3  75.0  223.0  410.0  575.0  2620.0
    Hydra_FTP          162.0  313.2  266.2  94.0  133.5  195.5  381.0  1350.0
    Hydra_SSH          176.0  411.1  529.9  85.0  115.8  159.5  436.0  2712.0
    Java_Meterpreter   124.0  479.9  302.4  78.0  272.0  390.0  678.8  1283.0
    Meterpreter         75.0  465.8  361.5  85.0  160.5  322.0  698.5  1348.0
    Web_Shell          118.0  490.9  463.9  77.0  128.8  309.5  698.5  2161.0
    normal            5205.0  466.9  536.6  77.0  152.0  343.0  444.0  4494.0


## 3. Syscall frequency


```python
cnt = Counter(t for toks in df.tokens for t in toks)
top = cnt.most_common(20)
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].bar([str(k) for k, _ in top], [v for _, v in top])
ax[0].set_title("Top-20 syscalls"); ax[0].set_xlabel("syscall ID"); ax[0].tick_params(axis="x", rotation=90)
freqs = sorted(cnt.values(), reverse=True)
ax[1].loglog(range(1, len(freqs) + 1), freqs, "o-", ms=3)
ax[1].set_title("Rank-frequency (log-log)"); ax[1].set_xlabel("rank"); ax[1].set_ylabel("count")
save("syscall_freq")
print("vocabulary size:", len(cnt))
```


    
![png](01_eda_before_files/01_eda_before_8_0.png)
    


    vocabulary size: 175


## 4. Mean relative-frequency profile per class


```python
V = sorted(cnt); idx = {s: i for i, s in enumerate(V)}
def relfreq(toks):
    v = np.zeros(len(V))
    for t in toks: v[idx[t]] += 1
    return v / len(toks)

X = np.vstack(df.tokens.map(relfreq))
prof = pd.DataFrame(X, columns=V).groupby(df.attack_type.values).mean()
top30 = [k for k, _ in cnt.most_common(30)]
plt.figure(figsize=(14, 4.5))
sns.heatmap(prof[top30], cmap="viridis", cbar_kws={"label": "mean relative frequency"})
plt.xlabel("syscall ID"); plt.ylabel("")
save("heatmap_profiles")
```


    
![png](01_eda_before_files/01_eda_before_10_0.png)
    


## 5. Vocabulary: attack-only syscalls


```python
nv = set(t for toks in df[df.label == 0].tokens for t in toks)
av = set(t for toks in df[df.label == 1].tokens for t in toks)
print("total distinct:", len(nv | av))
print("normal only   :", len(nv - av))
print("attack only   :", sorted(av - nv))
```

    total distinct: 175
    normal only   : 85
    attack only   : [173]


## 6. Duplicates


```python
df["key"] = df.tokens.map(tuple)
print(df.groupby("cls").key.agg(total="size", unique="nunique").assign(duplicates=lambda d: d.total - d.unique))
print("identical in both normal and attack:", len(set(df[df.label == 0].key) & set(df[df.label == 1].key)))
```

            total  unique  duplicates
    cls                              
    attack    746     732          14
    normal   5205    3122        2083
    identical in both normal and attack: 2


## 7. Example traces


```python
nrm = df[df.label == 0].sort_values("length")
atk = df[df.label == 1].sort_values("length")
n, a = nrm.iloc[len(nrm) // 4], atk.iloc[len(atk) // 4]
fig, ax = plt.subplots(2, 1, figsize=(11, 5), sharey=True)
ax[0].plot(n.tokens, ".-", ms=3); ax[0].set_title(f"Normal trace (length {n.length})")
ax[1].plot(a.tokens, ".-", ms=3, color="tab:red"); ax[1].set_title(f"Attack trace: {a.attack_type} (length {a.length})")
ax[1].set_xlabel("position in trace")
for x in ax: x.set_ylabel("syscall ID")
save("example_traces")
```


    
![png](01_eda_before_files/01_eda_before_16_0.png)
    


## 8. Observations
_Fill in after running, with real numbers:_

- Imbalance: ...
- Length (median normal vs. attack, orders of magnitude): ...
- Syscall distribution (Zipf-like?): ...
- Attack-only syscalls (need for `UNK`): ...
- Duplicates (dedupe train only): ...
- Attack types close to normal / hard: ...
