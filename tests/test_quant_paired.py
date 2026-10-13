"""Differenza appaiata di PRR fra le due varianti del confronto quantizzazione
(analysis_lib.quant_paired_differences), aggiunta il 13/10/2026.
1. varianti identiche -> differenza zero e nessuna differenza significativa;
2. un metodo nettamente migliore in bf16 -> differenza positiva e significativa,
   mentre un metodo identico nelle due varianti resta non significativo;
3. l'accuracy delle due varianti e' riportata accanto."""
import numpy as np, pandas as pd
import analysis_lib as AL

rng = np.random.default_rng(1)
n = 400
q_q = (rng.uniform(size=n) < 0.5).astype(float)
q_f = q_q.copy()
q_f[:20] = 1 - q_f[:20]          # bf16 sbaglia/azzecca qualche domanda diversa

def cell(label, q, buono, uguale):
    return pd.DataFrame({"model": label, "dataset": "D", "instance_index": np.arange(n),
                         "quality": q, "buono": buono, "uguale": uguale})

rumore = rng.normal(0, 1, n)
# "uguale": stesso punteggio nelle due varianti, scorrelato dalla correttezza
# "buono": in bf16 ordina quasi perfettamente, in 4 bit e' rumore
per = pd.concat([cell("M 4-bit nf4", q_q, rumore, rumore),
                 cell("M bf16", q_f, -q_f + rng.normal(0, 0.05, n), rumore)], ignore_index=True)
res = AL.quant_paired_differences(per, n_resamples=300).set_index("method")
assert res.loc["buono", "diff_bf16_minus_4bit"] > 0.5 and res.loc["buono", "significant_bonferroni"], res.loc["buono"]
assert not res.loc["uguale", "significant_bonferroni"], res.loc["uguale"]
assert abs(res.loc["buono", "acc_4bit"] - q_q.mean()) < 1e-9 and abs(res.loc["buono", "acc_bf16"] - q_f.mean()) < 1e-9
print("OK 1: metodo migliore in bf16 significativo, metodo identico no; accuracy delle due varianti riportata")

same = pd.concat([cell("M 4-bit nf4", q_q, rumore, rumore), cell("M bf16", q_q, rumore, rumore)], ignore_index=True)
res = AL.quant_paired_differences(same, n_resamples=200)
assert np.allclose(res["diff_bf16_minus_4bit"], 0) and not res["significant_bonferroni"].any()
print("OK 2: varianti identiche -> differenza zero, nessuna differenza significativa")
print("CONFRONTO APPAIATO QUANTIZZAZIONE OK")
