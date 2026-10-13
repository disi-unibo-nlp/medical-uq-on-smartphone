"""Analisi di potenza (analysis_lib.power_analysis), aggiunta il 13/10/2026:
1. il numero di domande necessario cresce quando la differenza da riconoscere
   diminuisce (circa con il quadrato del rapporto);
2. due metodi con la stessa classifica non vengono usati come coppia (la loro
   differenza e' sempre zero e farebbe credere che basti una domanda)."""
import numpy as np, pandas as pd
import analysis_lib as AL

rng = np.random.default_rng(0)
n = 300
q = (rng.uniform(size=n) < 0.5).astype(float)
cols = {f"m{k}": -q + rng.normal(0, 0.6 + 0.1 * k, n) for k in range(4)}
cols["copia_m0"] = cols["m0"] * 2 + 1          # stessa classifica di m0
per = pd.DataFrame({"model": "M", "dataset": "D", "quality": q, **cols})
r = AL.power_analysis(per, deltas=(0.03, 0.06), top_k=3, n_resamples=100).iloc[0]
assert r["n_needed_delta_0.03"] > r["n_needed_delta_0.06"]
assert 3.0 < r["n_needed_delta_0.03"] / r["n_needed_delta_0.06"] < 5.0, r
assert not ("m0" in r["methods_used"] and "copia_m0" in r["methods_used"]), r["methods_used"]
assert r["sd_paired_difference"] > 1e-3
print("OK: domande necessarie ~ 1/delta^2; metodi con la stessa classifica non accoppiati:", r["methods_used"])
print("POTENZA OK")
