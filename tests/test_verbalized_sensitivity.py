"""Sensibilita' del PRR dei verbalized (analysis_lib.verbalized_sensitivity),
aggiunta il 13/10/2026:
1. senza confidenze anomale le tre versioni del PRR coincidono;
2. una confidenza non estraibile su una risposta sbagliata: contarla come minima
   confidenza alza il PRR rispetto a contarla come massima;
3. una confidenza in percentuale ("95") viene riportata in [0, 1] e conteggiata."""
import numpy as np, pandas as pd
import analysis_lib as AL

rng = np.random.default_rng(0)
n = 200
q = (rng.uniform(size=n) < 0.5).astype(float)
conf = np.clip(0.5 + 0.3 * (q - 0.5) + rng.normal(0, 0.1, n), 0.01, 0.99)
ue = 1 - conf
base = pd.DataFrame({"model": "M", "dataset": "D", "quality": q, "c": ue})
r = AL.verbalized_sensitivity(base, "c").iloc[0]
assert r["parse_failure_rate"] == 0 and r["percent_rate"] == 0
assert np.isclose(r["prr_reported"], r["prr_failure_as_min_confidence"]) and np.isclose(r["prr_reported"], r["prr_percent_rescaled"])
print("OK 1: senza confidenze anomale le tre versioni coincidono")

anom = base.copy()
sbagliate = np.flatnonzero(q == 0)[:20]
anom.loc[sbagliate, "c"] = np.nan
r = AL.verbalized_sensitivity(anom, "c").iloc[0]
assert np.isclose(r["parse_failure_rate"], 20 / n)
assert r["prr_failure_as_min_confidence"] > r["prr_reported"], r
print("OK 2: non estraibili sulle risposte sbagliate -> PRR piu' alto se contate come minima confidenza")

pct = base.copy()
i = np.flatnonzero(q == 1)[0]
pct.loc[i, "c"] = 1 - 95.0           # "Confidence: 95"
r = AL.verbalized_sensitivity(pct, "c").iloc[0]
assert np.isclose(r["percent_rate"], 1 / n)
fixed = base.copy(); fixed.loc[i, "c"] = 1 - 0.95
assert np.isclose(r["prr_percent_rescaled"], AL.verbalized_sensitivity(fixed, "c").iloc[0]["prr_reported"])
print("OK 3: confidenza in percentuale riportata a 0.95 e conteggiata")
print("SENSIBILITA' VERBALIZED OK")
