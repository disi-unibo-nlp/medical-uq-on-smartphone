"""Severita' a parita' di difficolta' (analysis_lib.severity_matched), dopo il
miglioramento del 13/10/2026: la difficolta' e' la qualita' media degli altri
modelli, e sulle risposte libere (qualita' continua) viene divisa in fasce.
1. sulla scelta multipla (qualita' 0/1) i livelli sono quelli di prima, cioe'
   il numero di altri modelli che rispondono bene;
2. sulla qualita' continua l'abbinamento agisce davvero: con uno strato fatto
   di domande piu' facili, dopo l'abbinamento la sua qualita' si avvicina a
   quella dell'altro strato, mentre con la vecchia soglia a 0.5 restava uguale."""
import numpy as np, pandas as pd
import analysis_lib as AL

# --- 1. livelli discreti invariati
mean_a = np.array([0, 0.25, 0.5, 1.0, 0.75])
mean_b = np.array([0.25, 0.25, 1.0, 0.0])
la, lb = AL.difficulty_levels(mean_a, mean_b)
assert np.allclose(la, mean_a) and np.allclose(lb, mean_b), (la, lb)
print("OK 1: con qualita' 0/1 i livelli sono le medie degli altri modelli (nessuna fascia)")

# --- 2. qualita' continua: fasce di uguale numerosita' sui due strati insieme
rng = np.random.default_rng(0)
cont_a, cont_b = rng.uniform(0, 0.3, 400), rng.uniform(0, 0.6, 400)
la, lb = AL.difficulty_levels(cont_a, cont_b, n_bins=5)
counts = np.bincount(np.concatenate([la, lb]), minlength=5)
assert len(counts) == 5 and counts.min() >= 150, counts
assert lb.mean() > la.mean(), "lo strato piu' facile deve stare nelle fasce alte"
print("OK 2: qualita' continua divisa in 5 fasce di uguale numerosita':", counts.tolist())

# --- 3. abbinamento effettivo su dati sintetici a risposta libera
models = ["m1", "m2", "m3", "m4"]
n = 300
facilita_a, facilita_b = rng.uniform(0.0, 0.3, n), rng.uniform(0.0, 0.7, n)
rows = []
for ds, fac in (("hard", facilita_a), ("easy", facilita_b)):
    for m in models:
        q = np.clip(fac + rng.normal(0, 0.05, n), 0, 1)
        ue = -q + rng.normal(0, 0.3, n)
        rows.append(pd.DataFrame({"model": m, "dataset": ds, "instance_index": np.arange(n),
                                  "quality": q, "metodo": ue}))
per = pd.concat(rows, ignore_index=True)
res = AL.severity_matched(per, "hard", "easy", n_rep=10)
r = res[res["model"] == "m1"].iloc[0]
gap_full = abs(r["acc_a_full"] - r["acc_b_full"])
gap_matched = abs(r["acc_a_matched"] - r["acc_b_matched"])
assert gap_matched < 0.5 * gap_full, (gap_full, gap_matched)
print(f"OK 3: differenza di qualita' fra gli strati {gap_full:.3f} -> {gap_matched:.3f} dopo l'abbinamento")
print("SEVERITA' A PARITA' DI DIFFICOLTA' OK")
