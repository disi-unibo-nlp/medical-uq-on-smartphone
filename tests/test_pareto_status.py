"""Regola di dominanza della frontiera di Pareto (analysis_lib.pareto_status),
aggiunta il 13/10/2026: un metodo e' chiaramente dominato solo se un altro costa
non di piu' e ha l'intervallo di confidenza tutto sopra il suo; se gli intervalli
si sovrappongono e' dominato solo entro l'incertezza."""
import numpy as np
import analysis_lib as AL

labels = ["economico", "caro_buono", "caro_uguale", "caro_peggiore", "medio_pari"]
cost = [1.0, 5.0, 5.0, 5.0, 2.0]
value = [0.40, 0.50, 0.41, 0.20, 0.395]
ci = [0.02, 0.02, 0.02, 0.02, 0.02]
st = AL.pareto_status(labels, cost, value, ci).set_index("paper_label")
assert st.loc["economico", "status"] == AL.PARETO_FRONTIER
assert st.loc["caro_buono", "status"] == AL.PARETO_FRONTIER
# stesso costo di caro_buono, che ha l'intervallo tutto sopra: chiaramente dominato
assert st.loc["caro_uguale", "status"] == AL.PARETO_CLEAR
assert st.loc["caro_uguale", "clearly_dominated_by"] == "caro_buono"
assert st.loc["medio_pari", "status"] == AL.PARETO_WITHIN_CI       # 0.395 vs 0.40 a costo maggiore
assert st.loc["caro_peggiore", "status"] == AL.PARETO_CLEAR
assert st.loc["caro_peggiore", "clearly_dominated_by"] == "economico"
st = AL.pareto_status(["a", "b"], [1, 2], [0.4, 0.3], [np.nan, np.nan]).set_index("paper_label")
assert st.loc["b", "status"] == AL.PARETO_CLEAR, "senza intervalli vale la stima puntuale"
print("OK: frontiera, dominati entro l'incertezza e chiaramente dominati")

# Estremi espliciti dell'intervallo (anche asimmetrico): hanno la precedenza su ci.
st = AL.pareto_status(["a", "b"], [1, 2], [0.40, 0.38], [0.0, 0.0],
                      low=[0.39, 0.30], high=[0.41, 0.395]).set_index("paper_label")
assert st.loc["b", "status"] == AL.PARETO_WITHIN_CI, "0.395 >= 0.39: gli intervalli si toccano"
st = AL.pareto_status(["a", "b"], [1, 2], [0.40, 0.38], [0.0, 0.0],
                      low=[0.39, 0.30], high=[0.41, 0.385]).set_index("paper_label")
assert st.loc["b", "status"] == AL.PARETO_CLEAR
assert abs(st.loc["b", "ci_low"] - 0.30) < 1e-12 and abs(st.loc["b", "ci_high"] - 0.385) < 1e-12
print("OK: estremi dell'intervallo passati esplicitamente")

# BUG CORRETTO l'11/11/2026 -- intervallo del PRR medio con modelli trattati come
# indipendenti. I modelli rispondono alle stesse domande: qui due "modelli" sono
# la stessa identica cella, quindi la media dei due PRR ha la stessa incertezza
# di uno solo. Il bootstrap congiunto deve dare lo stesso intervallo con uno o
# con due modelli; combinare gli errori come indipendenti lo restringerebbe di
# un fattore radice di 2.
import pandas as pd
rng = np.random.default_rng(0)
n = 400
q = (rng.random(n) < 0.5).astype(float)
buono = -q + rng.normal(0, 0.8, n)          # informativo
casuale = rng.normal(0, 1, n)               # non informativo
tutto_nan = np.full(n, np.nan)              # metodo assente: va ignorato
uno = pd.DataFrame({"model": "m1", "dataset": "d", "instance_index": np.arange(n), "quality": q,
                    "buono": buono, "casuale": casuale, "assente": tutto_nan})
due = pd.concat([uno, uno.assign(model="m2")], ignore_index=True)
r1 = AL.joint_bootstrap_mean_prr(uno, n_resamples=300, seed=1).set_index("method")
r2 = AL.joint_bootstrap_mean_prr(due, n_resamples=300, seed=1).set_index("method")
atteso = AL.prr_normalized(buono, q)
assert abs(r1.loc["buono", "value"] - atteso) < 1e-12 and abs(r2.loc["buono", "value"] - atteso) < 1e-12
w1 = r1.loc["buono", "ci_high"] - r1.loc["buono", "ci_low"]
w2 = r2.loc["buono", "ci_high"] - r2.loc["buono", "ci_low"]
assert abs(w1 - w2) < 1e-9, ("due modelli identici non devono restringere l'intervallo", w1, w2)
ci_cella = AL.bootstrap_prr_ci(buono, q, n_resamples=300, seed=1)
assert abs(w1 - (ci_cella[1] - ci_cella[0])) < 0.03, "con una sola cella coincide con l'intervallo della cella"
assert r1.loc["buono", "ci_low"] < atteso < r1.loc["buono", "ci_high"]
assert r1.loc["casuale", "ci_low"] < 0 < r1.loc["casuale", "ci_high"], "metodo casuale: intervallo attorno a zero"
assert np.isnan(r1.loc["assente", "value"]) and r1.loc["assente", "n_cells"] == 0
# domande non comuni a tutti i modelli: si usano solo quelle comuni
parziale = pd.concat([uno, uno.assign(model="m2").iloc[: n // 2]], ignore_index=True)
r3 = AL.joint_bootstrap_mean_prr(parziale, n_resamples=50, seed=1).set_index("method")
assert abs(r3.loc["buono", "value"] - AL.prr_normalized(buono[: n // 2], q[: n // 2])) < 1e-12
assert AL.joint_bootstrap_mean_prr(uno.drop(columns=["instance_index"])).empty
print("OK: bootstrap congiunto, modelli sulle stesse domande non restringono l'intervallo")
print("PARETO OK")
