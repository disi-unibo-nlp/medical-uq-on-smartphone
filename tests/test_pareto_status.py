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
print("PARETO OK")
