"""Qualita' con e senza richiesta di confidenza sulle stesse domande
(analysis_lib.matched_quality), bug corretto il 30/10/2026.
1. la pipeline principale ha 2000 domande, la sezione verbalized le prime 1000:
   la qualita' senza richiesta e' la media delle sole 1000 comuni, non delle 2000;
2. un modello o dataset presente in un solo file non compare."""
import numpy as np, pandas as pd
import analysis_lib as AL

n_base, n_verb = 2000, 1000
q_base = np.r_[np.ones(n_verb), np.zeros(n_base - n_verb)]   # le domande in piu' sono tutte sbagliate
base = pd.DataFrame({"model": "M", "dataset": "TriviaQA", "instance_index": np.arange(n_base), "quality": q_base})
base = pd.concat([base, pd.DataFrame({"model": "Solo", "dataset": "TriviaQA", "instance_index": [0], "quality": [1.0]})])
verb = pd.DataFrame({"model": "M", "dataset": "TriviaQA", "instance_index": np.arange(n_verb), "quality": 0.25})

res = AL.matched_quality(base, verb).set_index(["model", "dataset"])
r = res.loc[("M", "TriviaQA")]
assert r["n_common"] == n_verb, r
assert abs(r["quality_base"] - 1.0) < 1e-12, r      # con il bug sarebbe stata 0.5
assert abs(r["quality_verb"] - 0.25) < 1e-12, r
print("OK 1: qualita' senza richiesta calcolata solo sulle 1000 domande comuni (1.0, non 0.5)")

assert ("Solo", "TriviaQA") not in res.index
print("OK 2: una cella presente in un solo file non viene confrontata")
print("QUALITA' VERBALIZED APPAIATA OK")
