"""Correzione del 25/10/2026 (BB P(True)):
1. per i modelli chat la domanda di verifica di BB P(True) e' costruita attorno
   al testo grezzo della domanda e poi formattata con il chat template, come fa
   lm-polygraph nella replica (instruct=True); per i prompt non formattati da
   noi resta il prompt della libreria;
2. P(True) white-box resta quello della libreria (PromptCalculator): la stessa
   correzione, provata il 27/10/2026, lo peggiorava;
3. la replica usa PTrueEmpiricalChunked (stesso nome nei risultati);
4. recompute_ptrue sostituisce solo la colonna del metodo ricalcolato e lascia
   intatto tutto il resto."""
import os, sys, tempfile, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import main as M
import dataset_prep as DP
import paper_replica as PR
import recompute_ptrue as RP


class StubTok:
    bos_token = None

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return "<user>" + messages[0]["content"] + "</user><model>"


tok = StubTok()
chat = DP.format_chat_prompt(tok, "What is 2+2?")
p = M.ptrue_prompt(chat, "4", tok)
assert p.startswith("<user>Question:\n\nWhat is 2+2?\n\nProposed Answer: 4"), p
assert p.endswith("The proposed answer is: </user><model>"), p
assert p.count("<user>") == 1, "il template va applicato una volta sola, attorno a tutta la domanda"
grezzo = M.ptrue_prompt("Q: raw prompt", "4", tok)
assert grezzo == ("Question:\n\nQ: raw prompt\n\nProposed Answer: 4\n\nIs the proposed answer:"
                  "\n\tTrue or\n\tFalse?\nThe proposed answer is: "), grezzo
print("OK 1: BB P(True) con la domanda di verifica nel chat template per i modelli chat, prompt della libreria altrimenti")

names = [c.name for c in M.default_stat_calculators("hfcache")]
assert "PromptCalculator" in names and "ChatPromptCalculator" not in names, names
assert list(RP.METHODS) == ["bb"], "P(True) white-box non va ricalcolato (vedi recompute_ptrue)"
print("OK 2: P(True) white-box resta quello della libreria")

est = PR.estimators_from_spec([{"name": "PTrueEmpirical", "cfg": {}}, {"name": "MaximumSequenceProbability"}])
assert isinstance(est[0], M.PTrueEmpiricalChunked) and str(est[0]) == "PTrueEmpirical"
assert type(est[1]).__name__ == "MaximumSequenceProbability"
print("OK 3: la replica usa BB P(True) a gruppi, con lo stesso nome nei risultati")

assert RP.model_of_label("LFM2-1.2B 4-bit nf4") == ("LFM2-1.2B", True)
assert RP.model_of_label("LFM2-1.2B bf16") == ("LFM2-1.2B", False)
assert RP.model_of_label("Gemma3-4B-it") == ("Gemma3-4B-it", M.uses_quantization("Gemma3-4B-it"))

# sostituzione della colonna: simula main() senza modello, con celle gia' ricalcolate
for method, column, other in (("bb", "PTrueEmpirical", "PTrue"),):
    with tempfile.TemporaryDirectory() as d:
        per = pd.DataFrame({"model": ["A"] * 3 + ["B"] * 2, "dataset": "D", "instance_index": [0, 1, 2, 0, 1],
                            "quality": [1, 0, 1, 0, 1], "greedy_text": list("abcde"),
                            column: [0.0] * 5, other: [9.0] * 5,
                            "MaximumSequenceProbability": [0.1, 0.2, 0.3, 0.4, 0.5]})
        per.to_csv(os.path.join(d, "per_instance_scores.csv"), index=False)
        cells = os.path.join(d, f"{method}_ptrue")
        os.makedirs(cells)
        pd.DataFrame({"model": "A", "dataset": "D", "instance_index": [0, 1, 2], column: [0.1, 0.5, 0.9]}) \
            .to_csv(os.path.join(cells, "main__A__D.csv"), index=False)
        pd.DataFrame({"model": "B", "dataset": "D", "instance_index": [0, 1], column: [0.3, 0.7]}) \
            .to_csv(os.path.join(cells, "main__B__D.csv"), index=False)
        sys.argv = ["recompute_ptrue.py", d, "--method", method, "--sections", "main"]
        RP.main()
        out = pd.read_csv(os.path.join(d, "per_instance_scores.csv"))
        assert list(out.columns) == list(per.columns)
        assert np.allclose(out[column], [0.1, 0.5, 0.9, 0.3, 0.7]), out[column].tolist()
        assert np.allclose(out[other], 9.0), "l'altro metodo P(True) non va toccato"
        assert np.allclose(out["MaximumSequenceProbability"], per["MaximumSequenceProbability"])
        assert out["greedy_text"].tolist() == per["greedy_text"].tolist()
        assert os.path.exists(os.path.join(d, f"per_instance_scores.csv.prima_{method}_ptrue"))
print("OK 4: recompute_ptrue sostituisce solo la colonna del metodo scelto, salva l'originale, riprende le celle gia' fatte")
print("P(TRUE) OK")
