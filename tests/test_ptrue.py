"""Correzioni del 25/10/2026 (BB P(True)) e del 27/10/2026 (P(True)):
1. per i modelli chat la domanda di verifica di BB P(True) e' costruita attorno
   al testo grezzo della domanda e poi formattata con il chat template, come fa
   lm-polygraph nella replica (instruct=True); per i prompt non formattati da
   noi resta il prompt della libreria;
2. lo stesso per P(True) white-box (ptrue_chat.ChatPromptCalculator), che
   sostituisce PromptCalculator fra i calcolatori della pipeline e, sugli input
   non formattati da noi, da' esattamente i valori della libreria;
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
import ptrue_chat as PC
from lm_polygraph.stat_calculators.prompt import PromptCalculator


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

lib_template = PromptCalculator().prompt
cp = PC._ChatPrompt(lib_template, tok)
wb = cp.format(q=chat, s="", a="4")
assert wb == "<user>" + lib_template.format(q="What is 2+2?", s="", a="4") + "</user><model>", wb
assert cp.format(q="Q: raw prompt", s="", a="4") == lib_template.format(q="Q: raw prompt", s="", a="4")
assert PC._ChatPrompt(lib_template, None).format(q=chat, s="", a="4") == lib_template.format(q=chat, s="", a="4")
calc = PC.ChatPromptCalculator()
assert calc.prompt == lib_template and calc.expected == "True" and calc.method == "p_true"
names = [c.name for c in M.default_stat_calculators("hfcache")]
assert "ChatPromptCalculator" in names and "PromptCalculator" not in names, names
assert M.classify_stat_calculator("ChatPromptCalculator") == "forward_ptrue"
print("OK 2a: P(True) nel chat template per i modelli chat; ChatPromptCalculator al posto di PromptCalculator")

# Sul modello minuscolo, con un input non formattato da noi, il calcolatore
# corretto deve dare gli stessi numeri della libreria (e rimettere a posto il
# proprio template dopo la chiamata).
model = M.load_whitebox_model("tiny", "hfcache", use_quantization=False, attn_implementation="sdpa")
deps = {"input_texts": ["Q: what is 2+2?\nA:"], "greedy_texts": [" 4"]}
# Il tokenizer del modello minuscolo spezza "True" in piu' token, e la libreria
# accetta solo un token atteso: per il confronto se ne usa uno che resta intero.
special = {model.tokenizer.bos_token_id, model.tokenizer.eos_token_id}
expected = next(s for s in (model.tokenizer.decode([i]) for i in range(100, 2000))
                if s.strip() and [t for t in model.tokenizer([s])["input_ids"][0] if t not in special].__len__() == 1)
lib_calc = PromptCalculator()
lib_calc.expected = calc.expected = expected
lib = lib_calc(deps, deps["input_texts"], model)["p_true"]
nuovo = calc(deps, deps["input_texts"], model)["p_true"]
calc.expected = "True"
assert np.allclose(lib, nuovo), (lib, nuovo)
assert calc.prompt == lib_template
print("OK 2b: sugli input non formattati da noi P(True) coincide con la libreria", lib, nuovo)

est = PR.estimators_from_spec([{"name": "PTrueEmpirical", "cfg": {}}, {"name": "MaximumSequenceProbability"}])
assert isinstance(est[0], M.PTrueEmpiricalChunked) and str(est[0]) == "PTrueEmpirical"
assert type(est[1]).__name__ == "MaximumSequenceProbability"
print("OK 3: la replica usa BB P(True) a gruppi, con lo stesso nome nei risultati")

assert RP.model_of_label("LFM2-1.2B 4-bit nf4") == ("LFM2-1.2B", True)
assert RP.model_of_label("LFM2-1.2B bf16") == ("LFM2-1.2B", False)
assert RP.model_of_label("Gemma3-4B-it") == ("Gemma3-4B-it", M.uses_quantization("Gemma3-4B-it"))

# sostituzione della colonna: simula main() senza modello, con celle gia' ricalcolate
for method, column, other in (("bb", "PTrueEmpirical", "PTrue"), ("wb", "PTrue", "PTrueEmpirical")):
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
