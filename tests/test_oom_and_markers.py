"""Correzioni del 13/10/2026:
1. il marcatore di fine turno (<end_of_turn> per Gemma 3) viene tolto dai testi
   generati prima che li usino NLI, cross-encoder, P(True) e metriche;
2. un out of memory durante la generazione dei K campioni, nel campionatore in
   batch e in BB P(True), non fa piu' saltare la domanda: i campioni vengono
   generati in gruppi piu' piccoli e il risultato ha la stessa struttura."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, torch
import main as M
from batched_sampling import BatchedSamplingCalculator

model = M.load_whitebox_model("tiny", "hfcache", use_quantization=False, attn_implementation="sdpa")
tok = model.tokenizer
eos = tok.eos_token_id

# --- 1a. end_marker_strings: EOS del tokenizer + token di fine della generation_config
EXTRA = 120
orig_eos = model.model.generation_config.eos_token_id
model.model.generation_config.eos_token_id = [eos, EXTRA]
markers = M.end_marker_strings(model)
extra_text = tok.decode([EXTRA])
assert extra_text in markers, (markers, extra_text)
assert all(m.strip() for m in markers), "marcatori vuoti o di soli spazi non vanno tolti"
assert M.end_marker_strings(None) == [] and M.end_marker_strings(object()) == []
print("OK marcatori di fine:", markers)

# --- 1b. strip_end_markers su liste (greedy_texts) e liste di liste (sample_texts)
g = ["Paris<end_of_turn>", "Yes\n", None]
s = [["Paris<end_of_turn>", "Paris\n"], ["Rome"]]
mk = ["<end_of_turn>"]
assert M.strip_end_markers(g, mk) == ["Paris", "Yes\n", None]
assert M.strip_end_markers(s, mk) == [["Paris", "Paris\n"], ["Rome"]]
assert M.strip_end_markers(M.strip_end_markers(s, mk), mk) == [["Paris", "Paris\n"], ["Rome"]], "non idempotente"
assert M.strip_end_markers(g, []) is g, "senza marcatori i testi non vanno toccati"
print("OK pulizia dei testi (greedy e campioni), idempotente")

# --- 1c. il manager pulisce i testi subito dopo ogni calcolatore
mgr = M.TimedUEManager.__new__(M.TimedUEManager)
mgr._stat_timing, mgr._end_markers = {}, mk
orig_calc = M.UEManager.calculate
M.UEManager.calculate = lambda self, b, c, t: {**b, "greedy_texts": ["Paris<end_of_turn>"],
                                               "sample_texts": [["a<end_of_turn>", "b"]]}
try:
    out = mgr.calculate({}, [object()], ["q"])
finally:
    M.UEManager.calculate = orig_calc
assert out["greedy_texts"] == ["Paris"] and out["sample_texts"] == [["a", "b"]], out
print("OK TimedUEManager toglie il marcatore dopo il calcolatore che produce i testi")
model.model.generation_config.eos_token_id = orig_eos

# --- 2a. campionatore in batch: out of memory se si chiedono piu' di 4 sequenze
texts = ["Domanda: quale opzione?\nA) uno\nB) due\nRisposta:", "Problema: 3 + 4\nSoluzione:"]
real_generate = model.model.generate
richieste = []
def generate_limitata(*args, **kwargs):
    n = kwargs.get("num_return_sequences", 1)
    richieste.append(n)
    if n > 4:
        raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 800.00 MiB")
    return real_generate(*args, **kwargs)
model.model.generate = generate_limitata
try:
    torch.manual_seed(0)
    r = BatchedSamplingCalculator(10)({}, texts, model, max_new_tokens=15)
finally:
    model.model.generate = real_generate
assert richieste[0] == 10 and richieste[1] == 5 and set(richieste[2:]) <= {2}, richieste
for k in ("sample_log_likelihoods", "sample_log_probs", "sample_tokens", "sample_texts"):
    assert len(r[k]) == 2 and all(len(x) == 10 for x in r[k]), (k, [len(x) for x in r[k]])
# le log-probabilita' registrate restano quelle del modello sul token scelto
for i, text in enumerate(texts):
    enc = tok(text, return_tensors="pt")
    for toks, ll in zip(r["sample_tokens"][i], r["sample_log_likelihoods"][i]):
        ids = torch.cat([enc["input_ids"], torch.tensor([toks])], dim=1)
        with torch.no_grad():
            logits = model.model(input_ids=ids).logits[0].float().log_softmax(-1)
        L = enc["input_ids"].shape[1]
        assert np.allclose([float(logits[L - 1 + j, t]) for j, t in enumerate(toks)], ll, atol=1e-2)
print("OK campionatore: out of memory -> gruppi da", sorted(set(richieste[2:])),
      "| 10 campioni per domanda, ognuno assegnato alla domanda giusta")

# --- 2b. un errore che NON e' di memoria viene propagato, non mascherato
def generate_rotta(*args, **kwargs):
    raise ValueError("errore vero")
model.model.generate = generate_rotta
try:
    BatchedSamplingCalculator(10)({}, texts, model, max_new_tokens=15)
    raise AssertionError("un errore non di memoria e' stato nascosto")
except ValueError:
    pass
finally:
    model.model.generate = real_generate
print("OK campionatore: gli errori non di memoria si propagano")

# --- 3. BB P(True): stesso nome, stessa fase di costo, gruppi in caso di out of memory
class StubModel:
    def __init__(self, limite):
        self.limite, self.richieste = limite, []
    def generate_texts(self, input_texts, min_new_tokens, max_new_tokens, num_return_sequences, do_sample):
        self.richieste.append(num_return_sequences)
        if num_return_sequences > self.limite:
            raise torch.OutOfMemoryError("CUDA out of memory")
        n = num_return_sequences
        return ["True"] * (n // 2) + ["False"] * (n - n // 2)

est = M.PTrueEmpiricalChunked()
assert str(est) == "PTrueEmpirical", "il nome nei risultati deve restare quello della libreria"
assert M.ESTIMATOR_OWN_PHASE[type(est).__name__] == "generazione_interna_stimatore"
stub = StubModel(limite=3)
ue = est({"input_texts": ["q1", "q2"], "greedy_texts": ["a", "b"], "model": stub})
assert stub.richieste[:3] == [10, 5, 2] and len(ue) == 2 and np.allclose(ue, 0.5), (stub.richieste, ue)
stub = StubModel(limite=100)
ue = est({"input_texts": ["q"], "greedy_texts": ["a"], "model": stub})
assert stub.richieste == [10] and np.allclose(ue, 0.5), "senza out of memory: una sola chiamata da 10"
print("OK BB P(True): nome e fase invariati, out of memory -> gruppi da 5 e poi 2")
print("CORREZIONI 13/10 OK")
