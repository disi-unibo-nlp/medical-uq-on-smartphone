# MedGemma 2 e Gemma 4 (10/12/2026) richiedono transformers >= 5.5 e quindi
# l'immagine mental-chatbot-image-tf5; i modelli della tesi restano su
# transformers 4.57.3. Verifica che la scelta dei modelli segua la versione
# installata e che i nuovi modelli siano registrati come la coppia
# MedGemma/Gemma 3 (chat template, bf16, parametri per le figure).
import warnings; warnings.filterwarnings("ignore")
import main as M
import make_figures as F

nuovi = {"MedGemma2-E4B-it", "Gemma4-E4B-it"}
assert nuovi <= set(M.MODELS) and nuovi == M.TF5_MODELS
assert nuovi <= M.CHAT_TEMPLATE_MODELS
assert nuovi <= M.NO_QUANT_MODELS and not (nuovi & M.CANNOT_QUANTIZE_MODELS)
assert all(m in M.MODEL_PARAMS_B and m in F.MODEL_PARAMS_B for m in nuovi)
M.set_anchor_precision("4bit")
assert nuovi <= M.NO_QUANT_MODELS, "i nuovi modelli devono restare in bf16 anche dopo l'aggiornamento della lista"

tutti = list(M.MODELS)
ok, saltati = M.models_for_installed_transformers(tutti, "4.57.3")
assert set(saltati) == nuovi and set(ok) == set(tutti) - nuovi
ok, saltati = M.models_for_installed_transformers(tutti, "5.16.1")
assert set(ok) == nuovi and set(saltati) == set(tutti) - nuovi
# Modelli fuori da entrambe le liste (i modelli finti dei test) girano con
# qualunque versione: test_orchestration sostituisce MODELS con tinyA/tinyB.
for v in ("4.57.3", "5.16.1"):
    assert M.models_for_installed_transformers(["tinyA", "tinyB"], v) == (["tinyA", "tinyB"], [])
assert M.THESIS_MODELS | M.TF5_MODELS == set(M.MODELS), "ogni modello reale deve stare in una delle due liste"
# MedGemma 2 si scarica fuori da /llms (cartella condivisa non scrivibile).
assert M.model_cache_dir(M.MODELS["MedGemma2-E4B-it"], "/llms") == "/workspace/hf_models_cache"
assert M.model_cache_dir(M.MODELS["Gemma4-E4B-it"], "/llms") == "/llms"
# I modelli senza cache separata si caricano per id, senza scaricare nulla qui.
assert M.resolve_model_source("tiny", "hfcache") == "tiny"
print("TF5 MODELS OK: modelli scelti secondo la versione di transformers")
