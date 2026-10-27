"""Ricalcola SOLO un metodo P(True) sui file per domanda gia' salvati, con la
domanda di verifica nel formato chat del modello:
    --method bb   BB P(True), colonna PTrueEmpirical (vedi main.ptrue_prompt)
    --method wb   P(True),    colonna PTrue          (vedi ptrue_chat.py)

Perche' esiste: fino al 25/10/2026 (BB P(True)) e al 27/10/2026 (P(True)) i due
metodi ponevano la loro domanda di verifica fuori dal chat template. BB P(True)
dava quasi lo stesso punteggio a tutte le risposte, P(True) PRR deboli o
negativi. Entrambi usano solo il testo della domanda e la risposta greedy (gia'
salvata in greedy_text): BB P(True) genera 10 campioni di un token, P(True) fa
un solo forward. Si possono ricalcolare senza rifare le generazioni e senza
toccare gli altri metodi, in poche ore invece che in giorni.

Per ogni sezione (pipeline principale, griglia clinica, confronto
quantizzazione), modello e dataset: ricostruisce le domande con gli stessi
loader e lo stesso seed della run, rigenera i prompt con il chat template
(format_chat_prompt), calcola il metodo e sostituisce la colonna. Ogni cella
viene salvata appena finita in <results_dir>/<bb|wb>_ptrue/, cosi' un job
interrotto riparte dalle celle mancanti. Il file per domanda originale viene
copiato una volta in <file>.prima_<bb|wb>_ptrue.

Dopo, per riallineare statistiche, confronti e figure:
    python3.11 recompute_stats.py <results_dir>
    python3.11 paired_comparisons.py <results_dir>
    python3.11 paired_comparisons.py <results_dir> --per_instance_file results_severity_grid_per_instance.csv
    python3.11 make_figures.py <results_dir>

Uso (nel container, con GPU):
    python3.11 recompute_ptrue.py /workspace/results --method wb
    python3.11 recompute_ptrue.py /workspace/results --method bb --sections main --models Gemma3-4B-it
"""
import argparse
import os
import shutil
import sys

import numpy as np
import pandas as pd
import torch

import main as M
from dataset_prep import DATASETS, SEVERITY_DATASETS, format_chat_prompt

METHODS = {"bb": "PTrueEmpirical", "wb": "PTrue"}
SECTIONS = {
    "main": ("per_instance_scores.csv", DATASETS),
    "severity": ("results_severity_grid_per_instance.csv", SEVERITY_DATASETS),
    "quant": ("results_quant_comparison_per_instance.csv", DATASETS),
}


def model_of_label(label):
    """Nome del modello e quantizzazione da usare per un'etichetta dei risultati.
    Nel confronto quantizzazione l'etichetta porta la variante nel nome."""
    for suffix, quant in ((" 4-bit nf4", True), (" bf16", False)):
        if label.endswith(suffix):
            return label[:-len(suffix)], quant
    return label, M.uses_quantization(label)


def prompts_for(model_name, tokenizer, contents):
    """Come main.run_model_on_dataset: chat template per i modelli che lo usano."""
    if model_name in M.CHAT_TEMPLATE_MODELS:
        return [format_chat_prompt(tokenizer, c) for c in contents]
    return [M.format_prompt(c) for c in contents]


def bb_ptrue_scores(model, prompts, guesses, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    est = M.PTrueEmpiricalChunked()
    out = []
    for p, g in zip(prompts, guesses):
        out.extend(est({"input_texts": [p], "greedy_texts": [g], "model": model}))
    return np.asarray(out, float)


def wb_ptrue_scores(model, prompts, guesses, seed=None):
    """Una domanda alla volta, come nella pipeline (batch di generazione 1):
    stesso calcolatore e stesso stimatore usati da UEManager."""
    from ptrue_chat import ChatPromptCalculator
    calc, est = ChatPromptCalculator(), M.PTrue()
    out = []
    for p, g in zip(prompts, guesses):
        stats = calc({"input_texts": [p], "greedy_texts": [g]}, [p], model)
        out.extend(est(stats))
    return np.asarray(out, float)


SCORERS = {"bb": bb_ptrue_scores, "wb": wb_ptrue_scores}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results_dir")
    ap.add_argument("--method", choices=list(METHODS), required=True)
    ap.add_argument("--sections", nargs="+", default=list(SECTIONS), choices=list(SECTIONS))
    ap.add_argument("--models", nargs="+", default=None)
    ap.add_argument("--cache_dir", default=os.environ.get("HF_HOME", "/llms"))
    ap.add_argument("--datasets_cache_dir", default="/workspace/hf_datasets_cache")
    args = ap.parse_args()

    column, scorer = METHODS[args.method], SCORERS[args.method]
    M.set_anchor_precision("bf16")
    hf_token = os.environ.get("HF_TOKEN")
    out_dir = os.path.join(args.results_dir, f"{args.method}_ptrue")
    os.makedirs(out_dir, exist_ok=True)

    for section in args.sections:
        per_file, registry = SECTIONS[section]
        path = os.path.join(args.results_dir, per_file)
        if not os.path.exists(path):
            print(f"{per_file} assente, salto la sezione {section}.")
            continue
        per = pd.read_csv(path)
        if column not in per.columns:
            print(f"{per_file}: nessuna colonna {column}, salto.")
            continue
        for label in sorted(per["model"].unique()):
            model_name, quant = model_of_label(label)
            if args.models and model_name not in args.models and label not in args.models:
                continue
            todo = [ds for ds in sorted(per[per["model"] == label]["dataset"].unique())
                    if not os.path.exists(os.path.join(out_dir, f"{section}__{M._safe_name(label)}__{ds}.csv"))]
            if not todo:
                print(f"{section}/{label}: tutte le celle gia' ricalcolate.")
                continue
            model_id = M.MODELS[model_name]
            model = M.load_whitebox_model(model_id, args.cache_dir, hf_token=hf_token, use_quantization=quant,
                                          attn_implementation=M.attn_implementation_for(
                                              model_name, model_id, args.cache_dir, hf_token))
            for ds in todo:
                cfg = registry[ds]
                examples = cfg["loader"](cfg["n_test"], M.SEED, cache_dir=args.datasets_cache_dir)
                cell = per[(per["model"] == label) & (per["dataset"] == ds)]
                idx = cell["instance_index"].astype(int).to_numpy()
                prompts = prompts_for(model_name, model.tokenizer, [examples[i]["content"] for i in idx])
                guesses = cell["greedy_text"].fillna("").astype(str).tolist()
                scores = scorer(model, prompts, guesses, M.SEED)
                res = pd.DataFrame({"model": label, "dataset": ds, "instance_index": idx, column: scores})
                res.to_csv(os.path.join(out_dir, f"{section}__{M._safe_name(label)}__{ds}.csv"), index=False)
                print(f"{section}/{label}/{ds}: {len(res)} domande, "
                      f"{len(np.unique(scores))} valori distinti di {column}.")
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Sostituzione nel file per domanda, solo per le celle ricalcolate.
        parts = [pd.read_csv(os.path.join(out_dir, f)) for f in sorted(os.listdir(out_dir))
                 if f.startswith(section + "__")]
        if not parts:
            continue
        new = pd.concat(parts, ignore_index=True)
        backup = path + f".prima_{args.method}_ptrue"
        if not os.path.exists(backup):
            shutil.copy2(path, backup)
        key = ["model", "dataset", "instance_index"]
        aggiornato = per.set_index(key)
        nuovi = new.set_index(key)[column]
        nuovi = nuovi[nuovi.index.isin(aggiornato.index)]
        aggiornato.loc[nuovi.index, column] = nuovi
        aggiornato.reset_index()[per.columns].to_csv(path, index=False)
        print(f"{per_file}: colonna {column} sostituita per {len(new)} domande (originale in {backup}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
