"""Funzioni condivise fra il calcolo (main.py) e il disegno (make_figures.py).

Sta qui quello che serve a entrambi e che non deve esistere in due copie:
l'aggregazione fra dataset, che decide i valori delle Figure A e B, e la
lettura della mappa dei metodi del paper.

Dipende solo da numpy, pandas e la libreria standard: make_figures.py deve
poterlo importare senza tirarsi dietro torch e lm-polygraph, che senza driver
NVIDIA vanno in segmentation fault.
"""
import ast
import os

import numpy as np
import pandas as pd


def aggregate_across_datasets(raw_df):
    """Media del PRR di ogni metodo sui dataset, con l'intervallo di confidenza
    propagato da quelli dei singoli dataset.

    Le figure aggregate del paper mediano il PRR su tutti i task; l'intervallo
    su quella media non puo' essere preso da un singolo dataset. Qui si
    converte ogni intervallo bootstrap in un errore standard (semi-ampiezza /
    1.96), si combinano come errori indipendenti -- se(media) = sqrt(somma dei
    quadrati) / k -- e si torna a un intervallo al 95%.

    L'ipotesi di indipendenza tra dataset e' ragionevole (sono campioni
    disgiunti da fonti diverse) ma va dichiarata: se i dataset fossero
    correlati, l'intervallo risultante sarebbe leggermente ottimistico."""
    if "prr_ci_low" not in raw_df.columns:
        return raw_df.groupby(["model", "paper_label"], as_index=False)["value"].mean()

    tmp = raw_df.copy()
    se = (tmp["prr_ci_high"] - tmp["prr_ci_low"]) / (2 * 1.96)
    tmp["_se2"] = se ** 2

    agg = tmp.groupby(["model", "paper_label"], as_index=False).agg(
        value=("value", "mean"),
        n_datasets=("value", "size"),
        _se2_sum=("_se2", "sum"),
        _se_count=("_se2", "count"),
    )
    denom = agg["_se_count"].replace(0, np.nan)
    se_comb = np.sqrt(agg["_se2_sum"]) / denom
    agg["prr_ci_low"] = agg["value"] - 1.96 * se_comb
    agg["prr_ci_high"] = agg["value"] + 1.96 * se_comb
    return agg.drop(columns=["_se2_sum", "_se_count"])


# Metodi che nel nostro benchmark girano con un prompt e un max_new_tokens
# diversi dagli altri (sezione --run_verbalized), e i cui valori quindi NON
# sono confrontabili barra a barra con il resto: nelle figure vanno separati.
VERBALIZED_LABELS = {
    "Verbalized 1S top-k", "Verbalized 1S top-1", "Verbalized 2S top-k",
    "Verbalized 2S CoT", "Verbalized 2S top-1", "Linguistic 1S",
}


# Famiglie di metodi UQ.
#
# ATTENZIONE, DA VERIFICARE: questa e' la ripartizione standard della
# letteratura (information-based / sample-diversity / riflessivi /
# density-based), non trascritta dal paper -- la pagina arXiv espone solo
# l'abstract. Prima di citarla in tesi va confrontata con la Sezione 3 di
# Vashurin et al., in particolare per le entropie Monte Carlo, che a seconda
# della presentazione stanno fra le information-based (sono entropie di
# sequenza) o fra quelle a diversita' campionaria (richiedono i K campioni).
METHOD_FAMILIES = {
    "Maximum Sequence Probability": "information-based",
    "Perplexity": "information-based",
    "Mean Token Entropy": "information-based",
    "Pointwise Mutual Information": "information-based",
    "Conditional Pointwise Mutual Information": "information-based",
    "Renyi Divergence": "information-based",
    "Fisher-Rao": "information-based",
    "CCP": "information-based",
    "TokenSAR": "information-based",
    "Monte Carlo Sequence Entropy": "information-based",
    "Monte Carlo Normalized Sequence Entropy": "information-based",
    "Semantic Entropy": "diversita' campionaria",
    "BB Semantic Entropy": "diversita' campionaria",
    "SAR": "diversita' campionaria",
    "SentenceSAR": "diversita' campionaria",
    "DegMat NLI Score Entail.": "diversita' campionaria",
    "DegMat Jaccard Score": "diversita' campionaria",
    "EigValLaplacian NLI Score Entail.": "diversita' campionaria",
    "EigValLaplacian Jaccard Score": "diversita' campionaria",
    "Eccentricity NLI Score Entail.": "diversita' campionaria",
    "Eccentricity Jaccard Score": "diversita' campionaria",
    "Lexical Similarity Rouge-L": "diversita' campionaria",
    "Lexical Similarity BLEU": "diversita' campionaria",
    "NumSet": "diversita' campionaria",
    "P(True)": "riflessivi",
    "BB P(True)": "riflessivi",
    "Label Prob.": "riflessivi",
    "Verbalized 1S top-k": "riflessivi",
    "Verbalized 1S top-1": "riflessivi",
    "Verbalized 2S top-k": "riflessivi",
    "Verbalized 2S CoT": "riflessivi",
    "Verbalized 2S top-1": "riflessivi",
    "Linguistic 1S": "riflessivi",
    "Mahalanobis Distance - Decoder": "density-based",
    "RDE - Decoder": "density-based",
    "Relative Mahalanobis Distance - Decoder": "density-based",
    "HUQ-MD - Decoder": "density-based",
}

FAMILY_ORDER = ["information-based", "diversita' campionaria", "riflessivi", "density-based"]


def family_of(paper_label):
    return METHOD_FAMILIES.get(paper_label, "non classificato")


def load_paper_methods(source_path):
    """Legge la mappa dei metodi del paper dal SORGENTE di main.py, senza
    importarlo.

    Perche' cosi': `PAPER_METHODS` e' la fonte unica di verita' su quali metodi
    vanno in Figura A, quali in Figura B e quali sono esclusi con che
    motivazione. Le figure hanno bisogno di quella mappa, ma importare main.py
    significa caricare torch e lm-polygraph, che senza GPU crashano. Copiare la
    lista qui creerebbe una seconda verita' destinata a divergere alla prima
    modifica. Leggerla dall'AST del sorgente la tiene sincronizzata per
    costruzione.

    Ritorna un DataFrame con: paper_label, figure, status
    ("incluso" | "alias" | "escluso"), alias_of, reason.
    """
    with open(source_path, encoding="utf-8") as f:
        tree = ast.parse(f.read())

    node = None
    for stmt in tree.body:
        if (isinstance(stmt, ast.Assign) and stmt.targets
                and isinstance(stmt.targets[0], ast.Name)
                and stmt.targets[0].id == "PAPER_METHODS"):
            node = stmt.value
            break
    if node is None or not isinstance(node, ast.List):
        raise ValueError(f"PAPER_METHODS non trovata in {source_path}")

    righe = []
    for elem in node.elts:
        voce = {}
        for chiave, valore in zip(elem.keys, elem.values):
            nome = chiave.value
            if isinstance(valore, ast.Constant):
                voce[nome] = valore.value
            elif isinstance(valore, ast.Lambda):
                voce[nome] = "__lambda__"
            else:
                voce[nome] = None

        factory = voce.get("factory")
        if factory == "__lambda__":
            status, alias_of = "incluso", None
        elif isinstance(factory, str) and factory.startswith("alias:"):
            status, alias_of = "alias", factory.split("alias:", 1)[1]
        else:
            status, alias_of = "escluso", None

        righe.append({
            "paper_label": voce.get("paper_label"),
            "figure": voce.get("figure"),
            "status": status,
            "alias_of": alias_of,
            "reason": voce.get("reason", ""),
        })
    return pd.DataFrame(righe)


def labels_for_figure(paper_methods, figure_letter):
    """Etichette che il paper mostra in una certa figura, nell'ordine in cui
    compaiono in PAPER_METHODS. Include anche gli esclusi: una figura che
    replica quella del paper deve avere le stesse righe, altrimenti non e'
    confrontabile riga per riga con l'originale."""
    mask = paper_methods["figure"].isin([figure_letter, "AB"])
    return paper_methods[mask].copy()


def find_main_py(results_dir):
    """main.py sta accanto a questo modulo; il fallback copre il caso in cui i
    risultati siano stati copiati altrove senza il codice."""
    accanto = os.path.join(os.path.dirname(os.path.abspath(__file__)), "main.py")
    if os.path.exists(accanto):
        return accanto
    vicino = os.path.join(os.path.dirname(os.path.abspath(results_dir)), "main.py")
    return vicino if os.path.exists(vicino) else None


# ---------------------------------------------------------------------------
# PRR: definizione del paper, con pareggi risolti in valore atteso.
#
# Vashurin et al. definiscono PRR = (AUC_unc - AUC_rnd) / (AUC_oracle - AUC_rnd):
# 0 per un punteggio casuale, 1 per l'oracolo. Fino al 29/09 il benchmark
# riportava invece il solo AUC_unc (la colonna "prr_0.5" di lm-polygraph), che
# parte dal livello dell'accuracy del modello e ci aggiunge poco: la mediana
# valeva quasi esattamente accuracy + 0.045 in tutte le celle, quindi le figure
# misuravano l'accuracy e non i metodi UQ. lm-polygraph calcola la versione del
# paper con il nome "prr_0.5_normalized"; qui la si ricalcola dagli array
# per-istanza con due differenze documentate:
#
# 1. Pareggi. lm-polygraph ordina le istanze con np.argsort(ue), che a parita'
#    di punteggio usa l'ordine del file: per i metodi a valori discreti
#    (NumSet, o qualunque metodo quando i K campioni coincidono) il PRR
#    dipendeva quindi da come erano disposte le righe. Qui il PRR e' il suo
#    valore atteso su tutti gli ordinamenti possibili dei pareggi. Siccome il
#    PRR e' lineare nel vettore delle qualita' ordinate, quel valore atteso si
#    ottiene esattamente sostituendo ogni gruppo di pareggi con la sua qualita'
#    media: nessuna permutazione casuale, nessun seed.
# 2. AUC casuale. lm-polygraph la stima mediando 1000 permutazioni casuali. Il
#    suo valore atteso e' esattamente la qualita' media (ogni sottoinsieme
#    trattenuto a caso ha in media la qualita' media), e qui si usa quello:
#    stesso numero senza rumore di Monte Carlo, e abbastanza veloce da stare
#    dentro un bootstrap.
#
# Senza pareggi e con molte istanze i due calcoli coincidono con quelli della
# libreria (verificato da check_prr_implementation).
# ---------------------------------------------------------------------------

UE_NAN_FILL = -1e7  # convenzione di lm-polygraph (_delete_nans): NaN = massima confidenza


def _prepare(ue, quality):
    """Stesso preprocessing di lm-polygraph: si scartano le istanze con qualita'
    NaN; i NaN del punteggio diventano -1e7 (massima confidenza, vedi la nota
    sui metodi verbalized in main._prr_from_arrays); qualita' riscalata min-max."""
    ue = np.nan_to_num(np.asarray(ue, dtype=float), nan=UE_NAN_FILL,
                       neginf=UE_NAN_FILL, posinf=-UE_NAN_FILL)
    q = np.asarray(quality, dtype=float)
    keep = ~np.isnan(q)
    ue, q = ue[keep], q[keep]
    if len(q) == 0:
        return None, None
    qmin, qmax = q.min(), q.max()
    if qmax == qmin:
        return None, None
    return ue, (q - qmin) / (qmax - qmin)


def _auc_from_sorted(q_sorted, max_rejection):
    """Area della curva prediction-rejection, dato il vettore delle qualita'
    gia' ordinato per incertezza crescente. Stesso calcolo di
    PredictionRejectionArea: media delle qualita' trattenute rifiutando
    0, 1, ..., int(n * max_rejection) istanze."""
    n = len(q_sorted)
    n_rej = int(max_rejection * n)
    if n_rej == 0:
        return float(np.mean(q_sorted))
    csum = np.cumsum(q_sorted)
    # lm-polygraph somma i punteggi da n - n_rej + 1 a n istanze trattenute
    # (non include il caso "n - n_rej"): replicato identico.
    kept = np.arange(n - n_rej + 1, n + 1)
    return float(np.mean(csum[kept - 1] / kept))


def _tie_averaged(ue, q):
    """Qualita' ordinate per incertezza crescente, con ogni gruppo di punteggi
    uguali sostituito dalla sua media (valore atteso sugli spareggi)."""
    order = np.argsort(ue, kind="stable")
    u_s, q_s = ue[order], q[order]
    new_group = np.empty(len(u_s), dtype=bool)
    new_group[0] = True
    new_group[1:] = u_s[1:] != u_s[:-1]
    gid = np.cumsum(new_group) - 1
    sums = np.bincount(gid, weights=q_s)
    counts = np.bincount(gid)
    return (sums / counts)[gid]


def prr_components(ue, quality, max_rejection=0.5):
    """(AUC del metodo, AUC casuale, AUC dell'oracolo) su una cella, oppure
    tre NaN se la qualita' e' costante (non c'e' nulla da ordinare)."""
    ue, q = _prepare(ue, quality)
    if q is None:
        return np.nan, np.nan, np.nan
    auc = _auc_from_sorted(_tie_averaged(ue, q), max_rejection)
    oracle = _auc_from_sorted(_tie_averaged(-q, q), max_rejection)
    random = float(np.mean(q))
    return auc, random, oracle


def prr_normalized(ue, quality, max_rejection=0.5):
    """PRR come definito nel paper: 0 = casuale, 1 = oracolo, negativo =
    peggio del caso."""
    auc, random, oracle = prr_components(ue, quality, max_rejection)
    if not np.isfinite(auc) or oracle == random:
        return np.nan
    return (auc - random) / (oracle - random)


def prr_raw(ue, quality, max_rejection=0.5):
    """Solo l'area (la vecchia colonna 'prr_0.5'), con pareggi in valore
    atteso. Conservata per confronto con le run precedenti."""
    return prr_components(ue, quality, max_rejection)[0]


def distinct_fraction(ue):
    """Frazione di punteggi distinti sulle istanze. Vicina a 0 = il metodo da'
    quasi sempre lo stesso voto e quindi non ordina nulla: il suo PRR va letto
    con cautela anche se il numero sembra buono."""
    u = np.asarray(ue, dtype=float)
    u = u[np.isfinite(u)]
    if len(u) == 0:
        return np.nan
    return len(np.unique(u)) / len(u)


def bootstrap_prr_ci(ue, quality, max_rejection=0.5, n_resamples=1000, seed=3407,
                     alpha=0.05, min_valid_fraction=0.5):
    """Intervallo bootstrap percentile sul PRR normalizzato.

    Si ricampionano gli indici delle domande e si ricalcolano AUC, oracolo e
    caso su ogni ricampionamento: normalizzare con i valori della cella intera
    sottostimerebbe l'incertezza. Se meno di meta' dei ricampionamenti e'
    calcolabile (qualita' costante) l'intervallo e' NaN."""
    ue = np.asarray(ue, dtype=float)
    quality = np.asarray(quality, dtype=float)
    n = len(quality)
    if n == 0:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        v = prr_normalized(ue[idx], quality[idx], max_rejection)
        if np.isfinite(v):
            values.append(v)
    if len(values) < n_resamples * min_valid_fraction:
        return np.nan, np.nan
    return (float(np.percentile(values, 100 * alpha / 2)),
            float(np.percentile(values, 100 * (1 - alpha / 2))))


def check_prr_implementation(n_checks=200, seed=3407):
    """Controlli di sanita' sul PRR, da eseguire prima di fidarsi dei numeri.

    1. Punteggio casuale -> PRR vicino a 0; oracolo (ue = -qualita') -> 1;
       punteggio invertito (ue = qualita') -> negativo.
    2. Senza pareggi l'area coincide con la formula di lm-polygraph riscritta
       riga per riga (reference_auc).
    3. Il valore con i pareggi e' la media delle permutazioni degli spareggi.
    Solleva AssertionError se qualcosa non torna."""
    rng = np.random.default_rng(seed)

    # 1. casuale / oracolo / invertito
    q = (rng.random(4000) < 0.4).astype(float)
    randoms = [prr_normalized(rng.random(4000), q) for _ in range(20)]
    assert abs(np.mean(randoms)) < 0.02, f"PRR di un punteggio casuale = {np.mean(randoms):.3f}, atteso ~0"
    assert np.isclose(prr_normalized(-q, q), 1.0), "PRR dell'oracolo diverso da 1"
    assert prr_normalized(q, q) < 0, "PRR di un punteggio invertito non negativo"
    qc = rng.random(500)
    assert np.isclose(prr_normalized(-qc, qc), 1.0), "PRR dell'oracolo (qualita' continua) diverso da 1"

    # 2. equivalenza con la formula della libreria, senza pareggi
    def reference_auc(ue, quality, max_rejection=0.5):
        ue = np.nan_to_num(np.asarray(ue, float), nan=UE_NAN_FILL)
        quality = np.asarray(quality, float)
        keep = ~np.isnan(quality)
        ue, t = ue[keep], quality[keep]
        t = (t - t.min()) / (t.max() - t.min())
        num_obs = len(ue)
        num_rej = int(max_rejection * num_obs)
        sorted_metrics = t[np.argsort(ue)]
        cumsum = np.cumsum(sorted_metrics)[-num_rej:]
        scores = (cumsum / np.arange((num_obs - num_rej) + 1, num_obs + 1))[::-1]
        return np.sum(scores) / num_rej

    worst = 0.0
    for t in range(n_checks):
        n = int(rng.integers(20, 300))
        qual = (rng.random(n) < rng.uniform(0.1, 0.9)).astype(float)
        if qual.min() == qual.max():
            continue
        ue = rng.normal(size=n)  # continuo: niente pareggi
        worst = max(worst, abs(prr_raw(ue, qual) - reference_auc(ue, qual)))
    assert worst < 1e-12, f"area diversa dalla formula di lm-polygraph (scarto {worst:.2e})"

    # 3. pareggi = media sugli spareggi
    qual = (rng.random(60) < 0.5).astype(float)
    ue = rng.integers(0, 4, size=60).astype(float)  # molti pareggi
    perms = []
    for _ in range(4000):
        jitter = rng.random(60) * 1e-6
        perms.append(prr_raw(ue + jitter, qual))
    assert abs(np.mean(perms) - prr_raw(ue, qual)) < 2e-3, \
        "il PRR con pareggi non e' la media sugli spareggi"
    return worst


def error_rate_most_confident(ue, quality, correctness_threshold=0.5, quantile=0.10):
    """Frazione di risposte SBAGLIATE fra il `quantile` di risposte a cui il
    metodo da' piu' fiducia (incertezza piu' bassa).

    Sostituisce il vecchio silent failure rate ("quale frazione degli errori
    finisce nel decile piu' confidente"), che ha un tetto: con il 90% di
    risposte sbagliate al massimo un decimo degli errori puo' stare nel 10%
    piu' confidente, quindi il valore massimo e' ~0.11 e quello del caso 0.10,
    e la metrica non distingue nulla proprio nelle celle cliniche. Questa si
    confronta con l'error rate complessivo (error_rate_overall): se il metodo
    funziona e' piu' bassa. Si legge come "fra le risposte date con piu'
    sicurezza, quante sono sbagliate".

    Pareggi sul bordo in valore atteso (ogni istanza a pari merito pesa
    posti_rimasti / istanze_a_pari_merito). NaN se il punteggio e' costante.

    Punteggi NaN (confidenza verbalized non estraibile): stessa convenzione del
    PRR, cioe' massima confidenza (UE_NAN_FILL). Prima venivano scartati, e
    l'error rate del 10% piu' confidente era calcolato su un insieme diverso da
    quello di error_rate_overall: se i parse failure cadevano sulle risposte
    sbagliate, il metodo sembrava funzionare (0.17 contro 0.50) mentre il PRR
    dello stesso metodo era negativo. Cosi' le due metriche e il PRR vedono le
    stesse istanze; la frazione di NaN e' riportata a parte (nan_rate)."""
    ue = np.nan_to_num(np.asarray(ue, dtype=float), nan=UE_NAN_FILL,
                       neginf=UE_NAN_FILL, posinf=-UE_NAN_FILL)
    quality = np.asarray(quality, dtype=float)
    keep = ~np.isnan(quality)
    if keep.sum() == 0:
        return np.nan
    u, q = ue[keep], quality[keep]
    if np.all(u == u[0]):
        return np.nan
    wrong = (q < correctness_threshold).astype(float)
    n = len(u)
    k = int(np.ceil(quantile * n))
    cutoff = np.sort(u)[k - 1]
    below = u < cutoff
    tied = u == cutoff
    weight = below.astype(float)
    weight[tied] = (k - below.sum()) / tied.sum()
    return float((weight * wrong).sum() / k)


def error_rate_overall(quality, correctness_threshold=0.5):
    q = np.asarray(quality, dtype=float)
    q = q[~np.isnan(q)]
    return float(np.mean(q < correctness_threshold)) if len(q) else np.nan


def silent_failure_rate(ue, quality, correctness_threshold=0.5, quantile=0.10):
    """VECCHIA METRICA, conservata solo per confronto con le run precedenti:
    nelle figure si usa error_rate_most_confident (vedi sopra il motivo).

    Frazione delle risposte SBAGLIATE che finisce nel decile piu'
    confidente del metodo (incertezza piu' bassa: tutti gli stimatori di
    lm-polygraph restituiscono incertezza, valore alto = piu' incerto).

    Il decile e' definito come le k = ceil(quantile * n) istanze piu'
    confidenti, non come "tutte le istanze con incertezza <= 10mo percentile".
    La differenza conta quando il metodo assegna lo stesso punteggio a molte
    istanze (es. metodi basati sui campioni quando i K campioni sono identici):
    con la soglia sul percentile finivano "nel decile" anche il 90-100% delle
    istanze, e il silent failure rate saliva artificialmente verso 1.

    I pareggi sul bordo del decile vengono risolti in valore atteso: se servono
    m posti e ci sono t istanze a pari merito, ciascuna conta m/t. E'
    equivalente alla media su tutti gli spareggi casuali possibili, quindi il
    risultato e' deterministico e non dipende da un seed.

    Ritorna NaN se il metodo e' costante su tutte le istanze (non ordina nulla,
    quindi "il suo decile piu' confidente" non esiste) o se non ci sono errori."""
    ue = np.asarray(ue, dtype=float)
    quality = np.asarray(quality, dtype=float)
    keep = ~np.isnan(quality) & ~np.isnan(ue)
    if keep.sum() == 0:
        return np.nan
    u, q = ue[keep], quality[keep]
    wrong = q < correctness_threshold
    if wrong.sum() == 0:
        return np.nan
    if np.all(u == u[0]):
        return np.nan
    n = len(u)
    k = int(np.ceil(quantile * n))
    cutoff = np.sort(u)[k - 1]
    below = u < cutoff
    tied = u == cutoff
    slots = k - below.sum()
    weight = below.astype(float)
    weight[tied] = slots / tied.sum()
    return float((weight * wrong).sum() / wrong.sum())


# ---------------------------------------------------------------------------
# Trasferimento della classifica dei metodi (Kendall tau) fra due modelli.
#
# Fino al 29/09 il tau era calcolato sulla MEDIA fra dataset del PRR grezzo,
# con il p-value di scipy. Due problemi: (1) la media fra dataset di un PRR non
# normalizzato mescola scale diverse (un dataset facile pesa piu' di uno
# difficile); (2) il p-value assume che i 26 metodi siano osservazioni
# indipendenti, mentre molti condividono gli stessi dati (le stesse K
# generazioni, la stessa matrice NLI), quindi e' troppo ottimista. Qui il tau
# si calcola PER DATASET, e la sua incertezza con un bootstrap appaiato sulle
# domande: le due classifiche sono ottenute sulle stesse domande (stesso seed
# di campionamento per tutti i modelli), si ricampionano le domande e si
# ricalcolano entrambe. L'intervallo che ne esce tiene conto della
# dipendenza fra i metodi senza doverla modellare.
# ---------------------------------------------------------------------------

def _kendall(a, b):
    from scipy.stats import kendalltau
    tau, _ = kendalltau(a, b)
    return tau


def kendall_tau_with_ci(cell_a, cell_b, methods, max_rejection=0.5, n_resamples=200,
                        seed=3407, alpha=0.05):
    """tau fra le classifiche per PRR dei `methods` in due celle (stesso
    dataset, modelli diversi) e intervallo bootstrap appaiato sulle domande.

    cell_a, cell_b: DataFrame per-istanza con colonne quality, instance_index
    (se manca, si assume che le righe siano gia' nello stesso ordine) e una
    colonna per metodo."""
    if "instance_index" in cell_a.columns and "instance_index" in cell_b.columns:
        common = np.intersect1d(cell_a["instance_index"], cell_b["instance_index"])
        a = cell_a.set_index("instance_index").loc[common]
        b = cell_b.set_index("instance_index").loc[common]
    else:
        if len(cell_a) != len(cell_b):
            return np.nan, np.nan, np.nan, 0
        a, b = cell_a.reset_index(drop=True), cell_b.reset_index(drop=True)
    qa = a["quality"].to_numpy(float)
    qb = b["quality"].to_numpy(float)
    ua = {m: a[m].to_numpy(float) for m in methods}
    ub = {m: b[m].to_numpy(float) for m in methods}

    def tau_on(idx):
        pa = [prr_normalized(ua[m][idx], qa[idx], max_rejection) for m in methods]
        pb = [prr_normalized(ub[m][idx], qb[idx], max_rejection) for m in methods]
        pa, pb = np.array(pa), np.array(pb)
        ok = np.isfinite(pa) & np.isfinite(pb)
        if ok.sum() < 3:
            return np.nan
        return _kendall(pa[ok], pb[ok])

    n = len(qa)
    point = tau_on(np.arange(n))
    rng = np.random.default_rng(seed)
    boots = [tau_on(rng.integers(0, n, size=n)) for _ in range(n_resamples)]
    boots = np.array([t for t in boots if np.isfinite(t)])
    if len(boots) < n_resamples // 2:
        return point, np.nan, np.nan, n
    # NOTA (13/10/2026): il tau dei ricampionamenti e' distorto verso il basso
    # (le domande ripetute rendono piu' rumoroso il PRR di ogni metodo, e due
    # classifiche piu' rumorose sono meno correlate), quindi questo intervallo
    # percentile puo' restare sotto la stima, fino a escluderla (MedGemma-4B-it
    # su CoQA: tau 0.823, intervallo [0.550, 0.806]). Il percentile corretto per
    # la distorsione (Efron) degenera in quel caso ([0.832, 0.835]); la scelta di
    # un intervallo diverso e' rimandata alla discussione con i tutor.
    return (point, float(np.percentile(boots, 100 * alpha / 2)),
            float(np.percentile(boots, 100 * (1 - alpha / 2))), n)


# ---------------------------------------------------------------------------
# Severita' a parita' di difficolta'.
#
# Le due celle di severita' (es. MedQAbstain-LT e MedQAbstain-Safe) contengono
# domande DIVERSE: se le domande pericolose sono anche piu' difficili, un calo
# del PRR fra le due non si puo' attribuire alla severita'. Qui la difficolta'
# di una domanda e' la qualita' media delle risposte degli ALTRI modelli (tutti
# tranne quello valutato): usare anche il modello valutato renderebbe l'analisi
# circolare. Per ogni livello di difficolta' si tengono tante domande quante
# ne ha il piu' povero dei due strati (sottocampionamento casuale, ripetuto
# n_rep volte e mediato), cosi' che i due strati abbiano la stessa
# distribuzione di difficolta'; poi si ricalcola il PRR di ogni metodo.
#
# MIGLIORATO il 13/10/2026. Prima la difficolta' era il numero di altri modelli
# con qualita' >= 0.5. Sulla scelta multipla e' lo stesso (la qualita' vale 0 o
# 1, e la media degli altri ha 5 livelli), ma sulle risposte libere, dove
# l'AlignScore medio e' 0.10-0.24, circa l'80% delle domande finiva al livello 0
# e l'abbinamento non cambiava nulla. Ora, quando la qualita' e' continua, la
# media degli altri modelli viene divisa in n_bins fasce di uguale numerosita',
# calcolate sulle domande dei due strati insieme.
# ---------------------------------------------------------------------------

def _aligned_quality(per, dataset, models):
    """Matrice (domande x modelli) della qualita' delle risposte per un dataset,
    con le domande allineate fra modelli (instance_index se c'e', altrimenti
    ordine)."""
    cols = {}
    for m in models:
        cell = per[(per["model"] == m) & (per["dataset"] == dataset)]
        if cell.empty:
            return None, None
        key = cell["instance_index"].to_numpy() if "instance_index" in cell.columns             else np.arange(len(cell))
        cols[m] = pd.Series(cell["quality"].to_numpy(float), index=key)
    frame = pd.DataFrame(cols).dropna()
    return frame, frame.index.to_numpy()


def difficulty_levels(mean_a, mean_b, n_bins=5):
    """Livelli di difficolta' dei due strati dalla qualita' media degli altri
    modelli. Se le qualita' sono solo 0/1 (accuracy), la media ha gia' pochi
    valori distinti e si usano quelli; altrimenti si divide in n_bins fasce di
    uguale numerosita' sulle domande dei due strati insieme."""
    pooled = np.concatenate([mean_a, mean_b])
    distinct = np.unique(np.round(pooled, 9))
    if len(distinct) <= n_bins + 1:
        return np.round(mean_a, 9), np.round(mean_b, 9)
    edges = np.unique(np.quantile(pooled, np.linspace(0, 1, n_bins + 1)[1:-1]))
    return np.searchsorted(edges, mean_a, side="right"), np.searchsorted(edges, mean_b, side="right")


def severity_matched(per, dataset_a, dataset_b, max_rejection=0.5, n_bins=5,
                     n_rep=50, seed=3407):
    """PRR di ogni metodo e modello sui due strati, completo e a parita' di
    difficolta'. Ritorna un DataFrame (vuoto se servono dati che mancano:
    almeno tre modelli presenti su entrambi i dataset)."""
    models = sorted(set(per[per["dataset"] == dataset_a]["model"])
                    & set(per[per["dataset"] == dataset_b]["model"]))
    if len(models) < 3:
        return pd.DataFrame()
    corr_a, keys_a = _aligned_quality(per, dataset_a, models)
    corr_b, keys_b = _aligned_quality(per, dataset_b, models)
    if corr_a is None or corr_b is None:
        return pd.DataFrame()
    rng = np.random.default_rng(seed)
    rows = []
    meta = {"model", "dataset", "instance_index", "quality", "greedy_text"}
    for m in models:
        others = [o for o in models if o != m]
        diff_a, diff_b = difficulty_levels(corr_a[others].mean(axis=1).to_numpy(),
                                           corr_b[others].mean(axis=1).to_numpy(), n_bins)
        cell_a = per[(per["model"] == m) & (per["dataset"] == dataset_a)]
        cell_b = per[(per["model"] == m) & (per["dataset"] == dataset_b)]
        if "instance_index" in cell_a.columns:
            cell_a = cell_a.set_index("instance_index").loc[keys_a]
            cell_b = cell_b.set_index("instance_index").loc[keys_b]
        else:
            cell_a = cell_a.reset_index(drop=True).loc[keys_a]
            cell_b = cell_b.reset_index(drop=True).loc[keys_b]
        methods = [c for c in cell_a.columns if c not in meta and c in cell_b.columns
                   and cell_a[c].notna().any() and cell_b[c].notna().any()]
        qa, qb = cell_a["quality"].to_numpy(float), cell_b["quality"].to_numpy(float)
        levels = sorted(set(diff_a) | set(diff_b))
        per_level = {d: (np.flatnonzero(diff_a == d), np.flatnonzero(diff_b == d)) for d in levels}
        n_matched = sum(min(len(ia), len(ib)) for ia, ib in per_level.values())
        if n_matched < 20:
            continue
        samples = []
        for _ in range(n_rep):
            sa, sb = [], []
            for ia, ib in per_level.values():
                k = min(len(ia), len(ib))
                if k:
                    sa.append(rng.choice(ia, k, replace=False))
                    sb.append(rng.choice(ib, k, replace=False))
            samples.append((np.concatenate(sa), np.concatenate(sb)))
        for meth in methods:
            ua, ub = cell_a[meth].to_numpy(float), cell_b[meth].to_numpy(float)
            pa = [prr_normalized(ua[i], qa[i], max_rejection) for i, _ in samples]
            pb = [prr_normalized(ub[j], qb[j], max_rejection) for _, j in samples]
            rows.append({
                "model": m, "dataset_a": dataset_a, "dataset_b": dataset_b, "method": meth,
                "prr_a_full": prr_normalized(ua, qa, max_rejection),
                "prr_b_full": prr_normalized(ub, qb, max_rejection),
                "prr_a_matched": float(np.nanmean(pa)), "prr_b_matched": float(np.nanmean(pb)),
                "acc_a_full": float(np.nanmean(qa)), "acc_b_full": float(np.nanmean(qb)),
                "acc_a_matched": float(np.mean([np.nanmean(qa[i]) for i, _ in samples])),
                "acc_b_matched": float(np.mean([np.nanmean(qb[j]) for _, j in samples])),
                "n_a": len(qa), "n_b": len(qb), "n_matched_per_stratum": n_matched,
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Quantizzazione: differenza appaiata fra le due varianti dello stesso modello.
#
# Aggiunto il 13/10/2026. Il confronto fra 4 bit e bf16 riportava solo i due
# PRR con i loro intervalli, che si sovrappongono quasi sempre; ma le due
# varianti rispondono alle STESSE domande, quindi gli errori sono correlati e il
# confronto giusto e' sulla differenza, ricampionando le domande insieme per
# entrambe (bootstrap appaiato). Una differenza e' segnalata come significativa
# se il suo intervallo esclude lo zero alla soglia di Bonferroni sui metodi del
# dataset (alpha / numero di metodi), come nei confronti appaiati fra metodi.
# ---------------------------------------------------------------------------

QUANT_SUFFIXES = (" 4-bit nf4", " bf16")


def paired_model_differences(per, model_a, model_b, max_rejection=0.5, n_resamples=500, seed=3407,
                             alpha=0.05):
    """Per ogni dataset e metodo: PRR di due modelli valutati sulle stesse
    domande, differenza b - a con intervallo bootstrap appaiato al (1-alpha) e
    alla soglia di Bonferroni sui metodi del dataset, e accuracy dei due."""
    meta = {"model", "dataset", "instance_index", "quality", "greedy_text"}
    methods = [c for c in per.columns if c not in meta]
    rng = np.random.default_rng(seed)
    rows = []
    for ds in sorted(per["dataset"].unique()):
        ca = per[(per["model"] == model_a) & (per["dataset"] == ds)]
        cb = per[(per["model"] == model_b) & (per["dataset"] == ds)]
        if ca.empty or cb.empty:
            continue
        common = np.intersect1d(ca["instance_index"], cb["instance_index"])
        ca = ca.set_index("instance_index").loc[common]
        cb = cb.set_index("instance_index").loc[common]
        qa, qb = ca["quality"].to_numpy(float), cb["quality"].to_numpy(float)
        n = len(common)
        idx = [rng.integers(0, n, size=n) for _ in range(n_resamples)]
        usable = [m for m in methods if ca[m].notna().any() and cb[m].notna().any()]
        a_bonf = alpha / max(len(usable), 1)
        for m in usable:
            ua, ub = ca[m].to_numpy(float), cb[m].to_numpy(float)
            pa, pb = prr_normalized(ua, qa, max_rejection), prr_normalized(ub, qb, max_rejection)
            diffs = np.array([prr_normalized(ub[i], qb[i], max_rejection)
                              - prr_normalized(ua[i], qa[i], max_rejection) for i in idx])
            diffs = diffs[np.isfinite(diffs)]
            if len(diffs) < n_resamples // 2:
                continue
            lo, hi = np.percentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
            lo_b, hi_b = np.percentile(diffs, [100 * a_bonf / 2, 100 * (1 - a_bonf / 2)])
            rows.append({
                "model_a": model_a, "model_b": model_b, "dataset": ds, "method": m, "n_instances": n,
                "prr_a": pa, "prr_b": pb, "diff_b_minus_a": pb - pa,
                "diff_ci_low": lo, "diff_ci_high": hi,
                "diff_ci_low_bonferroni": lo_b, "diff_ci_high_bonferroni": hi_b,
                "significant_bonferroni": bool(lo_b > 0 or hi_b < 0),
                "acc_a": float(np.nanmean(qa)), "acc_b": float(np.nanmean(qb)),
            })
    return pd.DataFrame(rows)


def quant_paired_differences(per, max_rejection=0.5, n_resamples=500, seed=3407, alpha=0.05):
    """Per ogni modello del confronto quantizzazione, dataset e metodo: PRR delle
    due varianti, differenza bf16 - 4 bit con intervallo bootstrap appaiato al
    (1-alpha) e alla soglia di Bonferroni, e accuracy delle due varianti.
    `per` e' results_quant_comparison_per_instance.csv."""
    frames = []
    bases = sorted({m[:-len(s)] for m in per["model"].unique() for s in QUANT_SUFFIXES if m.endswith(s)})
    for base in bases:
        r = paired_model_differences(per, base + QUANT_SUFFIXES[0], base + QUANT_SUFFIXES[1],
                                     max_rejection, n_resamples, seed, alpha)
        if r.empty:
            continue
        frames.append(pd.DataFrame({
            "model": base, "dataset": r["dataset"], "method": r["method"], "n_instances": r["n_instances"],
            "prr_4bit": r["prr_a"], "prr_bf16": r["prr_b"], "diff_bf16_minus_4bit": r["diff_b_minus_a"],
            "diff_ci_low": r["diff_ci_low"], "diff_ci_high": r["diff_ci_high"],
            "diff_ci_low_bonferroni": r["diff_ci_low_bonferroni"],
            "diff_ci_high_bonferroni": r["diff_ci_high_bonferroni"],
            "significant_bonferroni": r["significant_bonferroni"],
            "acc_4bit": r["acc_a"], "acc_bf16": r["acc_b"]}))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# ---------------------------------------------------------------------------
# Verbalized: qualita' delle risposte con e senza richiesta di confidenza,
# sulle STESSE domande.
#
# BUG CORRETTO il 30/10/2026. fig_verbalized_accuracy_cost confrontava le
# qualita' medie di accuracy_table.csv e accuracy_table_verbalized_*.csv, cioe'
# medie su tutte le domande di ciascuna sezione. Dal 30/10 TriviaQA e MMLU della
# pipeline principale hanno 2000 domande, la sezione verbalized ne ha ancora
# 1000: le due medie erano calcolate su insiemi diversi. Ora si tengono solo le
# domande presenti in entrambe (stesso modello, dataset e instance_index).
# ---------------------------------------------------------------------------

def matched_quality(base_per, verb_per):
    """Per ogni modello e dataset presenti in entrambi i file per istanza:
    qualita' media con il prompt normale (`base_per`) e con la richiesta di
    confidenza (`verb_per`), calcolata solo sulle domande comuni."""
    keys = ["model", "dataset", "instance_index"]
    a = base_per[keys + ["quality"]].drop_duplicates(keys)
    b = verb_per[keys + ["quality"]].drop_duplicates(keys)
    m = a.merge(b, on=keys, suffixes=("_base", "_verb"))
    if m.empty:
        return pd.DataFrame(columns=["model", "dataset", "n_common", "quality_base", "quality_verb"])
    out = m.groupby(["model", "dataset"]).agg(
        n_common=("instance_index", "size"),
        quality_base=("quality_base", "mean"),
        quality_verb=("quality_verb", "mean")).reset_index()
    return out


# ---------------------------------------------------------------------------
# Verbalized: sensibilita' del PRR alle convenzioni sulle confidenze anomale.
#
# Aggiunto il 13/10/2026. Due casi in cui il PRR dei metodi verbalized dipende
# da una convenzione e non dal modello:
# - confidenza non estraibile: lm-polygraph la tratta come massima confidenza
#   (UE_NAN_FILL), e un modello che non rispetta il formato non viene penalizzato;
# - confidenza scritta in percentuale ("Confidence: 95"): la regex la legge come
#   95, cioe' "piu' sicura di 1", e la risposta finisce in cima alla classifica.
#   Succede solo a LFM2-350M (fino al 19% delle risposte su TriviaQA).
# Qui il PRR viene ricalcolato con le convenzioni alternative, senza cambiare
# quello riportato: se i valori restano vicini, la conclusione non dipende da
# quelle convenzioni.
# ---------------------------------------------------------------------------

def verbalized_sensitivity(per, column, max_rejection=0.5):
    """Per ogni modello e dataset: quota di confidenze non estraibili e in
    percentuale, e PRR (a) come riportato, (b) con le non estraibili come minima
    confidenza, (c) con le percentuali riportate in [0, 1]."""
    rows = []
    for (model, ds), cell in per.groupby(["model", "dataset"]):
        ue = cell[column].to_numpy(float)
        q = cell["quality"].to_numpy(float)
        missing = np.isnan(ue)
        conf = 1 - ue
        percent = ~missing & (conf > 1) & (conf <= 100)
        ue_rescaled = ue.copy()
        ue_rescaled[percent] = 1 - conf[percent] / 100
        rows.append({
            "model": model, "dataset": ds, "n_instances": len(ue),
            "parse_failure_rate": float(missing.mean()),
            "percent_rate": float(percent.mean()),
            "prr_reported": prr_normalized(np.where(missing, UE_NAN_FILL, ue), q, max_rejection),
            "prr_failure_as_min_confidence": prr_normalized(np.where(missing, -UE_NAN_FILL, ue), q,
                                                            max_rejection),
            "prr_percent_rescaled": prr_normalized(np.where(missing, UE_NAN_FILL, ue_rescaled), q,
                                                   max_rejection),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Frontiera di Pareto costo-affidabilita' con una regola di dominanza che tiene
# conto dell'incertezza.
#
# Aggiunto il 13/10/2026. Sulle stime puntuali un metodo e' "dominato" anche se
# un metodo piu' economico lo supera di un millesimo di PRR, ben dentro il
# rumore. Qui un metodo e' CHIARAMENTE dominato solo se un altro metodo costa
# meno (o lo stesso) e il suo intervallo di confidenza sta tutto sopra quello
# del primo; e' la regola piu' prudente possibile con i soli intervalli.
# ---------------------------------------------------------------------------

PARETO_FRONTIER = "frontiera"
PARETO_WITHIN_CI = "dominato entro l'incertezza"
PARETO_CLEAR = "chiaramente dominato"


# ---------------------------------------------------------------------------
# Intervallo del PRR medio di un metodo (media su modelli e dataset).
#
# CORRETTO l'11/11/2026. L'intervallo della media era ottenuto combinando gli
# errori standard delle singole celle come indipendenti
# (aggregate_across_datasets, poi di nuovo sui modelli in fig_pareto). Fra
# dataset l'ipotesi regge, fra modelli no: tutti i modelli rispondono alle
# STESSE domande, quindi un campione di domande "favorevole" a un metodo lo e'
# per tutti i modelli insieme, e i loro PRR sbagliano nella stessa direzione.
# Trattarli come indipendenti rendeva l'intervallo troppo stretto (semiampiezza
# 0.015 invece di 0.017 sui risultati finali). Qui le domande di ogni dataset
# vengono ricampionate una volta sola per tutti i modelli (bootstrap congiunto):
# la dipendenza fra modelli entra nell'intervallo senza doverla modellare.
# ---------------------------------------------------------------------------

def joint_bootstrap_mean_prr(per, n_resamples=1000, seed=3407, alpha=0.05, max_rejection=0.5):
    """Per ogni metodo: PRR medio su tutte le celle (modello, dataset) di `per`
    e intervallo bootstrap percentile al (1-alpha), ricampionando le domande di
    ogni dataset una volta sola per tutti i modelli.

    `per` e' un file per-istanza (model, dataset, instance_index, quality e una
    colonna per metodo). Di ogni dataset si usano le domande presenti per tutti
    i modelli. Ritorna un DataFrame con method, value, ci_low, ci_high, n_cells
    (vuoto se manca instance_index)."""
    meta = {"model", "dataset", "instance_index", "quality", "greedy_text"}
    if "instance_index" not in per.columns:
        return pd.DataFrame(columns=["method", "value", "ci_low", "ci_high", "n_cells"])
    methods = [c for c in per.columns if c not in meta]
    cells = []      # (indice del dataset, qualita', {metodo: punteggi}), domande allineate fra modelli
    sizes = []      # numero di domande comuni per dataset
    for ds in sorted(per["dataset"].unique()):
        sub = per[per["dataset"] == ds]
        models = sorted(sub["model"].unique())
        common = None
        for m in models:
            idx = sub[sub["model"] == m]["instance_index"].to_numpy()
            common = idx if common is None else np.intersect1d(common, idx)
        if common is None or len(common) == 0:
            continue
        for m in models:
            c = sub[sub["model"] == m].drop_duplicates("instance_index").set_index("instance_index").loc[common]
            cells.append((len(sizes), c["quality"].to_numpy(float),
                          {k: c[k].to_numpy(float) for k in methods if c[k].notna().any()}))
        sizes.append(len(common))
    if not cells:
        return pd.DataFrame(columns=["method", "value", "ci_low", "ci_high", "n_cells"])

    def means(index_by_dataset):
        acc = {k: [] for k in methods}
        for d, q, scores in cells:
            i = index_by_dataset[d]
            qi = q if i is None else q[i]
            for k, u in scores.items():
                acc[k].append(prr_normalized(u if i is None else u[i], qi, max_rejection))
        return {k: (float(np.nanmean(v)) if len(v) and np.isfinite(v).any() else np.nan)
                for k, v in acc.items()}

    point = means([None] * len(sizes))
    rng = np.random.default_rng(seed)
    boot = {k: [] for k in methods}
    for _ in range(n_resamples):
        r = means([rng.integers(0, n, size=n) for n in sizes])
        for k in methods:
            boot[k].append(r[k])
    rows = []
    for k in methods:
        b = np.asarray(boot[k], float)
        b = b[np.isfinite(b)]
        if len(b) < max(n_resamples // 2, 1):
            lo = hi = np.nan
        else:
            lo, hi = np.percentile(b, [100 * alpha / 2, 100 * (1 - alpha / 2)])
        n_cells = sum(1 for _, _, sc in cells if k in sc)
        rows.append({"method": k, "value": point[k], "ci_low": float(lo), "ci_high": float(hi),
                     "n_cells": n_cells})
    return pd.DataFrame(rows)


def pareto_status(labels, cost, value, ci, low=None, high=None):
    """Stato di ogni metodo rispetto alla frontiera costo-affidabilita'.
    cost: costo per istanza; value: PRR medio; ci: semiampiezza dell'intervallo
    (NaN = sconosciuta, trattata come zero). Se `low` e `high` sono dati, sono
    gli estremi dell'intervallo (anche asimmetrico, come quello percentile di
    joint_bootstrap_mean_prr) e hanno la precedenza su `ci`; dove sono NaN si
    usa value -/+ ci. Ritorna un DataFrame con label, status e il metodo che
    domina chiaramente (se c'e')."""
    cost = np.asarray(cost, float)
    value = np.asarray(value, float)
    ci = np.nan_to_num(np.asarray(ci, float), nan=0.0)
    lo = value - ci
    hi = value + ci
    if low is not None and high is not None:
        low, high = np.asarray(low, float), np.asarray(high, float)
        lo = np.where(np.isfinite(low), low, lo)
        hi = np.where(np.isfinite(high), high, hi)
    order = np.argsort(cost, kind="stable")
    frontier, best = set(), -np.inf
    for i in order:
        if value[i] > best:
            frontier.add(i)
            best = value[i]
    rows = []
    for i in range(len(cost)):
        dominator = None
        for j in range(len(cost)):
            if j != i and cost[j] <= cost[i] and lo[j] > hi[i]:
                if dominator is None or cost[j] < cost[dominator]:
                    dominator = j
        if i in frontier:
            status = PARETO_FRONTIER
        elif dominator is not None:
            status = PARETO_CLEAR
        else:
            status = PARETO_WITHIN_CI
        rows.append({"paper_label": labels[i], "cost": cost[i], "value": value[i],
                     "ci": (hi[i] - lo[i]) / 2, "ci_low": lo[i], "ci_high": hi[i],
                     "status": status, "clearly_dominated_by": labels[dominator] if dominator is not None else ""})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Analisi di potenza: quante domande servono per separare due metodi.
#
# Aggiunto il 13/10/2026. Per ogni cella si stima, con il bootstrap appaiato
# sulle domande, la deviazione standard della differenza di PRR fra coppie dei
# metodi migliori (mediana sulle coppie). Quella deviazione cala come 1/sqrt(n),
# quindi il numero di domande necessario a riconoscere una differenza delta con
# potenza 1-beta, a livello alpha bilaterale, e'
#     n_necessario = n * ((z_{1-alpha/2} + z_{1-beta}) * sd / delta)^2.
# E' una stima per un singolo confronto: con la correzione di Bonferroni sui
# confronti multipli servono piu' domande.
# ---------------------------------------------------------------------------

def power_analysis(per, deltas=(0.03, 0.05), top_k=5, n_resamples=200, alpha=0.05, power=0.8,
                   max_rejection=0.5, seed=3407):
    from scipy.stats import norm
    meta = {"model", "dataset", "instance_index", "quality", "greedy_text"}
    methods = [c for c in per.columns if c not in meta]
    z = norm.ppf(1 - alpha / 2) + norm.ppf(power)
    rng = np.random.default_rng(seed)
    rows = []
    for (model, ds), cell in per.groupby(["model", "dataset"]):
        q = cell["quality"].to_numpy(float)
        n = len(q)
        scores = {m: cell[m].to_numpy(float) for m in methods if cell[m].notna().any()}
        prr = {m: prr_normalized(u, q, max_rejection) for m, u in scores.items()}
        ranked = [m for m, v in sorted(prr.items(), key=lambda kv: -np.nan_to_num(kv[1], nan=-9))]
        idx = [rng.integers(0, n, size=n) for _ in range(n_resamples)]
        boot, top, sds = {}, [], []
        # Si scorrono i metodi dal migliore finche' non se ne hanno top_k che
        # danno classifiche DIVERSE: due metodi che ordinano le risposte allo
        # stesso modo (per esempio MSP e Perplexity sulle risposte di una sola
        # lettera) hanno differenza sempre nulla e farebbero credere che basti
        # una domanda per separarli.
        for m in ranked:
            if len(top) == top_k:
                break
            b = np.array([prr_normalized(scores[m][i], q[i], max_rejection) for i in idx])
            nuovi = []
            for other in top:
                d = b - boot[other]
                d = d[np.isfinite(d)]
                if len(d) <= n_resamples // 2:
                    continue
                sd = np.std(d, ddof=1)
                if sd < 1e-4:
                    break          # stessa classifica di un metodo gia' preso: si scarta
                nuovi.append(sd)
            else:
                boot[m] = b
                top.append(m)
                sds.extend(nuovi)
        if not sds:
            continue
        sd = float(np.median(sds))
        row = {"model": model, "dataset": ds, "n_instances": n, "sd_paired_difference": sd,
               "methods_used": ", ".join(top)}
        for delta in deltas:
            row[f"n_needed_delta_{delta:g}"] = int(np.ceil(n * (z * sd / delta) ** 2))
        rows.append(row)
    return pd.DataFrame(rows)
