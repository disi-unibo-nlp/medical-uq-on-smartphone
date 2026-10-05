"""Il catalogo delle figure (figure_catalog.py) resta allineato a make_figures.py:
ogni PNG che make_figures.py puo' salvare ha una descrizione, e il catalogo non
descrive figure che non esistono piu'. Senza questo controllo una figura nuova
finirebbe nelle cartelle dei risultati senza didascalia, che e' proprio il
problema che il catalogo deve risolvere."""
import os
import re
import tempfile

import figure_catalog as FC

HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "..", "make_figures.py"), encoding="utf-8").read()

# Nomi dei PNG scritti da make_figures.py, compresi quelli con lo stile o il
# setting nel nome (f-string), espansi sui valori che assumono.
letterali = set(re.findall(r'"((?:fig_|estimator_)[A-Za-z0-9_]+\.png)"', src))
for pattern, valori in ((r'f"(fig_verbalized_)\{style\}(\.png)"', ("numeric", "linguistic")),
                        (r'f"(fig_tabella_parse_failure_)\{style\}(\.png)"', ("numeric", "linguistic")),
                        (r'f"(fig_paper_replica_)\{setting\}(\.png)"', ("whitebox", "blackbox"))):
    m = re.search(pattern, src)
    assert m, f"pattern non trovato in make_figures.py: {pattern} (aggiornare il test)"
    letterali |= {m.group(1) + v + m.group(2) for v in valori}

catalogo = set(FC.CATALOG_FILES)
assert len(catalogo) == len(FC.CATALOG_FILES), "voci duplicate nel catalogo"
mancanti = letterali - catalogo
assert not mancanti, f"figure senza descrizione in figure_catalog.py: {sorted(mancanti)}"
orfane = catalogo - letterali
assert not orfane, f"il catalogo descrive figure che make_figures.py non produce: {sorted(orfane)}"
print(f"OK: {len(catalogo)} figure, ognuna con la sua descrizione")

campi = {"file", "section", "title", "caption", "reading", "function", "data"}
sezioni = {s for s, _ in FC.SECTIONS}
for e in FC.CATALOG:
    assert campi <= set(e), (e.get("file"), campi - set(e))
    assert e["section"] in sezioni, (e["file"], e["section"])
    assert f"def {e['function']}(" in src, (e["file"], "funzione inesistente", e["function"])
    assert e["caption"].strip() and e["reading"].strip(), e["file"]
print("OK: ogni voce ha didascalia, lettura, sezione e una funzione che esiste")

# FIGURES.md: solo le figure presenti, con il numero fisso del catalogo, e
# segnalazione dei PNG non catalogati.
with tempfile.TemporaryDirectory() as d:
    assert FC.write_catalog(d) is None
    for nome in ("fig_accuracy.png", "fig_pareto_cost_quality.png", "fig_nuova.png"):
        open(os.path.join(d, nome), "wb").close()
    testo = open(FC.write_catalog(d), encoding="utf-8").read()
    numeri = dict((e["file"], n) for n, e in FC.numbered())
    assert f"### Figure {numeri['fig_accuracy.png']}." in testo
    assert f"### Figure {numeri['fig_pareto_cost_quality.png']}." in testo
    assert "fig_rank_transfer.png" not in testo
    assert "`fig_nuova.png`" in testo and "without a description" in testo
    assert testo.index("fig_accuracy.png") < testo.index("fig_pareto_cost_quality.png")
    assert "> **Note.**" not in testo
    testo = open(FC.write_catalog(d, note="immagini provvisorie"), encoding="utf-8").read()
    assert "> **Note.** immagini provvisorie" in testo
print("OK: FIGURES.md con le sole figure presenti, numeri fissi, PNG non catalogati segnalati")
print("CATALOGO FIGURE OK")
