"""Copia le figure dell'ultima run in docs/figures/ e ne riscrive il catalogo.

Perche': i risultati non sono versionati (pesano e cambiano a ogni run), ma
chi segue la tesi deve poter vedere le figure aggiornate, con la loro
descrizione, direttamente sul repository. Dopo ogni run si lancia questo script
sulle cartelle dei risultati (pipeline principale e, se ci sono, le repliche) e
si committa docs/figures/.

Le figure vecchie vengono rimosse prima della copia: una figura che la run nuova
non produce piu' non deve restare nel repository come se fosse attuale.

Uso, dalla cartella del repo:
    python3 publish_figures.py results results_paper_replica_wb results_paper_replica_bb
"""
import argparse
import glob
import os
import shutil
import sys

from figure_catalog import CATALOG_FILES, write_catalog

HERE = os.path.dirname(os.path.abspath(__file__))
DEST = os.path.join(HERE, "docs", "figures")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results_dirs", nargs="+")
    parser.add_argument("--note", default=None,
                        help="nota in evidenza in testa a FIGURES.md (es. immagini provvisorie)")
    args = parser.parse_args()

    sorgenti = {}
    for d in args.results_dirs:
        if not os.path.isdir(d):
            print(f"!!! {d} non e' una cartella.")
            return 1
        for path in sorted(glob.glob(os.path.join(d, "*.png"))):
            nome = os.path.basename(path)
            if nome in sorgenti:
                print(f"!!! {nome} presente sia in {os.path.dirname(sorgenti[nome])} sia in {d}: "
                      f"tengo la prima.")
                continue
            sorgenti[nome] = path
    if not sorgenti:
        print("!!! Nessuna figura trovata.")
        return 1

    os.makedirs(DEST, exist_ok=True)
    for vecchia in glob.glob(os.path.join(DEST, "*.png")):
        os.remove(vecchia)
    for nome, path in sorgenti.items():
        shutil.copy2(path, os.path.join(DEST, nome))
    catalogo = write_catalog(DEST, note=args.note)
    non_catalogate = sorted(set(sorgenti) - set(CATALOG_FILES))
    print(f"{len(sorgenti)} figure copiate in {DEST}; catalogo: {catalogo}")
    if non_catalogate:
        print(f"ATTENZIONE: senza descrizione in figure_catalog.py: {', '.join(non_catalogate)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
