#!/bin/bash
# Porta il codice del branch sui nodi del cluster passando dal PC, senza che i
# nodi parlino con GitHub.
#
# Perche': il repo (disi-unibo-nlp/medical-uq-on-smartphone) e' privato e sui
# nodi non c'e' una credenziale GitHub, quindi `git pull` li' fallisce. Il PC
# invece legge il repo: qui si impacchetta il branch in un "git bundle", lo si
# copia sul nodo via ssh e il nodo lo legge come se fosse il remote.
#
# Uso, dal PC, nella cartella del repo (Git Bash):
#   bash sync_code_to_nodes.sh                 # faretra e moro232
#   bash sync_code_to_nodes.sh moro232         # un nodo solo
#   FORCE=1 bash sync_code_to_nodes.sh faretra # anche con job in corso (vedi sotto)
#
# Protezioni:
# - si rifiuta se il branch locale non coincide con quello sul repo del gruppo:
#   sui nodi deve arrivare solo codice gia' pushato, cioe' visibile ai tutor;
# - si rifiuta su un nodo con job dell'utente in corso o in coda: cambiare
#   main.py, dataset_prep.py, batched_sampling.py o analysis_lib.py durante una
#   catena cambia l'impronta, e i job successivi rifiuterebbero la ripresa;
# - sul nodo fa solo fast-forward: se li' ci sono modifiche locali o commit
#   divergenti si ferma senza toccare nulla.
set -euo pipefail

BRANCH="filo/benchmark-uq"
REPO="/home/patrignani/mental_chatbot"
UTENTE="patrignani"
NODI=("$@")
[ ${#NODI[@]} -eq 0 ] && NODI=(faretra moro232)

git fetch -q origin
LOCALE=$(git rev-parse HEAD)
REMOTO=$(git rev-parse "origin/$BRANCH")
if [ "$LOCALE" != "$REMOTO" ]; then
    echo "!!! Il branch locale ($(git rev-parse --short HEAD)) non coincide con origin/$BRANCH" \
         "($(git rev-parse --short "origin/$BRANCH")): prima commit e push, poi sincronizza."
    exit 1
fi

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
BUNDLE="$TMP/codice.bundle"
git bundle create -q "$BUNDLE" "$BRANCH"
echo "Bundle del branch $BRANCH a $(git rev-parse --short HEAD) creato."

for NODO in "${NODI[@]}"; do
    echo "== $NODO"
    # %N = nodo assegnato (job in corso), %n = nodo richiesto con -w (job in coda)
    JOB=$(ssh -o BatchMode=yes "$NODO" "squeue -h -u $UTENTE -o '%i %T %N %n'" 2>/dev/null \
          | grep -w "$NODO" || true)
    if [ -n "$JOB" ] && [ "${FORCE:-0}" != "1" ]; then
        echo "  job in corso o in coda, non aggiorno (FORCE=1 per forzare, solo se la modifica non"
        echo "  tocca i file dell'impronta):"
        echo "$JOB" | sed 's/^/    /'
        continue
    fi
    DEST="/tmp/codice_$$.bundle"
    scp -q -o BatchMode=yes "$BUNDLE" "$NODO:$DEST"
    ssh -o BatchMode=yes "$NODO" "set -e
        cd $REPO
        trap 'rm -f $DEST' EXIT
        if [ -n \"\$(git status --porcelain --untracked-files=no)\" ]; then
            echo '  !!! modifiche locali ai file versionati, non aggiorno:'; git status --short --untracked-files=no
            exit 1
        fi
        git fetch -q $DEST $BRANCH:refs/remotes/origin/$BRANCH
        git checkout -q $BRANCH
        git merge -q --ff-only origin/$BRANCH
        echo \"  aggiornato a \$(git log -1 --format='%h %s' | cut -c1-70)\"
        git diff --quiet HEAD@{1} HEAD -- build/ 2>/dev/null \
            || echo '  ATTENZIONE: cambiata la cartella build/, ricostruire l immagine (bash create_docker_image.sh)'"
done
