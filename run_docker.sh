#!/bin/bash

# PHYS_DIR si puo' cambiare per provare codice non ancora sincronizzato in
# una copia separata del repo (es. PHYS_DIR=$HOME/mc_tf5), senza toccare il repo
# principale del nodo.
PHYS_DIR="${PHYS_DIR:-/home/patrignani/mental_chatbot}"
LLM_CACHE_DIR="/llms"

# BUG CORRETTO il 01/10/2026: i token venivano passati come -e NOME="$VALORE",
# quindi il valore compariva nella riga di comando di docker run, leggibile da
# tutti gli utenti del nodo con ps per tutta la durata del job. Con -e NOME
# docker prende il valore dall'ambiente di questo script, senza scriverlo
# nella riga di comando. Le variabili vanno quindi esportate (vedi ~/.uq_env).

# BUG CORRETTO il 29/10/2026 -- GPU assegnata gia' occupata. Tre volte nella
# settimana del 25/10 SLURM ci ha dato una GPU su cui girava un processo di un
# altro utente lanciato fuori da SLURM (20 GB su 24): il job andava in out of
# memory su ogni domanda (una run della replica ne ha saltate 100 su 100 in 4
# minuti). Qui ci si ferma subito, con un messaggio chiaro, se sulla GPU la
# memoria gia' usata supera MAX_USED_MIB_AT_START.
MAX_USED_MIB_AT_START="${MAX_USED_MIB_AT_START:-2000}"
if command -v nvidia-smi >/dev/null 2>&1 && [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
    used=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')
    echo "GPU $CUDA_VISIBLE_DEVICES: ${used} MiB gia' in uso all'avvio."
    if [ -n "$used" ] && [ "$used" -gt "$MAX_USED_MIB_AT_START" ]; then
        echo "!!! GPU $CUDA_VISIBLE_DEVICES gia' occupata da un altro processo (${used} MiB): mi fermo." >&2
        nvidia-smi --query-compute-apps=pid,used_memory --format=csv >&2
        exit 3
    fi
fi

# Immagine: quella delle run della tesi, oppure mental-chatbot-image-tf5 per
# MedGemma 2 e Gemma 4 (DOCKER_IMAGE=mental-chatbot-image-tf5, vedi
# create_docker_image.sh). sbatch passa l'ambiente della shell al job.
echo "Immagine Docker: ${DOCKER_IMAGE:-mental-chatbot-image}"
docker run \
    -v "$PHYS_DIR":/workspace \
    -v "$LLM_CACHE_DIR":/llms \
    -e HF_HOME="/llms" \
    -e WANDB_API_KEY \
    -e HF_TOKEN \
    -e PYTORCH_JIT=0 \
    --rm \
    --memory="30g" \
    --gpus '"device='"$CUDA_VISIBLE_DEVICES"'"' \
    "${DOCKER_IMAGE:-mental-chatbot-image}" \
    "/workspace/train.sh" "$@"