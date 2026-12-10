FROM nvidia/cuda:12.4.0-devel-ubuntu22.04
LABEL maintainer="UniboNLP"

ENV DEBIAN_FRONTEND=noninteractive
WORKDIR /workspace
ENV APP_PATH=/workspace

RUN apt-get update -y && \
    apt-get install -y curl git bash nano build-essential \
                       python3.11 python3.11-venv python3.11-dev python3-pip && \
    apt-get autoremove -y && apt-get clean -y && \
    rm -rf /var/lib/apt/lists/*

# System python3.11 has ensurepip disabled by Debian/Ubuntu policy, so we
# bootstrap pip via a venv instead (same pattern as the guide's RTX 5090 Dockerfile).
RUN python3.11 -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

RUN pip install --upgrade pip
RUN pip install wrapt --upgrade --ignore-installed

RUN pip install torch==2.6.0 torchvision torchaudio \
    --index-url https://download.pytorch.org/whl/cu124

COPY build/requirements.txt build/requirements-nodeps.txt build/requirements-benchmark.txt ./

# Variante per MedGemma 2 e Gemma 4 (10/12/2026): l'architettura gemma4 esiste
# solo da transformers 5.5. Si costruisce con
#   bash create_docker_image.sh tf5
# che passa TRANSFORMERS_OVERRIDE=5.16.1 (la versione con cui e' salvato
# google/medgemma-2-E4B-it) e chiama l'immagine mental-chatbot-image-tf5.
# Senza l'argomento l'immagine resta quella delle run della tesi
# (transformers 4.57.3).
#
# BUG CORRETTO il 10/12/2026 -- import di transformers rotto nell'immagine tf5.
# La prima versione installava la 4.57.3 e la aggiornava in un livello
# successivo. Con docker rootless su faretra, i file della 4.57.3 che la 5.x non
# ha (models/gpt2/tokenization_gpt2_tf.py, backend keras_nlp) ricomparivano
# nell'immagine finale anche dopo aver cancellato la cartella: la build passava,
# ma ogni import falliva con "Backend should be defined in the
# BACKENDS_MAPPING". Ora la versione si sostituisce nel file dei requisiti
# prima della prima installazione, quindi la 4.57.3 non entra mai nell'immagine.
ARG TRANSFORMERS_OVERRIDE=""
RUN if [ -n "$TRANSFORMERS_OVERRIDE" ]; then \
        sed -i "s/^transformers==.*/transformers==$TRANSFORMERS_OVERRIDE/" requirements.txt && \
        grep -q "^transformers==$TRANSFORMERS_OVERRIDE$" requirements.txt; \
    fi
RUN pip install --no-cache-dir -r requirements.txt

# unsloth/weave have huge unpinned dependency trees; installing them together
# with the pinned core stack makes pip backtrack for minutes or fail outright.
# --no-deps keeps them from re-triggering a global resolve.
RUN pip install --no-cache-dir --no-deps -r requirements-nodeps.txt

# lm-polygraph + benchmark deps, installed WITH deps in their own stage so any
# version conflict with the pinned core stack fails loudly here, not silently.
RUN pip install --no-cache-dir -r requirements-benchmark.txt

# AlignScore (used by lm-polygraph's AlignScore generation metric, for
# CoQA/TriviaQA free-form answers) uses spaCy for sentence splitting.
# requirements-benchmark.txt already pins spacy itself, but the actual
# language model is a separate download, not a pip dependency.
RUN python -m spacy download en_core_web_sm

# Controllo finale: transformers si importa insieme alle classi usate dai test.
# PYTORCH_JIT=0 come in run_docker.sh (con il JIT l'import di DeBERTa va in
# segmentation fault).
RUN cd /tmp && PYTORCH_JIT=0 python -c "import transformers, lm_polygraph; from transformers import LlamaConfig, AutoModelForCausalLM, PreTrainedTokenizerFast; print('transformers', transformers.__version__)"


ENV DEBIAN_FRONTEND=dialog