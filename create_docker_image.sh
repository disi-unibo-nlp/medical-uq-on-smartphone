cd /home/patrignani/mental_chatbot
# Senza argomenti: l'immagine delle run della tesi (transformers 4.57.3).
# Con "tf5": l'immagine per MedGemma 2 e Gemma 4 (transformers 5.16.1), che
# run_docker.sh usa se si esporta DOCKER_IMAGE=mental-chatbot-image-tf5.
if [ "${1:-}" = "tf5" ]; then
    docker build -f build/Dockerfile --build-arg TRANSFORMERS_OVERRIDE=5.16.1 -t mental-chatbot-image-tf5 .
else
    docker build -f build/Dockerfile -t mental-chatbot-image .
fi
