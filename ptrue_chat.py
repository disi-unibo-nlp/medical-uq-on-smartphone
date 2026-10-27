"""P(True) white-box (statistica "p_true") con la domanda di verifica posta nel
formato chat del modello.

BUG CORRETTO il 27/10/2026 -- P(True) fuori formato sui modelli chat. E' lo
stesso difetto di BB P(True) (vedi main.ptrue_prompt), trovato due giorni dopo:
PromptCalculator di lm-polygraph costruisce
    "Question: {q}\n Possible answer:{a}\n Is the possible answer: ..."
mettendo in {q} l'input del modello, che nella pipeline principale e' gia'
formattato con il chat template. Il modello leggeva cosi' la domanda di
verifica dentro il proprio turno, come se l'avesse scritta lui, e la
probabilita' di "True" misurata non rispondeva alla domanda del metodo: PRR
deboli o negativi su Gemma3, MedGemma e Mistral, mentre nella replica (modello
base, senza template) il metodo coincide con il paper. Non era costante come
BB P(True), e per questo non era saltato all'occhio.

La correzione e' la stessa di BB P(True): il prompt della libreria viene
riempito con il testo grezzo della domanda (registrato da
dataset_prep.format_chat_prompt) e poi formattato una volta sola con il chat
template. Token atteso, generazione e punteggio restano quelli della libreria.
Per un input non formattato da noi (replica, modelli senza template) il prompt
e' identico a quello della libreria."""
from lm_polygraph.stat_calculators.prompt import PromptCalculator

from dataset_prep import RAW_CONTENT_BY_PROMPT, format_chat_prompt


class _ChatPrompt:
    """Sostituto del template di PromptCalculator: stessa interfaccia
    .format(q=, s=, a=), ma applica il chat template quando l'input e' stato
    formattato da noi."""

    def __init__(self, template, tokenizer):
        self.template = template
        self.tokenizer = tokenizer

    def format(self, q, s, a):
        raw = RAW_CONTENT_BY_PROMPT.get(q)
        if raw is None or self.tokenizer is None:
            return self.template.format(q=q, s=s, a=a)
        return format_chat_prompt(self.tokenizer, self.template.format(q=raw, s=s, a=a))


class ChatPromptCalculator(PromptCalculator):
    """PromptCalculator con la domanda di verifica nel formato chat. Il resto
    del calcolo (token atteso "True", un solo passo di generazione, log
    probabilita') e' quello della libreria, a cui si delega."""

    def __call__(self, dependencies, texts, model, max_new_tokens=100, **kwargs):
        library_prompt = self.prompt
        self.prompt = _ChatPrompt(library_prompt, getattr(model, "tokenizer", None))
        try:
            return super().__call__(dependencies, texts, model, max_new_tokens=max_new_tokens, **kwargs)
        finally:
            self.prompt = library_prompt


def load_stat_calculator(cfg, env):
    """Builder richiesto da lm-polygraph (StatCalculatorContainer.builder)."""
    return ChatPromptCalculator()
