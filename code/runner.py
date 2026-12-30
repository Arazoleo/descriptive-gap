"""Runner Claude API para o protótipo.

Modelos:
- haiku-4-5  → claude-haiku-4-5
- sonnet-4-6 → claude-sonnet-4-6
- opus-4-7   → claude-opus-4-7

Notas:
- Opus 4.7 não aceita `temperature` (removido). Usamos default (não determinístico).
- Para Haiku e Sonnet usamos temperature=0 para reprodutibilidade por instância.
"""

from __future__ import annotations

from dataclasses import dataclass

import anthropic
from dotenv import load_dotenv

load_dotenv()  # ANTHROPIC_API_KEY a partir de .env no CWD

MODELS = {
    "haiku-4-5":  "claude-haiku-4-5",
    "sonnet-4-6": "claude-sonnet-4-6",
    "opus-4-7":   "claude-opus-4-7",
    "fable-5":    "claude-fable-5",
}

# Modelos que NÃO aceitam `temperature` (usam adaptive thinking)
_NO_TEMPERATURE = {"claude-opus-4-7", "claude-fable-5"}


@dataclass(frozen=True)
class Response:
    model: str
    text: str
    input_tokens: int
    output_tokens: int
    stop_reason: str


_client: anthropic.Anthropic | None = None


def _get_client() -> anthropic.Anthropic:
    global _client
    if _client is None:
        _client = anthropic.Anthropic()
    return _client


def call(model_key: str, system: str, user: str,
         max_tokens: int = 128,
         temperature: float | None = None) -> Response:
    """Chamada à API.

    Por defeito (`temperature=None`) usa o sampling default de cada modelo
    — coloca todos os 4 modelos em pé de igualdade (Opus 4.7 e Fable 5
    não aceitam o parâmetro e usam adaptive thinking; Haiku/Sonnet usam
    o seu default ~1.0). Resolve o decoding confound da review.

    Para reproduzir a v3 antiga (Haiku/Sonnet a 0, Opus/Fable adaptive),
    passar `temperature=0.0` explícito.
    """
    client = _get_client()
    model = MODELS[model_key]

    kwargs: dict = dict(
        model=model,
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": user}],
    )
    if temperature is not None and model not in _NO_TEMPERATURE:
        kwargs["temperature"] = temperature

    msg = client.messages.create(**kwargs)
    text = "".join(b.text for b in msg.content if b.type == "text")
    return Response(
        model=model,
        text=text,
        input_tokens=msg.usage.input_tokens,
        output_tokens=msg.usage.output_tokens,
        stop_reason=msg.stop_reason or "",
    )
