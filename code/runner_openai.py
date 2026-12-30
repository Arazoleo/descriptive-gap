"""Runner OpenAI — interface alinhada com `runner.call(...)` do Anthropic.

Modelos:
- gpt-5-4    → gpt-5.4 (current top, Opus/Fable tier)
- gpt-4o     → gpt-4o (legacy, Sonnet tier)
- gpt-5-4-mini → gpt-5.4-mini (Haiku tier, cheap)

Sampling: usa `temperature=1.0` default (a OpenAI requer este valor para
muitos modelos GPT-5; para outros aceita 0-2). Modelos `gpt-5-pro` e
reasoning (`o1`, `o3`) podem rejeitar `temperature`; fallback omite.
"""

from __future__ import annotations

from dataclasses import dataclass

import openai
from dotenv import load_dotenv

load_dotenv()

OPENAI_MODELS = {
    "gpt-5-4":      "gpt-5.4",
    "gpt-5-4-mini": "gpt-5.4-mini",
    "gpt-4o":       "gpt-4o",
    # Para uso futuro:
    "gpt-5-5":      "gpt-5.5",
    "o3":           "o3",
}

# Modelos que NÃO aceitam `temperature` arbitrária
_NO_TEMPERATURE = {"o1", "o3", "o4-mini", "gpt-5-pro", "gpt-5.4-pro", "gpt-5.5-pro"}


@dataclass(frozen=True)
class Response:
    model: str
    text: str
    input_tokens: int
    output_tokens: int
    stop_reason: str


_client: openai.OpenAI | None = None


def _get_client() -> openai.OpenAI:
    global _client
    if _client is None:
        _client = openai.OpenAI()
    return _client


def call(model_key: str, system: str, user: str,
         max_tokens: int = 128) -> Response:
    client = _get_client()
    model = OPENAI_MODELS[model_key]

    kwargs: dict = dict(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        max_completion_tokens=max_tokens,
    )
    # Tenta com temperature; se rejeitar, retry sem
    try:
        if model not in _NO_TEMPERATURE:
            kwargs_with_temp = {**kwargs, "temperature": 1.0}
            r = client.chat.completions.create(**kwargs_with_temp)
        else:
            r = client.chat.completions.create(**kwargs)
    except openai.BadRequestError as e:
        if "temperature" in str(e).lower():
            # Retry sem temperature
            r = client.chat.completions.create(**kwargs)
        else:
            raise

    text = r.choices[0].message.content or ""
    return Response(
        model=model,
        text=text,
        input_tokens=r.usage.prompt_tokens,
        output_tokens=r.usage.completion_tokens,
        stop_reason=r.choices[0].finish_reason or "",
    )
