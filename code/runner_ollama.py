"""Runner Ollama (local + cloud) — interface alinhada com `runner.call(...)`.

Suporta modelos cloud (sufixo `:cloud`, ex.: gpt-oss-120b:cloud) e locais
(ex.: llama3.2:3b). API REST do Ollama em http://localhost:11434.
"""

from __future__ import annotations

import json
import urllib.request
from dataclasses import dataclass

OLLAMA_MODELS = {
    "gpt-oss-120b":   "gpt-oss:120b-cloud",
    "deepseek-v3-2":  "deepseek-v3.2:cloud",
    "qwen3-next-80b": "qwen3-next:80b-cloud",
    "gemma4":         "gemma4:31b-cloud",
    # Locais
    "deepseek-r1-7b":  "deepseek-r1:7b",
    "gemma3-12b":     "gemma3:12b",
    "llama3-2-3b":    "llama3.2:3b",
    "qwen2-5-7b":     "qwen2.5:7b",
}


@dataclass(frozen=True)
class Response:
    model: str
    text: str
    input_tokens: int
    output_tokens: int
    stop_reason: str


def call(model_key: str, system: str, user: str,
         max_tokens: int = 128) -> Response:
    model = OLLAMA_MODELS[model_key]
    url = "http://localhost:11434/api/chat"

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user",   "content": user},
        ],
        "stream": False,
        "options": {
            "temperature": 1.0,
            "num_predict": max_tokens,
        },
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with urllib.request.urlopen(req, timeout=1200) as r:
        data = json.loads(r.read())

    text = data.get("message", {}).get("content", "")
    return Response(
        model=model,
        text=text,
        input_tokens=data.get("prompt_eval_count", 0),
        output_tokens=data.get("eval_count", 0),
        stop_reason=data.get("done_reason", "") or ("stop" if data.get("done") else ""),
    )
