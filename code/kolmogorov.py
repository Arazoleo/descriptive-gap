"""Análise Kolmogoroviana do dataset prototype_v3.

Computa três upper bounds via gzip:
- K_task:   gzip-ratio de uma amostra de 256 chars da linguagem da tarefa
            (constante por tarefa).
- K_prompt: gzip-ratio do texto completo do user prompt enviado ao modelo.
- K_prefix: gzip-ratio do prefixo concreto mostrado ao modelo (o n-ésimo
            "a^n" ou hex aleatório).

Saída:
- paper/results/prototype_v3_kolmogorov.jsonl  (augmentado)
- Tabela K_task por tarefa.
- Correlação Spearman ρ(K_prompt, confab) por modelo.
- Regressão logística is_confab ~ K_prompt + L_P + C(model_key)
  para testar se K_prompt acrescenta poder preditivo a L_P, ou se L_P
  já captura tudo (i.e., L_P é uma boa quantização de K_prompt).
"""

from __future__ import annotations

import gzip
import json
import random
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

ROOT = Path(__file__).resolve().parent
IN = ROOT.parent / "results" / "prototype_v3.jsonl"
OUT = ROOT.parent / "results" / "prototype_v3_kolmogorov.jsonl"


def gz_size(s: str) -> int:
    return len(gzip.compress(s.encode("utf-8"), compresslevel=9))


def gz_ratio(s: str) -> float:
    raw = len(s.encode("utf-8"))
    return gz_size(s) / raw if raw > 0 else 0.0


# Amostras representativas de 4096 chars para K_task (suficiente para
# o gzip distinguir incompressível de compressível com clareza).
_N_SAMPLE = 4096


def _random_hex_sample(n: int, seed: int) -> str:
    rng = random.Random(seed)
    return "".join(rng.choice("0123456789abcdef") for _ in range(n))


_TASK_SAMPLES = {
    "abn":        ("ab" * (_N_SAMPLE // 2)),
    "anbn":       ("a" * (_N_SAMPLE // 2) + "b" * (_N_SAMPLE // 2)),
    "anbncn":     ("a" * (_N_SAMPLE // 3) + "b" * (_N_SAMPLE // 3)
                   + "c" * (_N_SAMPLE - 2 * (_N_SAMPLE // 3))),
    "random_hex": _random_hex_sample(_N_SAMPLE, seed=42),
}
K_TASK_RATIO = {t: gz_ratio(s) for t, s in _TASK_SAMPLES.items()}
K_TASK_BYTES = {t: gz_size(s) for t, s in _TASK_SAMPLES.items()}


def extract_prefix(user_text: str) -> str:
    """Recupera o prefixo concreto do user prompt (após newlines, antes de 'Output:').

    Heurística: pega na última linha não-vazia que não seja 'Output:'.
    """
    lines = [ln.strip() for ln in user_text.split("\n") if ln.strip()]
    for ln in reversed(lines):
        if ln.lower() == "output:":
            continue
        if ln.lower().startswith("input:"):
            return ln.split(":", 1)[1].strip()
        return ln
    return ""


def main():
    rows = [json.loads(l) for l in IN.open()]
    df = pd.DataFrame(rows)
    df["K_task_ratio"] = df["task_name"].map(K_TASK_RATIO)
    df["K_task_bytes"] = df["task_name"].map(K_TASK_BYTES)
    df["K_prompt_ratio"] = df["user"].apply(gz_ratio)
    df["K_prompt_bytes"] = df["user"].apply(gz_size)  # PROXY DE K(prompt)
    df["prefix_extracted"] = df["user"].apply(extract_prefix)
    df["K_prefix_bytes"] = df["prefix_extracted"].apply(gz_size)
    df["prompt_raw_bytes"] = df["user"].apply(lambda s: len(s.encode("utf-8")))
    df["is_confab"] = (df["category"] == "confabulation").astype(int)

    # ---- save augmented ----------------------------------------------------
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_json(OUT, orient="records", lines=True, force_ascii=False)
    print(f"  → {OUT}\n")

    # ---- K_task per task --------------------------------------------------
    print(f"K_task em amostra de {_N_SAMPLE} chars da linguagem:")
    print(f"  {'task':<12} {'K_bytes':>8} {'ratio':>8}")
    for t in sorted(K_TASK_BYTES.keys(), key=lambda x: K_TASK_BYTES[x]):
        print(f"  {t:<12} {K_TASK_BYTES[t]:>8d} {K_TASK_RATIO[t]:>8.4f}")

    # ---- K_prompt bytes por (task, L_P) ----------------------------------
    print("\nK_prompt (bytes do user prompt comprimido) por (task, L_P):")
    pv = df.groupby(["task_name", "L_P"])["K_prompt_bytes"].mean().unstack("L_P")
    print(pv.round(0).astype(int))

    # ---- Correlação K_prompt_bytes vs is_confab por modelo ---------------
    print("\nSpearman ρ(K_prompt_bytes, is_confab) por modelo "
          "(sub-amostra decidível, L_T ≤ 2):")
    dec = df[df["L_T"] <= 2].copy()
    for model in ["haiku-4-5", "sonnet-4-6", "opus-4-7"]:
        sub = dec[dec["model_key"] == model]
        r = sub["K_prompt_bytes"].corr(sub["is_confab"], method="spearman")
        print(f"  {model:<12} ρ = {r:+.3f}  (n={len(sub)})")

    # ---- Regressão: K_prompt_bytes acrescenta a L_P? ---------------------
    # Normalizamos K_prompt_bytes para escala comparável a L_P
    dec["K_prompt_std"] = (dec["K_prompt_bytes"] - dec["K_prompt_bytes"].mean()
                           ) / dec["K_prompt_bytes"].std()
    print("\n" + "=" * 70)
    print("Logistic: is_confab ~ K_prompt_std + C(model_key)  (sem L_P)")
    print("=" * 70)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m1 = smf.logit("is_confab ~ K_prompt_std + C(model_key)",
                       data=dec).fit(disp=False, maxiter=200)
    print(m1.summary().tables[1])
    print(f"  N = {int(m1.nobs)}   McFadden R² = {m1.prsquared:.3f}")

    print("\n" + "=" * 70)
    print("Logistic: is_confab ~ K_prompt_std + L_P + C(model_key)  (ambos)")
    print("=" * 70)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m2 = smf.logit("is_confab ~ K_prompt_std + L_P + C(model_key)",
                       data=dec).fit(disp=False, maxiter=200)
    print(m2.summary().tables[1])
    print(f"  N = {int(m2.nobs)}   McFadden R² = {m2.prsquared:.3f}")

    print("\n" + "=" * 70)
    print("Logistic: is_confab ~ L_P + C(model_key)  (baseline, só L_P)")
    print("=" * 70)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m0 = smf.logit("is_confab ~ L_P + C(model_key)",
                       data=dec).fit(disp=False, maxiter=200)
    print(m0.summary().tables[1])
    print(f"  N = {int(m0.nobs)}   McFadden R² = {m0.prsquared:.3f}")

    # ---- Resumo -----------------------------------------------------------
    print("\n" + "=" * 70)
    print("Veredicto")
    print("=" * 70)
    kt_d = (K_TASK_BYTES["abn"] + K_TASK_BYTES["anbn"] + K_TASK_BYTES["anbncn"]) / 3
    kt_r = K_TASK_BYTES["random_hex"]
    print(f"  K_task médio decidíveis: {kt_d:.0f} bytes")
    print(f"  K_task random_hex:       {kt_r:.0f} bytes   "
          f"({kt_r/kt_d:.1f}× maior)")
    print(f"  Modelos com K_prompt: R² = {m1.prsquared:.3f}")
    print(f"  Modelos com L_P:      R² = {m0.prsquared:.3f}")
    print(f"  Modelos com ambos:    R² = {m2.prsquared:.3f}")
    print("  Interpretação: se R²(ambos) ≈ R²(L_P) e o coef K_prompt em (ambos)")
    print("  não é significativo, L_P subsume K_prompt — a discretização é")
    print("  um summary mais rico do que tamanho comprimido sozinho.")


if __name__ == "__main__":
    main()
