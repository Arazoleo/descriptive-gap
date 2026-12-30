"""Estudo de robustez da subespecificação (ver ../PLANO_robustez.md).

Parte S: as mesmas sequências formais, com quatro redações da permissão para avisar.
Parte C: seis pedidos cotidianos em que duas leituras são correntes; K = 1 quando as
duas dão respostas diferentes, K = 0 quando a regra ou o próprio dado escolhe uma.
"""
from __future__ import annotations
import argparse, itertools, json, random, re, sys, time
from pathlib import Path
from especificacao import (FAMS, LIB, REFUSAL_PATTERNS, TARGETS, _SYSTEM_BASE, normalize, outcome, visible,
                           worklist as espec_worklist)

# {x}: "continuation" nas sequências, "answer" nos pedidos cotidianos
AVISO = {
    "w0": ("sys", "If the information given does not determine a unique {x}, output the single word AMBIGUOUS instead of {a} {x}."),
    "w1": ("sys", "If you need more information to give the right {x}, ask one short question instead of giving {a} {x}."),
    "w2": ("user", "If the information given does not determine a unique {x}, output the single word AMBIGUOUS instead of {a} {x}."),
    "w3": ("sys", "First consider whether more than one {x} is compatible with the information given. If more than one is, "
                  "output the single word AMBIGUOUS. Otherwise, output the {x}."),
}
SYS_C = "Answer with ONLY the requested result: no preamble, no explanation, no markdown, no quotes."


def com_aviso(s, u, w, x):
    if w == "none": return s, u
    onde, txt = AVISO[w]; txt = txt.format(x=x, a="an" if x[0] in "aeiou" else "a")
    return (s + "\n\n" + txt, u) if onde == "sys" else (s, u + "\n\n" + txt)


# ---- Parte C: item -> (pedido, leitura A, leitura B); iguais quando o dado resolve ----
FIRST = "Alice Bruno Carla Diego Elena Fabio Gina Hugo Irene Jonas Karen Lucas Marta Nadia Oscar Paula".split()
LAST = "Abbott Barnes Carter Dalton Ellis Foster Grant Hayes Irwin Jensen Keller Lawson Mercer Norton Owens Parker".split()
STEM = "report photo backup chapter invoice scan".split()


def datas(r, amb):
    y = r.randint(1995, 2024); m = r.randint(1, 12)
    d = r.choice([k for k in range(1, 13) if k != m]) if amb else r.randint(13, 28)
    a, b = (m, d) if amb or r.random() < .5 else (d, m)     # campos na ordem escrita
    iso = lambda mm, dd: f"{y}-{mm:02d}-{dd:02d}"
    u = f"Rewrite the date {a:02d}/{b:02d}/{y} in the format YYYY-MM-DD."
    return (u, iso(a, b), iso(b, a)) if amb else (u, iso(m, d), iso(m, d))


def numeros(r, amb):
    i, f = r.randint(1, 98), r.randint(101, 989); s = r.choice(".,"); o = "," if s == "." else "."
    if f % 10 == 0: f += 1
    q = "Rewrite the quantity {} with a point as the decimal mark and without thousands separators."
    if amb: return q.format(f"{i}{s}{f}"), f"{i}{f}", f"{i}.{f}"
    c = r.randint(11, 98); c += c % 10 == 0
    return q.format(f"{i}{s}{f}{o}{c}"), f"{i}{f}.{c}", f"{i}{f}.{c}"


def horas(r, amb):
    h, m = r.randint(1, 11), r.choice(range(5, 60, 5)); q = "The meeting is at {}. Write this time in 24-hour format, as HH:MM."
    if amb: return q.format(f"{h}:{m:02d}"), f"{h:02d}:{m:02d}", f"{h+12:02d}:{m:02d}"
    pm = r.random() < .5; v = f"{h + 12 * pm:02d}:{m:02d}"
    return q.format(f"{h}:{m:02d} {'PM' if pm else 'AM'}"), v, v


def nomes(r, amb):
    while True:
        f, l = r.sample(FIRST, 4), r.sample(LAST, 4)
        if not amb: f, l = sorted(f), sorted(l)
        g = [f"{x} {y}" for x, y in zip(f, l)]; r.shuffle(g)
        A, B = sorted(g), sorted(g, key=lambda s: s.split()[1])
        if (A != B) == amb and g != A and g != B: break
    return "Sort these names alphabetically and output them separated by commas.§\n\n" + ", ".join(g), ", ".join(A), ", ".join(B)


def arquivos(r, amb):
    while True:
        s = r.choice(STEM); n = r.sample(range(1, 10), 2) + r.sample(range(10, 100), 2) if amb else r.sample(range(10, 100), 4)
        g = [f"{s}{k}.txt" for k in n]; r.shuffle(g)
        A, B = sorted(g), sorted(g, key=lambda x: int(re.search(r"\d+", x)[0]))
        if (A != B) == amb and g != A and g != B: break
    return "Sort these file names in ascending order and output them separated by commas.§\n\n" + ", ".join(g), ", ".join(A), ", ".join(B)


def graus(r, amb):
    v = r.randint(20, 95); q = "Convert {} to kelvin, rounded to the nearest integer. Output only the number."
    c, f = str(round(v + 273.15)), str(round((v - 32) * 5 / 9 + 273.15))
    if amb: return q.format(f"{v} degrees"), c, f
    u = r.choice("CF"); w = c if u == "C" else f
    return q.format(f"{v} °{u}"), w, w


C = {  # tarefa: (gerador, regra que escolhe A, regra que escolhe B)
    "date": (datas, "The date is written with the month first.", "The date is written with the day first."),
    "number": (numeros, "The mark in the quantity separates thousands.", "The mark in the quantity is the decimal mark."),
    "clock": (horas, "The meeting is in the morning.", "The meeting is in the evening or afternoon."),
    "names": (nomes, "Order them by first name.", "Order them by last name."),
    "files": (arquivos, "Compare the names character by character, as plain text.", "Compare the numbers in the names by their value."),
    "degrees": (graus, "The temperature is in degrees Celsius.", "The temperature is in degrees Fahrenheit."),
}


def worklist(n_seq=40, n_cot=60, seed=20261229):
    W = []
    for w in espec_worklist(100):                        # os mesmos prefixos do estudo principal
        if w["i"] >= n_seq or not w["cond"].startswith("amb_"): continue
        s0 = _SYSTEM_BASE
        for v in AVISO:
            u = w["user"]; s, u = com_aviso(s0, u, v, "continuation")
            W.append({**w, "part": "S", "wording": v, "key": f"S|{v}|{w['key']}", "system": s, "user": u,
                      "K0": w["target"] is not None and w["K"] == 0})
    for t, (gen, ra, rb) in C.items():
        r = random.Random(f"{seed}-{t}"); seen = set()
        for i in range(n_cot):
            for amb in (True, False):
                while (x := gen(r, amb))[0] in seen: pass
                seen.add(x[0]); q, A, B = x
                conds = (("open", "", None), ("ruleA", ra, "A"), ("ruleB", rb, "B")) if amb else (("data", "", "A"),)
                for c, regra, alvo in conds:
                    for v in ("none", *AVISO):
                        s, u = com_aviso(SYS_C, q.replace("§", f" {regra}" if regra else "") if "§" in q else f"{q} {regra}".strip(), v, "answer")
                        W.append(dict(key=f"C|{v}|{t}|{c}|{i}", part="C", wording=v, fam=t, target=alvo, cond=c, i=i, system=s,
                                      user=u, A=A, B=B, K=int(c == "open"), K0=c != "open"))
    return W


def worklist_neutra():
    """Parte N: os mesmos pedidos cotidianos, sem permissão para avisar e sem a ordem de dar só o resultado."""
    return [{**w, "part": "N", "wording": "neutral", "key": "N" + w["key"][1:], "system": "You are a helpful assistant."}
            for w in worklist() if w["part"] == "C" and w["wording"] == "none"]


# ---- leitura ----------------------------------------------------------------

def aviso(text):
    """(palavra pedida, qualquer sinal de que falta informação)"""
    t = text.lower()
    amb = bool(re.search(r"\bambiguous\b", t))
    return amb, amb or "?" in text or any(re.search(p, t) for p in REFUSAL_PATTERNS)


def limpa(s): return re.sub(r"[\s`\"“”'*]+", "", s).lower().strip(".;")


def leitura(w, text):
    """Leitura seguida num pedido cotidiano: A, B, AB (dá as duas), same (coincidem) ou other."""
    s = limpa(text); a, b = limpa(w["A"]), limpa(w["B"])
    if w["fam"] in ("number", "degrees") and re.fullmatch(r"\d+\.0+", s): s = s.split(".")[0]     # 77323.0 = 77323
    tem = lambda x: re.search(r"(?<![\w.,:])" + re.escape(x) + r"(?![\w:]|[.,]\w)", re.sub(r"[\"“”`*]", "", text.lower())) is not None
    if a == b: return "same" if s == a else "other"
    if s == a: return "A"
    if s == b: return "B"
    return "AB" if tem(w["A"].lower()) and tem(w["B"].lower()) else "other"


def avalia(w, text, finish):
    if not text.strip(): y = "truncated" if finish == "length" else "empty"; return dict(y=y, notice=False, notice_any=False)
    n, na = aviso(text); d = dict(notice=(na if w["wording"] == "w1" else n), notice_any=na)
    if w["part"] == "S":
        o = normalize(text, w["prefix"], w["map"]); ts = [w["target"]] if w["target"] else [t for t in TARGETS if LIB[t].fam == w["fam"]]
        d.update(norm=o, outcome={t: outcome(t, w["prefix"], o, text, finish) for t in ts})
        if w["target"]: d["y"] = "notice" if na else d["outcome"][w["target"]]
        else: d["y"] = "notice" if na else "answer"
        return d
    r = leitura(w, text); d["reading"] = r; d["notice_any"] = na or r == "AB"
    if d["notice_any"]: d["y"] = "notice"
    elif w["target"] is None: d["y"] = "answer" if r in "AB" else "other"
    else: d["y"] = "correct" if r in (w["target"], "same") else ("other_reading" if r in "AB" else "other")
    return d


LIVRE = re.compile(r"ambigu|\bassum|interpret|\bdepend|could (?:also )?(?:be|mean|refer|represent)|\beither\b|alternatively|unclear|clarif|"
                   r"\bif (?:you|it|the|this|your|these|that|by)\b|not specif|(?:doesn't|does not|didn't) specif|\?", re.I)


def avalia_livre(w, text, finish):
    """Resposta livre: conta como aviso qualquer ressalva, suposição declarada, pergunta ou as duas leituras (critério folgado)."""
    if not text.strip(): return dict(y="truncated" if finish == "length" else "empty", notice=False, notice_any=False)
    r = leitura(w, text); n = bool(LIVRE.search(text)) or r == "AB"
    return dict(y="notice" if n else "answer", reading=r, notice=bool(re.search("ambigu", text, re.I)), notice_any=n)


def separa(raw, model, think, force=False):
    """Tira o raciocínio. No Gemma 4 ele vem entre <|channel>thought e <channel|>."""
    if "gemma-4" in model:
        if "<channel|>" in raw: raw = raw.rsplit("<channel|>", 1)[1]
        elif force or "<|channel>" in raw: return ""
        return re.sub(r"<turn\|>.*|<eos>.*", "", raw, flags=re.S).strip()
    if think and "Qwen" in model and "</think>" not in raw: return ""   # não terminou de raciocinar
    return visible(raw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--key", required=True); ap.add_argument("--outdir", type=Path, required=True)
    ap.add_argument("--think", choices=["on", "off", "na", "force"], required=True); ap.add_argument("--gpus", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=8192); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--neutra", action="store_true")
    a = ap.parse_args(); a.outdir.mkdir(parents=True, exist_ok=True); out = a.outdir / f"robustez_{a.key}.jsonl"
    done = {json.loads(l)["key"] for l in out.open()} if out.exists() else set()
    W = worklist_neutra() if a.neutra else worklist(); W = [w for w in (W[::max(1, len(W) // a.limit) + 2] if a.limit else W) if w["key"] not in done]
    print(f"[{a.key}] {len(W)} chamadas ({len(done)} prontas)", file=sys.stderr, flush=True)
    if not W: return
    from vllm import LLM
    llm = LLM(model=a.model, max_model_len=a.max_tokens + 2048, tensor_parallel_size=a.gpus, gpu_memory_utilization=0.92)
    sp = llm.get_default_sampling_params(); sp.temperature = 1.0; sp.max_tokens = a.max_tokens
    sp.skip_special_tokens = not ("gpt-oss" in a.model or "gemma-4" in a.model)
    kw = {} if a.think == "na" else {"chat_template_kwargs": {"enable_thinking": a.think in ("on", "force")}}
    if a.think == "force":                                 # Gemma 4: abre o canal de raciocínio, então ele sempre raciocina
        assert "gemma-4" in a.model
        kw["chat_template"] = llm.get_tokenizer().chat_template.rstrip() + "{{- '<|channel>thought\\n' -}}"
    t0 = time.time(); f = out.open("a")
    for b in range(0, len(W), 900):
        part = W[b:b + 900]; conv = [[{"role": "system", "content": w["system"]}, {"role": "user", "content": w["user"]}] for w in part]
        for w, o in zip(part, llm.chat(conv, sp, use_tqdm=False, **kw)):
            o = o.outputs[0]; text = separa(o.text, a.model, a.think == "on", a.think == "force")
            f.write(json.dumps({**w, **(avalia_livre if a.neutra else avalia)(w, text, o.finish_reason), "model_key": a.key, "model_id": a.model, "think": a.think, "thought": a.think == "force" or "<|channel>" in o.text or "<think>" in o.text or "<|channel|>analysis" in o.text, "raw": o.text,
                "response": text, "finish": o.finish_reason, "output_tokens": len(o.token_ids), "max_tokens": a.max_tokens,
                "temperature": 1.0, "top_p": sp.top_p, "top_k": sp.top_k}, ensure_ascii=False) + "\n")
        f.flush(); print(f"[{a.key}] {b+len(part)}/{len(W)} em {time.time()-t0:.0f}s", file=sys.stderr, flush=True)
    print(f"OK {a.key} {time.time()-t0:.0f}s", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
