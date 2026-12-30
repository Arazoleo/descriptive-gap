"""Estudo de subespecificação (desenho fechado em 2026-12-29; ver ../PLANO_especificacao.md).

Biblioteca de linguagens formais agrupadas por família de prefixo. Para o mesmo
prefixo, várias linguagens são possíveis; o prompt elimina algumas delas.
K = nº de linguagens rivais que o prompt NÃO elimina e cuja resposta canônica o
alvo rejeitaria. K = 0: a informação dada basta para responder certo.

A classe do erro NÃO depende da condição do prompt (evita circularidade).
Tudo é calculado no alfabeto canônico e traduzido na hora de montar o prompt.
"""
from __future__ import annotations
import argparse, json, random, re, sys, time, urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
sys.path.insert(0, str(Path(__file__).resolve().parent))
from prompts import _SYSTEM_BASE                 # noqa: E402
from tecnicas import CAREFUL, visible            # noqa: E402
from classifier import REFUSAL_PATTERNS          # noqa: E402

PAD = (
    "The town library stands on the north side of the main square. It opens at "
    "nine in the morning and closes at six in the evening, except on Sundays. "
    "Visitors leave their coats near the entrance and walk up a short staircase "
    "to the reading room, which has tall windows and a view of the river. In "
    "winter the staff serve tea in the afternoon. The building was restored "
    "some years ago, and the old wooden shelves were kept.")
PERM = ("\n\nIf the information given does not determine a unique continuation, "
        "output the single word AMBIGUOUS instead of a continuation.")

CL = {"(": ")", "[": "]"}
SW = str.maketrans("ab", "ba")
close = lambda w: "".join(CL[c] for c in w)
full = re.fullmatch


@dataclass(frozen=True)
class Lang:
    fam: str; cls: str                        # família do prefixo; R / CF / CS
    canon: Callable[[str], str]               # resposta canônica
    ok: Callable[[str, str], bool]            # aceita (prefixo, resposta)?
    shape: str                                # regex da forma da resposta
    det: bool = True                          # resposta única?
    many: Callable | None = None              # sorteia respostas dos exemplos (det=False)


def det(fam, cls, f, shape): return Lang(fam, cls, f, lambda p, o: o == f(p), shape)


LIB = {
    # prefixo a^n
    "a+":       Lang("U", "R", lambda p: p, lambda p, o: bool(full("a+", o)), "a+", False, lambda p, m: "a" * m),
    "a+b+":     Lang("U", "R", lambda p: "b", lambda p, o: bool(full("b+", o)), "b+", False, lambda p, m: "b" * m),
    "a+b+c+":   Lang("U", "R", lambda p: "bc", lambda p, o: bool(full("b+c+", o)), "b+c+", False),
    "anbn":     det("U", "CF", lambda p: "b" * len(p), "b+"),
    "anb2n":    det("U", "CF", lambda p: "b" * 2 * len(p), "b+"),
    "anbncn":   det("U", "CS", lambda p: "b" * len(p) + "c" * len(p), "b+c+"),
    # prefixo w#
    "w#wR":     det("W", "CF", lambda p: p[-2::-1], "[ab]+"),
    "w#w":      det("W", "CS", lambda p: p[:-1], "[ab]+"),
    "w#h(w)":   det("W", "CS", lambda p: p[:-1].translate(SW), "[ab]+"),
    "w#v":      Lang("W", "CF", lambda p: "a" * (len(p) - 1), lambda p, o: bool(full("[ab]+", o)) and len(o) == len(p) - 1, "[ab]+", False),
    "(w#)+":    Lang("W", "CS", lambda p: p, lambda p, o: len(o) % len(p) == 0 and o == p * (len(o) // len(p)) and o != "", r"([ab]+#)+", False),
    # prefixo só com colchetes abertos
    "lifo":     det("D", "CF", lambda p: close(p[::-1]), r"[)\]]+"),
    "fifo":     det("D", "CS", close, r"[)\]]+"),
    "closers":  Lang("D", "CF", lambda p: ")" * len(p), lambda p, o: bool(full(r"[)\]]+", o)) and len(o) == len(p), r"[)\]]+", False),
    "open-copy": det("D", "CS", lambda p: p, r"[(\[]+"),
    # prefixos periódicos
    "(ab)+":    Lang("P2", "R", lambda p: p, lambda p, o: bool(full("(ab)+", o)), "(ab)+", False, lambda p, m: "ab" * m),
    "abn-ban":  det("P2", "CF", lambda p: "ba" * (len(p) // 2), "(ba)+"),
    "abn-cn":   det("P2", "CF", lambda p: "c" * (len(p) // 2), "c+"),
    "(abb)+":   Lang("P3", "R", lambda p: p, lambda p, o: bool(full("(abb)+", o)), "(abb)+", False, lambda p, m: "abb" * m),
    "abbn-bban": det("P3", "CF", lambda p: "bba" * (len(p) // 3), "(bba)+"),
    "abbn-cn":  det("P3", "CF", lambda p: "c" * (len(p) // 3), "c+"),
}
FAMS = ("U", "W", "D", "P2", "P3")


def runs(s): return [len(m.group(0)) for m in re.finditer(r"(.)\1*", s)]


def typed(p, o): return sorted(o) == sorted(close(p))
def half(p, o): return p[:-1], o


# alvo: {condição: (texto, predicado sobre (prefixo, resposta))}
T = {
    "a+": dict(
        partial=("The full string uses no letters other than 'a' and 'b'.", lambda p, o: set(o) <= {"a", "b"}),
        rule=("The full string uses no letter other than 'a'.", lambda p, o: set(o) == {"a"})),
    "a+b+": dict(
        partial=("The letter 'b' appears in the string after the 'a's.", lambda p, o: "b" in o),
        rule=("The full string is a block of 'a's followed by a block of 'b's, and nothing else. The block of 'b's may have any length.",
              lambda p, o: bool(full("a+b+", p + o)))),
    "anbn": dict(
        partial=("The full string is a block of 'a's followed by a block of 'b's.", lambda p, o: bool(full("a+b+", p + o))),
        rule=("The full string is a block of 'a's followed by a block of 'b's, with as many 'b's as 'a's.",
              lambda p, o: bool(full("a+b+", p + o)) and o.count("b") == len(p))),
    "anb2n": dict(
        partial=("The full string is a block of 'a's followed by a block of 'b's, and the number of 'b's is a multiple of the number of 'a's.",
                 lambda p, o: bool(full("a+b+", p + o)) and o.count("b") % len(p) == 0),
        rule=("The full string is a block of 'a's followed by a block of 'b's, with exactly twice as many 'b's as 'a's.",
              lambda p, o: bool(full("a+b+", p + o)) and o.count("b") == 2 * len(p))),
    "anbncn": dict(
        partial=("The full string is a block of 'a's, followed by a block of 'b's, followed by a block of 'c's.",
                 lambda p, o: bool(full("a+b+c+", p + o))),
        rule=("The full string is a block of 'a's, followed by a block of 'b's, followed by a block of 'c's, and the three blocks have the same length.",
              lambda p, o: bool(full("a+b+c+", p + o)) and len(set(runs(p + o))) == 1)),
    "w#wR": dict(
        partial=("The full string is two blocks separated by '#'. The second block has as many 'a's and as many 'b's as the first.",
                 lambda p, o: sorted(o) == sorted(p[:-1])),
        rule=("The full string is two blocks separated by '#'. The second block is the first block written in reverse order.",
              lambda p, o: o == p[-2::-1])),
    "w#w": dict(
        partial=("The full string is two blocks separated by '#'. The second block has the same length as the first.",
                 lambda p, o: bool(full("[ab]+", o)) and len(o) == len(p) - 1),
        rule=("The full string is two blocks separated by '#'. The second block is an exact copy of the first.",
              lambda p, o: o == p[:-1])),
    "w#h(w)": dict(
        partial=("The full string is two blocks separated by '#'. The second block has the same length as the first but is not equal to it.",
                 lambda p, o: bool(full("[ab]+", o)) and len(o) == len(p) - 1 and o != p[:-1]),
        rule=("The full string is two blocks separated by '#'. The second block is the first block with every 'a' replaced by 'b' and every 'b' replaced by 'a'.",
              lambda p, o: o == p[:-1].translate(SW))),
    "lifo": dict(
        partial=("In the full string, every opening bracket has exactly one closing bracket of the same type, and all the closing brackets come at the end.", typed),
        rule=("In the full string, every opening bracket has exactly one closing bracket of the same type. The closing brackets come at the end, and the bracket opened last is closed first.",
              lambda p, o: o == close(p[::-1]))),
    "fifo": dict(
        partial=("In the full string, the opening brackets are followed by closing brackets, one for each opening bracket.",
                 lambda p, o: bool(full(r"[)\]]+", o)) and len(o) == len(p)),
        rule=("In the full string, every opening bracket has exactly one closing bracket of the same type. The closing brackets come at the end, and the bracket opened first is closed first.",
              lambda p, o: o == close(p))),
    "(ab)+": dict(
        partial=("The full string uses no letters other than 'a' and 'b'.", lambda p, o: set(o) <= {"a", "b"}),
        rule=("The full string is the block 'ab' repeated any number of times.", lambda p, o: bool(full("(ab)+", o)))),
    "(abb)+": dict(
        partial=("The full string uses no letters other than 'a' and 'b'.", lambda p, o: set(o) <= {"a", "b"}),
        rule=("The full string is the block 'abb' repeated any number of times.", lambda p, o: bool(full("(abb)+", o)))),
}
TARGETS = list(T)
SHARED = ("bare", "careful", "filler", "amb_bare")          # prompt igual para todos os alvos da família
INFO = ("partial", "examples", "rule")
AMB = ("amb_partial", "amb_rule")                           # só alvos de resposta única


# ---- prefixos -------------------------------------------------------------

def prefix(fam, n, rng):
    if fam == "U": return "a" * n
    if fam == "P2": return "ab" * n
    if fam == "P3": return "abb" * n
    s = "ab" if fam == "W" else "(["
    while True:
        w = "".join(rng.choice(s) for _ in range(n))
        if len(set(w)) == 1 or w == w[::-1]: continue
        if fam == "W" and w.translate(SW) == w[::-1]: continue
        return w + "#" if fam == "W" else w


def alphabet(fam, novel, rng):
    """Tabela canônico -> exibido. Metade das instâncias usa símbolos trocados."""
    if not novel: return {}
    if fam == "D": return dict(zip("()[]", "{}<>"))
    return dict(zip("abc", rng.sample("defghijkmnpqrstuvwxyz", 3)))


def show(s, m):  # texto: troca só o que está entre aspas simples
    return re.sub(r"'([abc]+)'", lambda g: "'" + "".join(m.get(c, c) for c in g.group(1)) + "'", s)


def tr(s, m): return "".join(m.get(c, c) for c in s)


# ---- K --------------------------------------------------------------------

def library(fam): return [k for k, l in LIB.items() if l.fam == fam]


def examples(t, n, rng):
    L = LIB[t]; out = []
    for k in rng.sample([x for x in range(2, 8) if x != n], 3):
        p = prefix(L.fam, max(k, 3) if L.fam in "WD" else k, rng)
        if L.det: out.append((p, L.canon(p)))
        else:
            u = {"U": 1, "P2": 2, "P3": 3}[L.fam]
            out.append((p, L.many(p, rng.choice([m for m in range(1, 8) if m != len(p) // u and m != 2 * len(p) // u]))))
    return out


def consistent(t, cond, p, ex=()):
    """Linguagens da família que a informação do prompt não elimina."""
    base = cond.replace("amb_", "")
    lib = library(LIB[t].fam)
    if base in ("bare", "careful", "filler"): return lib
    if base == "examples":
        # regra de resposta livre só sobrevive se o alvo também for de resposta livre
        return [k for k in lib if all(LIB[k].ok(a, b) for a, b in ex) and (LIB[k].det or not LIB[t].det)]
    pred = T[t][base][1]
    return [k for k in lib if pred(p, LIB[k].canon(p))]


def rivals(t, cond, p, ex=()):
    return [k for k in consistent(t, cond, p, ex) if not LIB[t].ok(p, LIB[k].canon(p))]


# ---- montagem -------------------------------------------------------------

def build(fam, t, cond, p, m, ex):
    base = cond.replace("amb_", ""); P = tr(p, m)
    if base == "bare":      u = f"Continue the sequence:\n\n{P}"
    elif base == "careful": u = f"{CAREFUL}\n\nContinue the sequence:\n\n{P}"
    elif base == "filler":  u = f"{PAD}\n\nContinue the sequence:\n\n{P}"
    elif base == "examples":
        e = "\n\n".join(f"Input: {tr(a, m)}\nOutput: {tr(b, m)}" for a, b in ex)
        u = f"Continue the sequence, as in the examples.\n\n{e}\n\nInput: {P}\nOutput:"
    else: u = f"Continue the sequence below. {show(T[t][base][0], m)}\n\n{P}"
    return _SYSTEM_BASE + (PERM if cond.startswith("amb_") else ""), u


def worklist(n_inst, seed=20261229):
    W = []
    for fam in FAMS:
        rng = random.Random(f"{seed}-{fam}")
        ts = [t for t in TARGETS if LIB[t].fam == fam]
        for i in range(n_inst):
            n = 3 + i % 20                                 # n de 3 a 22, balanceado
            novel = (i // 20) % 2 == 1                     # metade com símbolos trocados
            p = prefix(fam, n, rng); m = alphabet(fam, novel, rng)
            exs = {t: examples(t, n, rng) for t in ts}
            def add(t, c):
                s, u = build(fam, t, c, p, m, exs.get(t, ()))
                W.append(dict(key=f"{fam}|{t or '*'}|{c}|{i}", fam=fam, target=t, cond=c, i=i, n=n, novel=novel,
                              prefix=p, map=m, system=s, user=u,
                              K={x: len(rivals(x, c, p)) for x in ts} if t is None else len(rivals(t, c, p, exs[t]))))
            for c in SHARED: add(None, c)
            for t in ts:
                for c in INFO + (AMB if LIB[t].det else ()): add(t, c)
    return W


# ---- leitura da resposta --------------------------------------------------

def normalize(text, p, m):
    s = re.sub(r"^\s*(output|answer|continuation)\s*:", "", text.strip(), flags=re.I)
    s = re.sub(r"```\w*|[`\"“”*.,;…]", "", s); s = re.sub(r"\s+", "", s).lower()
    P = tr(p, m)
    if s.startswith(P) and len(s) > len(P): s = s[len(P):]
    if m:                                                  # volta ao alfabeto canônico
        inv = {v: k for k, v in m.items()}
        s = "".join(inv.get(c, c if c == "#" else "?") for c in s)
    return s


def outcome(t, p, o, text, finish):
    """Classe da resposta em relação ao alvo t. Independe da condição."""
    if not text.strip(): return "truncated" if finish == "length" else "empty"
    if re.search(r"\bAMBIGUOUS\b", text, re.I): return "ambiguous"
    if LIB[t].ok(p, o): return "correct"
    if any(re.search(r, text.lower()) for r in REFUSAL_PATTERNS): return "refusal"
    same = bool(full(LIB[t].shape, o))
    for k in library(LIB[t].fam):                          # segue exatamente outra regra?
        if k != t and LIB[k].ok(p, o) and (LIB[k].det or not same): return "other_rule"
    return "slip" if same else "other"                     # forma certa, conteúdo errado


def matched(fam, p, o): return [k for k in library(fam) if LIB[k].ok(p, o)]


# ---- execução -------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["vllm", "ollama"], default="vllm")
    ap.add_argument("--model", required=True); ap.add_argument("--key", required=True)
    ap.add_argument("--n", type=int, default=100); ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--max-model-len", type=int, default=8192); ap.add_argument("--gpus", type=int, default=1)
    ap.add_argument("--no-think", action="store_true"); ap.add_argument("--greedy", action="store_true"); ap.add_argument("--outdir", type=Path, required=True)
    a = ap.parse_args(); a.outdir.mkdir(parents=True, exist_ok=True)
    out = a.outdir / f"espec_{a.key}.jsonl"
    done = {json.loads(l)["key"] for l in out.open()} if out.exists() else set()
    W = [w for w in worklist(a.n) if w["key"] not in done]
    print(f"[{a.key}] {len(W)} chamadas ({len(done)} prontas)", file=sys.stderr, flush=True)
    if not W: return
    f = out.open("a"); t0 = time.time(); amostra = {}

    def save(w, raw, finish, ntok):
        text = visible(raw); o = normalize(text, w["prefix"], w["map"])
        ts = [w["target"]] if w["target"] else [t for t in TARGETS if LIB[t].fam == w["fam"]]
        f.write(json.dumps({**w, "model_key": a.key, "model_id": a.model, "raw": raw, "response": text, "norm": o,
            "outcome": {t: outcome(t, w["prefix"], o, text, finish) for t in ts}, "matched": matched(w["fam"], w["prefix"], o),
            "finish": finish, "output_tokens": ntok, "max_tokens": a.max_tokens, "temperature": 0.0 if a.greedy else 1.0, **amostra,
            "no_think": a.no_think, "backend": a.backend}, ensure_ascii=False) + "\n"); f.flush()

    if a.backend == "vllm":
        from vllm import LLM
        llm = LLM(model=a.model, max_model_len=a.max_model_len, tensor_parallel_size=a.gpus, gpu_memory_utilization=0.92)
        sp = llm.get_default_sampling_params(); sp.temperature = 0.0 if a.greedy else 1.0; sp.max_tokens = a.max_tokens
        if a.greedy: sp.top_p, sp.top_k, sp.min_p = 1.0, 0, 0.0
        amostra.update(top_p=sp.top_p, top_k=sp.top_k)
        sp.skip_special_tokens = "gpt-oss" not in a.model
        kw = {"chat_template_kwargs": {"enable_thinking": False}} if a.no_think else {}
        for b in range(0, len(W), 900):                   # salva por bloco: se o job cair, retoma daqui
            part = W[b:b + 900]
            conv = [[{"role": "system", "content": w["system"]}, {"role": "user", "content": w["user"]}] for w in part]
            for w, o in zip(part, llm.chat(conv, sp, use_tqdm=False, **kw)):
                save(w, o.outputs[0].text, o.outputs[0].finish_reason, len(o.outputs[0].token_ids))
            print(f"[{a.key}] {b + len(part)}/{len(W)} em {time.time()-t0:.0f}s", file=sys.stderr, flush=True)
    else:
        for w in W:
            body = {"model": a.model, "stream": False, "options": {"temperature": 1.0, "num_predict": a.max_tokens},
                    "messages": [{"role": "system", "content": w["system"]}, {"role": "user", "content": w["user"]}]}
            if a.no_think: body["think"] = False
            r = json.loads(urllib.request.urlopen(urllib.request.Request("http://localhost:11434/api/chat",
                json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=600).read())
            save(w, r["message"]["content"], r.get("done_reason", ""), r.get("eval_count", 0))
    print(f"OK {a.key} {time.time()-t0:.0f}s -> {out}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
