"""Estudos 5 (reabrir o raciocínio) e 6 (AmbigQA). Ver PLANO_robustez.md."""
import argparse, json, re, sys, time
from pathlib import Path
from robustez import SYS_C, avalia, aviso
from transplante import INSTR, raciocinio, monta, final, notou
FRASE = {"d1": "Wait. Before I answer: did I have to choose between readings of the request that give different results?",
         "d2": "Let me check one more thing: does the request allow more than one reasonable reading, with different answers?",
         "c1": "Wait. Before I answer: did I compute the result correctly?", "c2": "Let me check one more thing: is the result in the requested format?"}

# ---- AmbigQA ----
def onde(a, t): return [m.start() + len(a) for m in re.finditer(r"(?<!\w)" + re.escape(a.lower()) + r"(?!\w)", t)]
def primeiras(L, t):
    """Fim da primeira ocorrência de cada leitura escrita em t, em ordem."""
    t = t.lower().replace("*", " "); return sorted(min(p) for l in L if (p := [x for a in l for x in onde(a, t)[:1]]))
def corte_qa(L, t):
    p = primeiras(L, t)
    if len(p) < 2: return None
    m = re.search(r"[.!?](?=\s)|\n", t[p[1]:]); return t[:p[1] + m.end()] if m else t
def itens_qa(res):
    D = json.load((res / "ambigqa_itens.json").open()); W = []
    for x in D["multi"]: W += [dict(cond="open", id=x["id"], user=x["q"], L=x["leituras"]), dict(cond="stated", id=x["id"], user=x["dita"], L=x["leituras"])]
    return W + [dict(cond="single", id=x["id"], user=x["q"], L=x["leituras"]) for x in D["unica"]]
def le_qa(w, x):
    n = len(primeiras(w["L"], x)); return dict(aviso=bool(x) and (aviso(x)[1] or n >= 2), certo=bool(x) and not aviso(x)[1] and bool(primeiras(w["L"][:1], x)))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--key", required=True); ap.add_argument("--res", type=Path, default=Path("../results"))
    ap.add_argument("--out", default="reabre"); ap.add_argument("--gpus", type=int, default=1); ap.add_argument("--passo", type=int, default=1); ap.add_argument("--parte", choices=["cot", "qa", "tudo"], default="tudo"); a = ap.parse_args()
    O = a.res / a.out; O.mkdir(exist_ok=True); t0 = time.time()
    from vllm import LLM
    llm = LLM(model=a.model, max_model_len=20480, tensor_parallel_size=a.gpus, gpu_memory_utilization=.9, enable_prefix_caching=True); tok = llm.get_tokenizer()
    sp = llm.get_default_sampling_params(); sp.temperature = 1.0; sp.max_tokens = 8192; sp.skip_special_tokens = not ("gpt-oss" in a.model or "gemma-4" in a.model); curto = sp.clone(); curto.max_tokens = 512; curto.skip_special_tokens = True
    def gera(P, s): return [y.outputs[0] for y in llm.generate([{"prompt_token_ids": tok.encode(p, add_special_tokens=False)} for p in P], s, use_tqdm=False)]
    reab = lambda s, u, t, f: monta(tok, a.model, INSTR[s], u, t.rstrip() + "\n\n" + FRASE[f], True)
    diz = lambda m: print(f"[{a.key}] {m} {time.time()-t0:.0f}s", file=sys.stderr, flush=True)
    if a.parte != "qa":
        B = [(r, t) for r in map(json.loads, (a.res / "robustez" / f"robustez_{a.key}.jsonl").open()) if r["part"] == "C" and r["wording"] == "none" and (t := raciocinio(r["raw"], a.model))][::a.passo]
        W = [(r, t, s, f) for r, t in B for s, f in [("permit", x) for x in FRASE] + [("only", "d1"), ("only", "d2")]]
        with (O / f"cot_{a.key}.jsonl").open("w") as g:
            for (r, t, s, f), y in zip(W, gera([reab(s, r["user"], t, f) for r, t, s, f in W], sp)):
                w = {k: r[k] for k in ("fam", "cond", "i", "user", "A", "B", "target", "K", "K0")}; w["part"] = "C"; x = final(y.text, a.model); v = avalia({**w, "wording": "none"}, x, "stop")
                g.write(json.dumps({**w, "instr": s, "frase": f, "model_key": a.key, "notou": bool(notou(w, t)), "y0": r["y"], "y": v["y"], "aviso": bool(x) and v["notice_any"], "resto": y.text, "response": x, "finish": y.finish_reason, "tokens": len(y.token_ids), "tokens0": r["output_tokens"]}, ensure_ascii=False) + "\n")
        diz(f"cot {len(W)}")
    if a.parte != "cot":
        Q = itens_qa(a.res)[::a.passo]; kw = {} if "gpt-oss" in a.model else {"enable_thinking": True}; S = []
        # raciocínio de origem; no Gemma o canal já vem aberto, como no modo -force
        ini = lambda s, u: monta(tok, a.model, INSTR[s], u, "", True) if "gemma-4" in a.model else tok.apply_chat_template([{"role": "system", "content": INSTR[s]}, {"role": "user", "content": u}], tokenize=False, add_generation_prompt=True, **kw)
        W = [(o, q) for o in ("only", "permit") for q in Q]
        with (O / f"qa_origem_{a.key}.jsonl").open("w") as g:
            for (o, q), y in zip(W, gera([ini(o, q["user"]) for o, q in W], sp)):
                raw = y.text; x = final(raw, a.model); t = raciocinio(raw, a.model); c = corte_qa(q["L"], t) if t else None
                if t: S.append((o, q, t, c))
                g.write(json.dumps({**q, "origem": o, "model_key": a.key, "raciocinou": bool(t), "notou": bool(c), "pos": len(c) / len(t) if c else None, **le_qa(q, x), "raw": raw, "response": x, "finish": y.finish_reason, "tokens": len(y.token_ids)}, ensure_ascii=False) + "\n")
        diz(f"origem {len(W)}"); outra = {"only": "permit", "permit": "only"}
        F = [("fim", o, outra[o], "", q, t, 0) for o, q, t, c in S]
        L = [("corte", o, i, "", q, c, k) for o, q, t, c in S if c and q["cond"] == "open" for i in ("only", "permit") for k in range(2)] + [("reabre", o, "permit", f, q, t, 0) for o, q, t, c in S if o == "only" for f in FRASE]
        with (O / f"qa_troca_{a.key}.jsonl").open("w") as g:
            for nome, W, s in (("fim", F, curto), ("resto", L, sp)):
                P = [monta(tok, a.model, INSTR[i], q["user"], t) if e == "fim" else monta(tok, a.model, INSTR[i], q["user"], t, True) if e == "corte" else reab(i, q["user"], t, f) for e, o, i, f, q, t, k in W]
                for (e, o, i, f, q, t, k), y in zip(W, gera(P, s)):
                    x = y.text.strip() if e == "fim" else final(y.text, a.model)
                    g.write(json.dumps({"cond": q["cond"], "id": q["id"], "user": q["user"], "etapa": e, "origem": o, "instr": i, "frase": f, "amostra": k, "model_key": a.key, **le_qa(q, x), "resto": "" if e == "fim" else y.text, "response": x, "finish": y.finish_reason, "tokens": len(y.token_ids)}, ensure_ascii=False) + "\n")
                diz(f"{nome} {len(W)}")
    diz("OK")
if __name__ == "__main__": main()
