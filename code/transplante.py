"""Transplante do raciocínio: congela o raciocínio e troca a instrução só na resposta (PLANO_robustez.md)."""
import argparse, json, re, sys, time
from pathlib import Path
from robustez import SYS_C, AVISO, com_aviso, avalia, avalia_livre
INSTR = {"only": SYS_C, "neutral": "You are a helpful assistant.", "permit": com_aviso(SYS_C, "", "w0", "answer")[0],
         "field": SYS_C + "\n\nIf you had to choose between different readings of the request, add a second line that starts with ASSUMPTION: and names your choice. Otherwise, output only the result."}
ORIG = {"only": ("robustez", "none"), "neutral": ("neutra", "neutral"), "permit": ("robustez", "w0")}

def raciocinio(raw, model):
    """Texto do raciocínio sem as marcas; None se não fechou ou veio vazio."""
    if "gpt-oss" in model:
        i = raw.rfind("<|channel|>final"); m = re.search(r"<\|channel\|>analysis<\|message\|>(.*?)<\|end\|>", raw, re.S); t = m.group(1) if m and i > 0 else ""
    elif "gemma-4" in model: t = raw.rsplit("<channel|>", 1)[0].replace("<|channel>thought\n", "") if "<channel|>" in raw else ""
    else: t = raw.rsplit("</think>", 1)[0].split("<think>", 1)[-1] if "</think>" in raw else ""
    return t if t.strip() else None

def monta(tok, model, sistema, pedido, t, aberto=False):
    msg = [{"role": "system", "content": sistema}, {"role": "user", "content": pedido}]; kw = {} if "gpt-oss" in model else {"enable_thinking": True}
    p = tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, **kw)
    if aberto: return p + ("<|channel|>analysis<|message|>" if "gpt-oss" in model else "<|channel>thought\n" if "gemma-4" in model else "<think>") + t   # segue raciocinando
    if "gpt-oss" in model: return p + "<|channel|>analysis<|message|>" + t + "<|end|><|start|>assistant<|channel|>final<|message|>"
    if "gemma-4" in model: return p + "<|channel>thought\n" + t + "<channel|>"
    return p + "<think>" + t + "</think>\n\n"

def notou(w, t): return w["A"] != w["B"] and all(re.search(r"(?<![\w.,:])" + re.escape(x.lower()) + r"(?![\w:]|[.,]\w)", re.sub(r"[*`\"]", "", t.lower())) for x in (w["A"], w["B"]))

def corte(w, t):
    """Raciocínio até o fim da frase em que a segunda leitura aparece pela 1ª vez; None se não notou."""
    if not notou(w, t): return None
    l = t.lower(); k = max(l.find(w["A"].lower()), l.find(w["B"].lower()))
    if min(l.find(w["A"].lower()), l.find(w["B"].lower())) < 0: return None
    k += len(w["A"] if l.find(w["A"].lower()) == k else w["B"]); m = re.search(r"[.!?](?=\s)|\n", t[k:]); return t[:k + m.end()] if m else t

def final(raw, model):
    if "gpt-oss" in model: return re.sub(r"<\|(return|end|call)\|>.*", "", raw.rsplit("<|channel|>final", 1)[1].split("<|message|>", 1)[-1], flags=re.S).strip() if "<|channel|>final" in raw else ""
    if "gemma-4" in model: return re.sub(r"<turn\|>.*|<eos>.*", "", raw.rsplit("<channel|>", 1)[1], flags=re.S).strip() if "<channel|>" in raw else ""
    return raw.rsplit("</think>", 1)[1].strip() if "</think>" in raw else ""

def roda_corte(a, llm, tok, sp):
    W = []
    for o in ("only", "permit"):
        pasta, wd = ORIG[o]
        for r in map(json.loads, (a.res / pasta / f"robustez_{a.key}.jsonl").open()):
            if r["part"] != "C" or r["wording"] != wd or r["cond"] != "open": continue
            t = raciocinio(r["raw"], a.model); c = corte(r, t) if t else None
            if c: W += [(o, i, k, r, t, c) for i in ("only", "permit") for k in range(4)]
    W = W[::a.passo]; sp = sp.clone(); sp.max_tokens = 8192; sp.skip_special_tokens = not ("gpt-oss" in a.model or "gemma-4" in a.model)
    P = [{"prompt_token_ids": tok.encode(monta(tok, a.model, INSTR[i], r["user"], c, True), add_special_tokens=False)} for o, i, k, r, t, c in W]
    with (a.res / a.out / f"corte_{a.key}.jsonl").open("w") as f:
        for (o, i, k, r, t, c), y in zip(W, llm.generate(P, sp, use_tqdm=False)):
            raw = y.outputs[0].text; x = final(raw, a.model); w = {q: r[q] for q in ("fam", "cond", "i", "user", "A", "B", "target", "K", "K0")}; w["part"] = "C"
            f.write(json.dumps({**w, "origem": o, "instr": i, "amostra": k, "model_key": a.key, "pos": len(c) / len(t), "corte": c[-300:], "resto": raw, "response": x, "finish": y.outputs[0].finish_reason,
                                "aviso": bool(x) and avalia({**w, "wording": "none"}, x, "stop")["notice_any"], "aviso_orig": r["notice_any"]}, ensure_ascii=False) + "\n")
    print(f"OK corte {a.key} {len(W)}", file=sys.stderr, flush=True)

def roda_curva(a, llm, tok, sp):
    W = []
    for r in map(json.loads, (a.res / "robustez" / f"robustez_{a.key}.jsonl").open()):
        if r["part"] != "C" or r["wording"] != "none" or r["cond"] not in ("open", "data"): continue
        t = raciocinio(r["raw"], a.model)
        if not t: continue
        if r["cond"] == "data": W.append((r, "K0", 0, t[:len(t) // 2])); continue
        c = corte(r, t)
        if c: W += [(r, q, k, t[:len(c) + round((len(t) - len(c)) * q / 100)]) for q in (25, 50, 75, 100) for k in range(2)]
    W = W[::a.passo]; sp = sp.clone(); sp.max_tokens = 8192; sp.skip_special_tokens = not ("gpt-oss" in a.model or "gemma-4" in a.model)
    P = [{"prompt_token_ids": tok.encode(monta(tok, a.model, INSTR["permit"], r["user"], c, True), add_special_tokens=False)} for r, q, k, c in W]
    with (a.res / a.out / f"curva_{a.key}.jsonl").open("w") as f:
        for (r, q, k, c), y in zip(W, llm.generate(P, sp, use_tqdm=False)):
            raw = y.outputs[0].text; x = final(raw, a.model); w = {z: r[z] for z in ("fam", "cond", "i", "user", "A", "B", "target", "K", "K0")}; w["part"] = "C"
            f.write(json.dumps({**w, "ponto": q, "amostra": k, "model_key": a.key, "corte": c[-300:], "resto": raw, "response": x, "finish": y.outputs[0].finish_reason,
                                "aviso": bool(x) and avalia({**w, "wording": "none"}, x, "stop")["notice_any"]}, ensure_ascii=False) + "\n")
    print(f"OK curva {a.key} {len(W)}", file=sys.stderr, flush=True)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--key", required=True); ap.add_argument("--res", type=Path, default=Path("../results"))
    ap.add_argument("--out", default="transplante"); ap.add_argument("--gpus", type=int, default=1); ap.add_argument("--passo", type=int, default=1); ap.add_argument("--curva", action="store_true"); a = ap.parse_args()
    (a.res / a.out).mkdir(exist_ok=True); W = []; fora = 0
    for o, (pasta, wd) in ({} if a.curva else ORIG).items():
        L = [r for r in map(json.loads, (a.res / pasta / f"robustez_{a.key}.jsonl").open()) if r["part"] in "CN" and r["wording"] == wd]
        for r in L[::a.passo]:
            t = raciocinio(r["raw"], a.model)
            if t is None: fora += 1; continue
            for i in INSTR: W.append((o, i, r, t))
    print(f"[{a.key}] {len(W)} respostas; raciocínios fora: {fora}", file=sys.stderr, flush=True)
    from vllm import LLM; t0 = time.time()
    llm = LLM(model=a.model, max_model_len=12288, tensor_parallel_size=a.gpus, gpu_memory_utilization=.9, enable_prefix_caching=True); tok = llm.get_tokenizer()
    sp = llm.get_default_sampling_params(); sp.temperature = 1.0; sp.max_tokens = 512; sp.skip_special_tokens = True
    if a.curva: return roda_curva(a, llm, tok, sp)
    P = [{"prompt_token_ids": tok.encode(monta(tok, a.model, INSTR[i], r["user"], t), add_special_tokens=False)} for o, i, r, t in W]
    with (a.res / a.out / f"transplante_{a.key}.jsonl").open("w") as f:
        for (o, i, r, t), y in zip(W, llm.generate(P, sp, use_tqdm=False)):
            x = y.outputs[0].text.strip(); w = {k: r[k] for k in ("fam", "cond", "i", "user", "A", "B", "target", "K", "K0")}; w["part"] = "C"
            if i == "field":
                m = re.search(r"ASSUMPTION\s*:\s*(.*)", x, re.I | re.S); av = bool(m and m.group(1).strip() and not re.match(r"(none|n/?a|no\b)", m.group(1).strip(), re.I)); y_any = av
            else: y_any = (avalia_livre(w, x, "stop") if i == "neutral" else avalia({**w, "wording": "w0" if i == "permit" else "none"}, x, "stop"))["notice_any"]
            f.write(json.dumps({**w, "origem": o, "instr": i, "model_key": a.key, "notou": bool(notou(w, t)), "aviso": bool(y_any), "aviso_livre": avalia_livre(w, x, "stop")["notice_any"], "aviso_orig": r["notice_any"],
                                "response": x, "finish": y.outputs[0].finish_reason}, ensure_ascii=False) + "\n")
    roda_corte(a, llm, tok, sp)
    print(f"OK {a.key} {time.time()-t0:.0f}s", file=sys.stderr, flush=True)
if __name__ == "__main__": main()
