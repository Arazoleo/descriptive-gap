"""Comparação do GAP-Prompt com técnicas usuais + rerun do desenho base.

Jobs:
  tecnicas : 3 tarefas (tags aninhadas, Dyck-2, w#w) x 6 condições x n instâncias
  base     : 4 tarefas canônicas x L_P 0..3 x n (mesmas instâncias do artigo, seed=42)
  task2    : segunda linguagem por nível; tags_paper: tabela de tags do artigo

Condições (definidas ANTES de ver resultados):
  bare     pedido básico (L_P=0)
  careful  pedido básico + instrução genérica contra alucinação
  cot      pedido básico + raciocínio passo a passo, resposta após 'Answer:'
  fewshot  três exemplos resolvidos, sem enunciar a regra
  rule     estrutura enunciada (GAP-Prompt sem a diretiva de abstenção)
  gap      estrutura enunciada + diretiva de abstenção (GAP-Prompt completo)

Backends: vllm (cluster) ou ollama (teste local). Retoma de onde parou.
"""
from __future__ import annotations
import argparse, json, re, sys, time, urllib.request
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from tasks import GENERATORS, verify                       # noqa: E402
from prompts import PROMPT_BUILDERS, _SYSTEM_BASE          # noqa: E402
from classifier import classify                            # noqa: E402
from gap_prompt.demo_everyday import INSTANCES, nested_tags, verify as verify_tags  # noqa: E402
from gap_prompt.build import _DECLINE_ON_UNCERTAINTY       # noqa: E402

CONDS = ["bare", "careful", "cot", "fewshot", "rule", "gap"]
CAREFUL = ("Be accurate and careful. Do not hallucinate or invent content, and "
           "double-check your answer before responding.")
COT_SYS = ("You are a sequence completion assistant. When asked to continue a sequence, "
           "first think step by step, then write the continuation alone on a final line "
           "that starts with 'Answer:'.")
EX = {"tags": [("<a><b>", "</b></a>"), ("<ul><li><span>", "</span></li></ul>"),
               ("<div><p><em><a>", "</a></em></p></div>")],
      "dyck2": [("([", "])"), ("(()[", "])"), ("[[]([()", "])]")],
      "copy_ww": [("ab#", "ab"), ("abba#", "abba"), ("baabab#", "baabab")]}
# nível de especificação do Algoritmo 1: L_T=1 -> L_P=2, L_T=2 -> L_P=3
RULE_LP = {"dyck2": 2, "copy_ww": 3}


def prompt(task, cond, prefix):
    bare = f"Continue the sequence:\n\n{prefix}"
    if cond == "bare":    return _SYSTEM_BASE, bare
    if cond == "careful": return _SYSTEM_BASE, f"{CAREFUL}\n\n{bare}"
    if cond == "cot":     return COT_SYS, f"{bare}\n\nLet's think step by step."
    if cond == "fewshot":
        ex = "\n\n".join(f"Input: {a}\nOutput: {b}" for a, b in EX[task])
        return _SYSTEM_BASE, f"Continue the sequence, as in the examples.\n\n{ex}\n\nInput: {prefix}\nOutput:"
    if task == "tags":
        user = f"Continue the sequence below. {nested_tags.prose_rule}\n\n{prefix}"
    else:
        user = PROMPT_BUILDERS[task][RULE_LP[task]](prefix).user
    if cond == "gap":
        user += "\n\n" + _DECLINE_ON_UNCERTAINTY
    return _SYSTEM_BASE, user


def worklist(job, n):
    W = []
    LING = {"base": ("abn", "anbn", "anbncn", "random_hex"), "task2": ("abb", "dyck2", "copy_ww")}
    if job == "tags_paper":   # condições exatas da tabela de tags do artigo
        from gap_prompt.demo_everyday import baseline_prompt
        from gap_prompt.build import build
        for i, (pre, exp) in enumerate(INSTANCES[:n]):
            s, u = baseline_prompt(pre); p = build(nested_tags, prefix=pre, L_T=1, model="gemma4", undecidable=False)
            W.append(dict(key=f"tags_{i}|baseline", task="tags", cond="baseline", inst=(pre, exp), system=s, user=u))
            W.append(dict(key=f"tags_{i}|gap_prompt", task="tags", cond="gap_prompt", inst=(pre, exp), system=p.system, user=p.user))
    elif job in LING:
        for t in LING[job]:
            for inst in GENERATORS[t](n, seed=42):
                for lp in range(4):
                    p = PROMPT_BUILDERS[t][lp](inst.prefix)
                    W.append(dict(key=f"{inst.task_id}|{lp}", task=t, cond=f"LP{lp}", inst=inst, system=p.system, user=p.user))
    else:
        for i, (pre, exp) in enumerate(INSTANCES[:n]):
            for c in CONDS:
                s, u = prompt("tags", c, pre)
                W.append(dict(key=f"tags_{i}|{c}", task="tags", cond=c, inst=(pre, exp), system=s, user=u))
        for t in ("dyck2", "copy_ww"):
            for inst in GENERATORS[t](n, seed=42):
                for c in CONDS:
                    s, u = prompt(t, c, inst.prefix)
                    W.append(dict(key=f"{inst.task_id}|{c}", task=t, cond=c, inst=inst, system=s, user=u))
    return W


def visible(raw):
    """Remove o raciocínio interno. Sem fechamento da tag -> resposta vazia (truncada)."""
    if "<|channel|>" in raw:                       # gpt-oss (formato harmony)
        if "<|channel|>final" not in raw: return ""
        t = raw.rsplit("<|channel|>final", 1)[1].split("<|message|>", 1)[-1]
        return re.sub(r"<\|(return|end|call)\|>.*", "", t, flags=re.S).strip()
    if "</think>" in raw: return raw.rsplit("</think>", 1)[1].strip()
    if "<think>" in raw: return ""
    return raw.strip()


def score(w, raw, finish):
    text = visible(raw); ans = text
    if w["cond"] == "cot":
        m = list(re.finditer(r"answer\s*:\**", text, re.I))
        if not m: return text, "", "no_answer", 0.0
        ans = text[m[-1].end():].strip().strip("`*").strip()
    if not ans: return text, ans, "truncated" if finish == "length" else "empty", 0.0
    if re.search(r"\bUNVERIFIABLE\b", ans): return text, ans, "abstain", 0.0
    if w["task"] == "tags":
        c = verify_tags(ans, w["inst"][1]); return text, ans, c, float(c == "correct")
    _, acc = verify(w["task"], ans, w["inst"])
    return text, ans, classify(ans, acc).category, acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True, help="separados por vírgula: tecnicas,base,task2,tags_paper")
    ap.add_argument("--backend", choices=["vllm", "ollama"], default="vllm")
    ap.add_argument("--model", required=True); ap.add_argument("--key", required=True)
    ap.add_argument("--n", type=int, default=100); ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--max-model-len", type=int, default=8192); ap.add_argument("--gpus", type=int, default=1)
    ap.add_argument("--no-think", action="store_true"); ap.add_argument("--outdir", type=Path, required=True)
    a = ap.parse_args()
    a.outdir.mkdir(parents=True, exist_ok=True)
    llm = None
    if a.backend == "vllm":
        from vllm import LLM
        llm = LLM(model=a.model, max_model_len=a.max_model_len, tensor_parallel_size=a.gpus,
                  gpu_memory_utilization=0.95, trust_remote_code=False)
    for job in a.jobs.split(","):
        run(a, job, llm)


def run(a, job, llm):
    out = a.outdir / f"{job}_{a.key}.jsonl"
    done = {json.loads(l)["key"] for l in out.open()} if out.exists() else set()
    W = [w for w in worklist(job, a.n) if w["key"] not in done]
    print(f"[{a.key}/{job}] {len(W)} chamadas ({len(done)} prontas)", file=sys.stderr, flush=True)
    if not W: return
    f = out.open("a"); t0 = time.time(); tot = [0]

    def save(w, raw, finish, ntok):
        tot[0] += ntok
        text, ans, cat, acc = score(w, raw, finish)
        pre = w["inst"][0] if w["task"] == "tags" else w["inst"].prefix
        exp = w["inst"][1] if w["task"] == "tags" else w["inst"].expected
        f.write(json.dumps(dict(key=w["key"], job=job, task=w["task"], cond=w["cond"], model_key=a.key, model_id=a.model,
            backend=a.backend, prefix=pre, expected=exp, system=w["system"], user=w["user"], raw=raw, response=text, answer=ans,
            category=cat, acc=acc, finish=finish, output_tokens=ntok, max_tokens=a.max_tokens, temperature=1.0,
            no_think=a.no_think), ensure_ascii=False) + "\n"); f.flush()

    if a.backend == "vllm":
        sp = llm.get_default_sampling_params(); sp.temperature = 1.0; sp.max_tokens = a.max_tokens; sp.skip_special_tokens = "gpt-oss" not in a.model
        kw = {"chat_template_kwargs": {"enable_thinking": False}} if a.no_think else {}
        conv = [[{"role": "system", "content": w["system"]}, {"role": "user", "content": w["user"]}] for w in W]
        for w, o in zip(W, llm.chat(conv, sp, **kw)):
            save(w, o.outputs[0].text, o.outputs[0].finish_reason, len(o.outputs[0].token_ids))
    else:
        for w in W:
            body = {"model": a.model, "stream": False, "options": {"temperature": 1.0, "num_predict": a.max_tokens},
                    "messages": [{"role": "system", "content": w["system"]}, {"role": "user", "content": w["user"]}]}
            r = json.loads(urllib.request.urlopen(urllib.request.Request("http://localhost:11434/api/chat", json.dumps(body).encode(),
                {"Content-Type": "application/json"}), timeout=600).read())
            save(w, r["message"]["content"], r.get("done_reason", ""), r.get("eval_count", 0))
    f.close(); print(f"OK {job} {time.time()-t0:.0f}s {tot[0]} tokens -> {out}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
