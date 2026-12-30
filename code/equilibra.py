"""Controle pedido na revisão (30/12/2026): 4 amostras novas DEPOIS do raciocínio, nos mesmos rastros e itens do ponto de notar (corte_*.jsonl)."""
import argparse, json, sys, time
from pathlib import Path
from robustez import avalia
from transplante import INSTR, ORIG, corte, monta, raciocinio
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--key", required=True); ap.add_argument("--res", type=Path, default=Path("../results")); ap.add_argument("--gpus", type=int, default=1); a = ap.parse_args()
    W = []
    for o in ("only", "permit"):
        pasta, wd = ORIG[o]
        for r in map(json.loads, (a.res / pasta / f"robustez_{a.key}.jsonl").open()):
            if r["part"] != "C" or r["wording"] != wd or r["cond"] != "open": continue
            t = raciocinio(r["raw"], a.model)
            if t and corte(r, t): W += [(o, i, k, r, t) for i in ("only", "permit") for k in range(4)]
    alvo = {(x["origem"], x["user"]) for x in map(json.loads, (a.res / "transplante" / f"corte_{a.key}.jsonl").open())}
    assert {(o, r["user"]) for o, _, _, r, _ in W} == alvo, "itens diferentes do corte"
    from vllm import LLM; t0 = time.time(); SEED = 20261230
    llm = LLM(model=a.model, max_model_len=12288, tensor_parallel_size=a.gpus, gpu_memory_utilization=.9, enable_prefix_caching=True, seed=SEED); tok = llm.get_tokenizer()
    sp = llm.get_default_sampling_params(); sp.temperature = 1.0; sp.max_tokens = 512; sp.skip_special_tokens = True
    P = [{"prompt_token_ids": tok.encode(monta(tok, a.model, INSTR[i], r["user"], t), add_special_tokens=False)} for o, i, k, r, t in W]
    d = a.res / "equilibra"; d.mkdir(exist_ok=True)
    with (d / f"fim4_{a.key}.jsonl").open("w") as f:
        for (o, i, k, r, t), y in zip(W, llm.generate(P, sp, use_tqdm=False)):
            x = y.outputs[0].text.strip(); w = {q: r[q] for q in ("fam", "cond", "i", "user", "A", "B", "target", "K", "K0")}; w["part"] = "C"
            f.write(json.dumps({**w, "origem": o, "instr": i, "amostra": k, "model_key": a.key, "seed": SEED, "response": x, "finish": y.outputs[0].finish_reason,
                                "aviso": bool(avalia({**w, "wording": "w0" if i == "permit" else "none"}, x, "stop")["notice_any"])}, ensure_ascii=False) + "\n")
    print(f"OK equilibra {a.key} {len(W)} {time.time()-t0:.0f}s", file=sys.stderr, flush=True)
if __name__ == "__main__": main()
