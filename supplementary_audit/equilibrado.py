"""4 amostras novas depois do raciocínio x 4 no ponto de notar; mesmos rastros; bootstrap por item dentro da tarefa."""
from sensib import *
def run(k):
    D=defaultdict(lambda:defaultdict(list)); cort=0
    for g,p in (("fim",R/f"equilibra/fim4_{k}.jsonl"),("ponto",R/f"transplante/corte_{k}.jsonl")):
        for r in L(p): D[g,r["origem"],r["instr"]][r["fam"],r["i"],r["user"]].append(bool(r["aviso"])); cort+=g=="fim" and r["finish"]=="length"
    o=[f"{k} cortadas={cort}"]
    for a,b in (("only","permit"),("permit","only"),("only","only"),("permit","permit")):
        F,C=D["fim",a,b],D["ponto",a,b]
        if not F and not C: o.append(f"  {a}->{b} sem rastros"); continue
        assert set(F)==set(C) and {len(v) for v in F.values()}=={len(v) for v in C.values()}=={4}
        o.append(f"  {a}->{b} n={len(F)} fim {boot({i:m(v) for i,v in F.items()},m)} | ponto {boot({i:m(v) for i,v in C.items()},m)} | dif {boot({i:m(C[i])-m(F[i]) for i in F},m)}")
    return "\n".join(o)
if __name__=="__main__":
    s="\n".join(Pool(6).map(run,"qwen3-4b-think qwen3-8b-think qwen3-14b-think qwen3-32b-think gemma4-e4b-force gemma4-12b-force gemma4-31b-force gpt-oss-120b".split(),chunksize=1)); open("equilibrado.txt","w").write(s); print(s)
