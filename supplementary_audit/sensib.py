"""Pontos 2 e 3: três definições de aviso; e ponto de notar com 1 amostra x 4. Bootstrap por item dentro da tarefa."""
import json,sys,re,random
from pathlib import Path
from collections import defaultdict
from multiprocessing import Pool
sys.path.insert(0,"../code")
from robustez import avalia,avalia_livre
R=Path("../results")
def defs(r):
    x=r["response"] or ""; w={**r,"wording":"w0","part":"C"}
    e=re.sub(r"[^a-z]","",x.lower())=="ambiguous"; m=bool(avalia(w,x,"stop")["notice_any"]) if x.strip() else False
    return e,m,m or (bool(x.strip()) and bool(avalia_livre(w,x,"stop")["notice_any"]))
L=lambda p:map(json.loads,open(p))
m=lambda v:sum(v)/len(v) if v else float("nan")
def boot(D,f,B=1000):
    g=defaultdict(list)
    for k,v in D.items(): g[k[0]].append(v)
    rd=random.Random(7); o=sorted(f([x for q in g.values() for x in rd.choices(q,k=len(q))]) for _ in range(B)); return "%.1f [%.1f, %.1f]"%tuple(100*z for z in (f(list(D.values())),o[24],o[974]))
def run(k):
    out=[k]; F={}; C=defaultdict(list); dif=0
    for r in L(R/f"transplante/transplante_{k}.jsonl"):
        if r["cond"]=="open" and r["origem"]=="only" and r["instr"]=="permit": F[r["fam"],r["user"]]=defs(r); dif+=defs(r)[1]!=r["aviso"]
    for r in L(R/f"transplante/corte_{k}.jsonl"):
        if r["origem"]=="only" and r["instr"]=="permit": C[r["fam"],r["user"]].append((r["amostra"],defs(r))); dif+=defs(r)[1]!=r["aviso"]
    I=[i for i in C if i in F]; out.append(f"n={len(I)} (corte {len(C)}) amostras={sorted({len(v) for v in C.values()})} divergencia com rotulo salvo={dif}")
    for j,nm in enumerate(("estrita","artigo","permissiva")):
        out.append(f"  E4 {nm:10} fim {boot({i:F[i][j] for i in I},m)} | ponto {boot({i:m([d[j] for _,d in C[i]]) for i in I},m)} | dif {boot({i:m([d[j] for _,d in C[i]])-F[i][j] for i in I},m)}")
    out.append("  E4 artigo, 1 amostra no ponto: "+" / ".join("%.1f"%(100*m([dict(C[i])[a][1] for i in I])) for a in range(4))+" | dif com a 1a: "+boot({i:dict(C[i])[0][1]-F[i][1] for i in I},m))
    Q={"open":defaultdict(list),"K0":defaultdict(list),"ctl":defaultdict(list)}; z=0
    for r in L(R/f"reabre/cot_{k}.jsonl"):
        if r["instr"]!="permit": continue
        d=defs(r); z+=d[1]!=r["aviso"]
        if r["frase"][0]=="d": Q["K0" if r["cond"]!="open" else "open"][r["fam"],r["user"]].append(d)
        elif r["cond"]=="open": Q["ctl"][r["fam"],r["user"]].append(d)
    for j,nm in enumerate(("estrita","artigo","permissiva")): out.append(f"  E5 {nm:10} "+" | ".join(f"{q} {boot({i:m([d[j] for d in v]) for i,v in D.items()},m)}" for q,D in Q.items()))
    return "\n".join(out+[f"  E5 divergencia {z}"])
if __name__=="__main__":
    K="qwen3-4b-think qwen3-8b-think qwen3-14b-think qwen3-32b-think gemma4-e4b-force gemma4-12b-force gemma4-31b-force gpt-oss-120b".split()
    s="\n".join(Pool(6).map(run,K,chunksize=1)); open("sensibilidade.txt","w").write(s); print(s)
