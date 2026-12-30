"""Confere as três definições (E4/E5) e recalcula E2 (parte C) e E3 com elas. Média por configuração."""
import sys,json
from collections import Counter,defaultdict
from multiprocessing import Pool
from sensib import *
def e45(p):
    c=Counter()
    for r in L(p):
        if r["instr"]=="permit": c[(r["response"] or "")[:28] if defs(r)[2] else "(sem aviso)", defs(r)]+=1
    return c
def e23(p):
    c=defaultdict(lambda:[0,0,0,0,0])
    for r in L(p):
        if r["part"] not in "CN" or r["cond"] not in("open","data","stated"): continue
        d=defs(r); q=c[r["part"],r["wording"],"open" if r["cond"]=="open" else "K0"]; q[0]+=1
        for j in range(3): q[j+1]+=d[j]
        q[4]+=r["notice_any"]
    return p.stem,{k:v for k,v in c.items()}
if __name__=="__main__":
    P=Pool(6); t=Counter()
    for c in P.map(e45,list(R.glob("transplante/corte_*"))+list(R.glob("transplante/transplante_*"))+list(R.glob("reabre/cot_*"))): t+=c
    print("E4/E5 respostas com aviso:",t.most_common(12)); print("definicoes discordam em",sum(v for (x,d),v in t.items() if len(set(d))>1),"de",sum(t.values()))
    O=open("sensibilidade_e2_e3.tsv","w"); print("estudo\tconfig\tredacao\tK\tn\testrita\tartigo_E2\tpermissiva\trotulo_salvo",file=O)
    for e,d in (("2","robustez"),("3","neutra")):
        A=defaultdict(list)
        for k,c in P.map(e23,sorted((R/d).glob("*.jsonl"))):
            for (p,w,z),q in c.items(): print(e,k[9:],w,z,q[0],*["%.1f"%(100*x/q[0]) for x in q[1:]],sep="\t",file=O); A["pensa" if k.endswith(("force","think","120b")) else "direto",w,z].append([100*x/q[0] for x in q[1:]])
        for k,v in sorted(A.items()): print(e,k,len(v),"estrita/pedida/permissiva/salvo:",*["%.1f"%m([x[j] for x in v]) for j in range(4)])
