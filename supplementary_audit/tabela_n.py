"""Reconciliação dos Ns por estudo e configuração. Saída: tabela_n.tsv"""
import json,sys
from pathlib import Path
from collections import Counter
from multiprocessing import Pool
R=Path("../results")
P=[("1 amostrado","espec","espec_*"),("1 guloso","espec_greedy","espec_*"),("2","robustez","robustez_*"),("3","neutra","robustez_*"),("4 fim","transplante","transplante_*"),("4 equilibrado","equilibra","fim4_*"),("4 ponto","transplante","corte_*"),("4 curva","transplante","curva_*"),("5","reabre","cot_*"),("6 origem","reabre","qa_origem_*"),("6 troca","reabre","qa_troca_*")]
def f(x):
    e,p=x; n=0; it=Counter(); c=Counter(); pr=set()
    for l in open(p):
        r=json.loads(l); n+=1; pr.add(r["user"]); cel=tuple(str(r.get(k)) for k in ("part","system","user","wording","cond","origem","instr","frase","ponto","tipo","onde","fam","i","target","versao")); it[cel]+=1
        c["vazia"]+=not str(r.get("response") or "").strip(); c["cortada"]+=r.get("finish")=="length"; 
    v=Counter(it.values()); return e,p.stem,n,len(pr),dict(v.most_common(4)),c["vazia"],c["cortada"]
if __name__=="__main__":
    J=[(e,p) for e,d,g in P for p in sorted((R/d).glob(g+".jsonl"))]
    O=Pool(6).map(f,J,chunksize=1); T=Counter(); K=Counter()
    with open("tabela_n.tsv","w") as o:
        print("estudo","arquivo","respostas","prompts_unicos","repeticoes(celulas)","vazias","cortadas_no_limite",sep="\t",file=o)
        for r in O: print(*r,sep="\t",file=o); T[r[0]]+=r[2]; K[r[0]]+=1; T[r[0]+" vazias"]+=r[5]; T[r[0]+" cortadas"]+=r[6]
    for e,_,_ in P: x=[r for r in O if r[0]==e]; print(e,"configs",K[e],"resp",T[e],"prompts",sorted({r[3] for r in x})[:3],"..",max(r[3] for r in x),"rep",x[0][4],"vazias",T[e+" vazias"],"cortadas",T[e+" cortadas"])
    print("total",sum(r[2] for r in O))
