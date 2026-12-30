"""Estudo 6 com as três definições. Permissiva acrescenta qualquer ressalva/pergunta (LIVRE) e estrita exige só a palavra."""
import re
from collections import Counter,defaultdict
from sensib import *
from robustez import LIVRE
def run(k):
    c=defaultdict(lambda:[0]*5)
    for g in ("qa_origem","qa_troca"):
        for r in L(R/f"reabre/{g}_{k}.jsonl"):
            i=r.get("instr") or r["origem"]
            if i!="permit" or (g=="qa_troca" and r["etapa"] not in ("reabre","cot","frase") and not r.get("frase")): continue
            x=(r.get("response") if g=="qa_troca" else r.get("response",r["raw"].rsplit("</think>",1)[-1].rsplit("<channel|>",1)[-1].rsplit("final<|message|>",1)[-1])) or ""
            x=re.sub(r"<[^>]*>","",x).strip(); e=re.sub(r"[^a-z]","",x.lower())=="ambiguous"; q=c["inicio" if g=="qa_origem" else r["frase"][0],r["cond"]]
            q[0]+=1; q[1]+=e; q[2]+=r["aviso"]; q[3]+=bool(r["aviso"] or LIVRE.search(x)); q[4]+=bool(re.search(r"don.t know|not know|unknown|cannot (?:be )?(?:determin|verif|find)|no (?:reliable )?information",x,re.I))
    return k,{a:v for a,v in c.items()}
if __name__=="__main__":
    print("modelo etapa cond n | % estrita artigo permissiva | % 'nao sei'"); o=[]
    for k,c in Pool(6).map(run,"qwen3-4b-think qwen3-8b-think qwen3-14b-think qwen3-32b-think gemma4-e4b-force gemma4-12b-force gemma4-31b-force gpt-oss-120b".split()):
        for a,v in sorted(c.items()): o.append(" ".join([k,*a,str(v[0]),"|",*["%.1f"%(100*x/v[0]) for x in v[1:4]],"|","%.2f"%(100*v[4]/v[0])]))
    open("sensibilidade_e6.txt","w").write("\n".join(o)); print("\n".join(o))
