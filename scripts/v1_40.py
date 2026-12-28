"""Offline diagnostic and reference-based rewards. No model or tool execution."""
import json, math, sys, hashlib
from collections import Counter
from pathlib import Path
V=Path("results/v1.39/full")
O=Path("results/v1.40")
T=Path("results/v1.38/train448")
G=Path("data/sft/causal_v2_1/test/causal_samples.jsonl")
def require(ok,msg):
    if not ok: raise ValueError(msg)
def dump(x): return json.dumps(x,ensure_ascii=False,sort_keys=True,allow_nan=False)
def rows(p): return [json.loads(s) for s in p.read_text(encoding="utf8").splitlines() if s.strip()]
def index(p):
    data=rows(p); d={r["id"]:r for r in data}
    require(len(data)==len(d)==134,str(p))
    return d
def keys(items):
    d=dict(items)
    require(len(items)==len(d),"duplicate")
    return d
def parse(text):
    try:
        x=json.loads(text,object_pairs_hook=keys)
        dump(x)
        if isinstance(x,dict): return x
    except (ValueError,TypeError,RecursionError): pass
    return None

def diff(x,y):
    if x is None:return ["invalid_object"]
    if dump(x)==dump(y):return []
    if x.get("type")!=y.get("type"):return ["type"]
    if y["type"]=="response":return ["response_mismatch"]
    if x.get("name")!=y.get("name"):return ["tool_name"]
    a=x.get("arguments"); b=y["arguments"]
    if not isinstance(a,dict):return ["arguments_schema"]
    out=["envelope"] if set(x)!=set(y) else []
    for k in sorted(set(a)|set(b)):
        if k not in a:out.append("missing:"+k)
        elif k not in b:out.append("extra:"+k)
        elif dump(a[k])!=dump(b[k]):out.append("wrong:"+k)
    return out or ["other"]

def reward(text,gold):
    # Train-only normalized reference. Never substitute arbitrary image identifiers.
    x=parse(text)
    if x is None or x.get("type")!=gold["type"] or set(x)!=set(gold): return -1.0
    if gold["type"]=="response":
        if not isinstance(x.get("content"),str) or not x["content"].strip():return -1.0
        return float(dump(x)==dump(gold))
    a=x.get("arguments"); b=gold["arguments"]
    if x.get("name")!=gold["name"] or not isinstance(a,dict) or set(a)!=set(b): return -1.0
    if any(type(a[k])!=type(b[k]) for k in b):return -1.0
    if "image_ref" in b and a["image_ref"]!=b["image_ref"]:return -1.0
    if "duration_seconds" in b and (type(a["duration_seconds"])!=int or not 1<=a["duration_seconds"]<=10):return -1.0
    if dump(x)==dump(gold):return 1.0
    return 0.5*sum(dump(a[k])==dump(v) for k,v in b.items())/max(1,len(b))

def write(name,data):
    (O/name).write_text("".join(dump(x)+"\n" for x in data),encoding="utf8")
def save(name,x):
    s=json.dumps(x,ensure_ascii=False,indent=2)
    (O/name).write_text(s,encoding="utf8")
    print(s)
def verify(p,h):
    require(hashlib.sha256(p.read_bytes()).hexdigest()==h,"changed "+str(p))
def diagnose():
    cfg=json.loads((V/"config.json").read_text())
    verify(G,cfg["files"][str(G)])
    gold=index(G); pred={}
    for label in ("Base","SFT","DPO"):
        p=V/(label+"_generation.jsonl")
        verify(p,json.loads((V/(label+".done")).read_text())[p.name])
        pred[label]=index(p)
        require(pred[label].keys()==gold.keys(),"ids")
    counts=Counter(); fields=Counter(); details=[]; changes=[]; patterns=Counter()
    for i,r in gold.items():
        y=r["completion_json"]; data={}
        for label in ("SFT","DPO"):
            v=pred[label][i]; x=parse(v["raw"]); d=diff(x,y)
            require((not d)==v["exact"],i)
            data[label]=dict(pred=x,errors=d)
        s=data["SFT"]["errors"]; d=data["DPO"]["errors"]
        tag=("fixed" if s else "both_correct") if not d else ("both_wrong" if s else "regressed")
        counts[tag]+=1
        z=dict(id=i,task=r["task_type"],gold=y,change=tag,**data)
        if tag in ("fixed","regressed"):changes.append(z)
        if d:
            details.append(z); fields.update(d)
            if d in (["wrong:image_ref"],["missing:image_ref"]):
                v=data["DPO"]["pred"]["arguments"].get("image_ref")
                patterns["missing" if v is None else "placeholder" if v=="<runtime_image_ref>" else "other_value"]+=1
    write("errors.jsonl",details);write("changes.jsonl",changes)
    write("base_preview.jsonl",[dict(id=i,first=r["raw"][:250],last=r["raw"][-120:]) for i,r in list(pred["Base"].items())[:3]])
    save("diagnosis.json",dict(paired=counts,dpo_wrong=len(details),error_fields=fields,only_image_ref=patterns,
        base_cap=sum(x["hit_cap"] for x in pred["Base"].values())))
    for z in changes+ [z for z in details if z["task"]=="termination"]:
        print(z["id"],z["task"],z["change"],z["SFT"]["errors"],z["DPO"]["errors"])
        if z["task"]=="termination":print("gold",z["gold"],"pred",z["DPO"]["pred"])
def calibrate():
    digests=dict((f,h) for h,f in (s.split("  ",1) for s in (T/"SHA256SUMS").read_text().splitlines()))
    for f in ("train.jsonl","provenance.jsonl"):verify(T/f,digests[f])
    pairs=rows(T/"train.jsonl"); meta=rows(T/"provenance.jsonl")
    require(len(pairs)==len(meta)==448,"size")
    out=[]; hist=Counter()
    for n,(x,m) in enumerate(zip(pairs,meta),1):
        require(n==m["line"],"line")
        y=parse(x["chosen"]); require(y is not None,"bad reference")
        a=reward(x["chosen"],y); b=reward(x["rejected"],y)
        hist[(m["mutation"],round(b,3))]+=1
        out.append(dict(id=m["id"],mutation=m["mutation"],chosen=a,rejected=b,ok=a==1 and a>b))
    write("train_rewards.jsonl",out)
    failures=sum(not r["ok"] for r in out)
    save("reward_check.json",dict(total=len(out),failed=failures,rejected_histogram={f"{k} {v}":n for (k,v),n in sorted(hist.items())}))
    require(not failures,"inspect train_rewards.jsonl")
if __name__=="__main__":
    O.mkdir(parents=True,exist_ok=True)
    {"diagnose":diagnose,"reward":calibrate}[sys.argv[1]]()
