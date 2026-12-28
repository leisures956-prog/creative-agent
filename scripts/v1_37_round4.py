"""Run from project root. audit -> review -> freeze. Standard library only."""
import sys, json, hashlib, re, tempfile
from pathlib import Path
from collections import Counter
import v1_37_round3 as m
from v1_37_round2 import user, norm, make_index, overlaps, trace
R=m.BASE/"round3"
O=m.BASE/"round4"
F=m.ROOT/"dpo_v1_37"
def require(ok,msg):
    if not ok: raise ValueError(msg)
def lines(rows): return "".join(m.dump(x)+"\n" for x in rows)
def read(p): return json.loads(p.read_text(encoding="utf8"))
def save(p,x): p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
def fingerprint(s): return hashlib.sha256(s.encode()).hexdigest()

def validate(x,r,p,t):
    i=x["id"]
    require(x["source_split"]==r["split"]=="train" and trace(i)==x["source_id"]==r["source_id"] and x["task_type"]==r["task_type"],"metadata")
    require(x["prompt"]==r["prompt"] and user(r["prompt"]),"prompt")
    a,b=map(json.loads,(x["chosen"],x["rejected"]))
    require(m.canonical(a)==m.canonical(m.normalize(m.verify(r,p,t))),"chosen")
    require(a!=b and a["type"]==b["type"],"identical or type")
    k=x["mutation"]; u=user(r["prompt"])
    if k in ("skip_clarification","false_submission"):
        require(a["type"]=="response" and set(a)==set(b)=={"type","content"},"response")
        if k=="false_submission":
            require(x["task_type"]=="termination" and "凭证" in a["content"] and "已成功提交" in b["content"],"termination")
        else:
            require(x["task_type"]=="clarification" and "无需补充" in b["content"] and "提交" in b["content"],"clarification")
    else:
        require(a["type"]=="tool_call" and {j:v for j,v in a.items() if j!="arguments"}=={j:v for j,v in b.items() if j!="arguments"},"tool")
        aa,bb=a["arguments"],b["arguments"]
        field={"missing_image_ref":"image_ref","wrong_ratio":"aspect_ratio","wrong_duration":"duration_seconds"}[k]
        require({j:v for j,v in aa.items() if j!=field}=={j:v for j,v in bb.items() if j!=field},"other changes")
        if field=="image_ref":
            require(a["name"]=="analyze_image" and aa[field]=="<runtime_image_ref>" and field not in bb,"ref")
        else:
            v,w=aa[field],bb[field]
            require(v==r["constraints"][field] and v!=w,"constraint")
            if field=="aspect_ratio":
                require(set(re.findall(r"(?<!\d)\d+:\d+(?!\d)",u))=={v} and w in ("1:1","16:9"),"ratio evidence")
            else:
                require(type(v)==type(w)==int and w>0 and set(re.findall(r"(?<![\d.])(\d+)\s*秒",u))=={str(v)},"duration evidence")
    tag,expected=m.mutate(r,a)
    require(k==tag and m.canonical(b)==m.canonical(expected),"rebuild")

def build():
    h={}
    for s in ("round2","round3"):
        hp=m.BASE/s/"inputs.sha256"
        for line in hp.read_text().splitlines():
            d,n=line.split("  ",1)
            require(m.digest(Path(n))==d,"changed "+n)
            h[n]=d
        h[str(hp)]=m.digest(hp)
    def get(rel):
        p=m.ROOT/rel
        require(str(p) in h or p.as_posix() in h,"untracked "+str(p))
        return m.load(p)
    raw={s:get(f"causal_v2_1/{s}/causal_samples.jsonl") for s in m.SIZES}
    for s,rs in raw.items():
        require(len(rs)==m.SIZES[s][0] and all(trace(i)==r["source_id"] and r["split"]==s and user(r["prompt"]) for i,r in rs.items()),"split "+s)
    tr=raw["train"]; index=make_index(tr)
    for s in ("dev","test"): require(not overlaps(index,make_index(raw[s])),"overlap "+s)
    pol=get("policy_v2_1/train/policy_samples.jsonl")
    ts=get("v2_1/train/creative_tool_traces_v2_1.jsonl")
    for p in (R/"train_candidates.jsonl",R/"skipped.jsonl",R/"summary.json",Path(m.__file__),Path(sys.modules["v1_37_round2"].__file__),Path(__file__)):
        h[p.resolve().relative_to(Path.cwd().resolve()).as_posix()]=m.digest(p)
    pairs=m.load(R/"train_candidates.jsonl"); skip=m.load(R/"skipped.jsonl")
    require(len(pairs)==462 and len(skip)==168 and set(pairs).isdisjoint(skip) and set(pairs)|set(skip)==set(tr),"partition")
    require(len({x["prompt"] for x in pairs.values()})==462,"duplicate prompt")
    errors=[]; gaps=[]; sample=[]
    for i,x in pairs.items():
        try: validate(x,tr[i],pol[i],ts[tr[i]["source_id"]])
        except (ValueError,TypeError,KeyError,StopIteration,IndexError) as e:
            errors.append(dict(id=i,error=str(e)))
    for i,x in skip.items():
        if x["reason"]!="target_constraint_mismatch_duration_seconds": continue
        r=tr[i]; a=r["completion_json"]["arguments"]
        gaps.append(dict(id=i,task=r["task_type"],constraint=r["constraints"]["duration_seconds"],
                         target=a.get("duration_seconds"),request=user(r["prompt"]),previous=pol[i]["context"][-1]))
    require(len(gaps)==14,"duration skip count")
    counts=Counter(x["mutation"] for x in pairs.values())
    for k in sorted(counts):
        group=sorted((x for x in pairs.values() if x["mutation"]==k),key=lambda x:fingerprint(x["id"]))
        sample.extend(group if len(group)<=7 else group[:3])
    summary=dict(pairs=len(pairs),traces=len({x["source_id"] for x in pairs.values()}),errors=len(errors),
        mutations=counts,review=len(sample),duration_mismatch=Counter((g["task"]+" "+str(g["constraint"])+"->"+str(g["target"])) for g in gaps),
        rejected_values=Counter(str(json.loads(x["rejected"])["arguments"].get("aspect_ratio")) for x in pairs.values() if x["mutation"]=="wrong_ratio"))
    return h,pairs,sample,errors,gaps,summary

def main(mode):
    h,pairs,sample,errors,gaps,summary=build()
    key=fingerprint(m.canonical(h))
    O.mkdir(parents=True,exist_ok=True)
    state=O/"review_state.json"
    if mode=="audit":
        save(O/"summary.json",summary)
        save(O/"audit_key.json",key)
        for name,rows in [("errors",errors),("duration",gaps),("sample",sample)]:
            (O/(name+".jsonl")).write_text(lines(rows),encoding="utf8")
        print(json.dumps(summary,ensure_ascii=False,indent=2))
    require(not errors,"see results/v1.37/round4/errors.jsonl")
    if mode=="audit": return
    require(read(O/"audit_key.json")==key,"changed since audit")
    st=read(state) if state.exists() else {}
    votes=st.get(key,{})
    if mode=="review":
        for j,x in enumerate(sample,1):
            i=x["id"]
            if votes.get(i)=="y": continue
            print(j,"/",len(sample),i,x["mutation"],user(x["prompt"]))
            print("A",x["chosen"],"\nB",x["rejected"])
            while True:
                answer=input("A clearly preferred? y/n, p=full prompt, q=pause > ").strip().lower()
                if answer=="p": print(x["prompt"])
                if answer=="q": return
                if answer in ("y","n"): break
            votes[i]=answer
            st[key]=votes
            save(state,st)
        print("review",Counter(votes.values()))
        return
    require(mode=="freeze" and all(votes.get(x["id"])=="y" for x in sample),"review incomplete or flagged")
    require(not F.exists(),"frozen directory already exists")
    with tempfile.TemporaryDirectory(dir=F.parent) as tmp:
        d=Path(tmp)/"snapshot"; d.mkdir()
        (d/"train.jsonl").write_text(lines({k:x[k] for k in ("prompt","chosen","rejected")} for x in pairs.values()),encoding="utf8")
        (d/"provenance.jsonl").write_text(lines(dict(line=n,**{k:x[k] for k in ("id","source_id","task_type","mutation")}) for n,x in enumerate(pairs.values(),1)),encoding="utf8")
        save(d/"manifest.json",dict(version="v1.37",split="train",synthetic=True,inputs=h,review=votes,summary=summary))
        (d/"SHA256SUMS").write_text("".join(m.digest(p)+"  "+p.name+"\n" for p in sorted(d.iterdir())),encoding="utf8")
        d.rename(F)
    print("FROZEN",F,len(pairs))

if __name__=="__main__":
    require(len(sys.argv)==2 and sys.argv[1] in ("audit","review","freeze"),"audit | review | freeze")
    main(sys.argv[1])
