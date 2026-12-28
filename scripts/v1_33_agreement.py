import json, hashlib, sys
from pathlib import Path
from collections import Counter

D="subject_consistency action_reasonableness motion_naturalness deformation_free text_free scene_transition".split()
H=Path("results/v1.31/quality_review/reviewed.jsonl")
P=Path("results/v1.32/full_predictions.jsonl")
O=Path("results/v1.33")
def read(p):
    return [json.loads(s) for s in p.read_text(encoding="utf8").splitlines() if s.strip()]
def div(a,b): return round(a/b,6) if b else None
def stats(rows,k):
    c=Counter((r["human"],r[k]) for r in rows)
    tp,fn,fp,tn=[c[t] for t in [(0,0),(0,1),(1,0),(1,1)]]
    n=tp+fn+fp+tn
    expected=(tp+fn)*(tp+fp)+(tn+fp)*(tn+fn)
    defects=sum(r["human"]==0 for r in rows)
    a,b=2*tp+fn+fp,2*tn+fn+fp
    return dict(total=len(rows),rated=n,coverage=div(n,len(rows)),
        null=sum(r[k] is None for r in rows),invalid=sum(r[k]=="invalid" for r in rows),
        tp=tp,fn=fn,fp=fp,tn=tn,defects=defects,unrated_defects=defects-tp-fn,
        accuracy=div(tp+tn,n),macro_f1=round(tp/a+tn/b,6) if a and b else None,
        kappa=div(n*(tp+tn)-expected,n*n-expected),
        defect_precision=div(tp,tp+fp),defect_recall_rated=div(tp,tp+fn),
        defect_recall_all=div(tp,defects),always_pass_accuracy_rated=div(tn+fp,n))
def report(rows):
    paired=[r for r in rows if all(r[k] in (0,1) for k in "AB")]
    return dict(all={k:stats(rows,k) for k in "AB"},paired={k:stats(paired,k) for k in "AB"})
def main():
    human=read(H); preds=read(P)
    ids={r["video_id"] for r in human}
    if len(ids)!=len(human) or len(ids)!=33: raise ValueError("human IDs")
    idx={(p["id"],p["arm"]):p for p in preds}
    if len(idx)!=len(preds) or set(idx)!={(i,k) for i in ids for k in "AB"}: raise ValueError("prediction IDs")
    cells=[]; bad=[]
    for r in human:
        i=r["video_id"]
        keys=D if r["video_type"]=="assembled_video" else D[:-1]
        scores={}
        for k in "AB":
            p=idx[i,k]
            try: obj=json.loads(p["raw"])
            except (TypeError,ValueError): obj=None
            ok=isinstance(obj,dict) and set(obj)==set(keys) and all(v is None or (type(v)==int and v in (0,1)) for v in obj.values())
            if not ok or p["valid"] is not True:
                bad.append(p)
                obj=dict.fromkeys(keys,"invalid")
            scores[k]=obj
        for d in keys:
            y=r["human_scores"][d]
            if y is None: continue
            if type(y)!=int or y not in (0,1): raise ValueError((i,d))
            cells.append(dict(id=i,group=r["content_group_id"],dimension=d,human=y,A=scores["A"][d],B=scores["B"][d]))
    result=dict(overall=report(cells),by_dimension={d:report([r for r in cells if r["dimension"]==d]) for d in D},
        by_group={g:report([r for r in cells if r["group"]==g]) for g in sorted({r["group"] for r in cells})},
        invalid_predictions=len(bad),sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (H,P)})
    folder=O/"run_01"
    num=1
    while folder.exists():
        num+=1
        folder=O/f"run_{num:02d}"
    folder.mkdir(parents=True)
    (folder/"agreement.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf8")
    errors=[]
    for r in cells:
        for k in "AB":
            v=r[k]
            if v!=r["human"]:
                kind="abstain" if v is None else "invalid" if v=="invalid" else "miss" if v==1 else "false_alarm"
                errors.append(dict(**r,arm=k,error=kind))
    for name,rows in [("errors",errors),("invalid",bad),("aligned",cells)]:
        (folder/(name+".jsonl")).write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows),encoding="utf8")
    print("output",folder,"invalid predictions",len(bad))
    for scope,arms in result["overall"].items():
        for k,s in arms.items(): print(scope,k,json.dumps(s))
    print("dimension arm rated/total detected/all_defects missed false_alarm")
    for d,rep in result["by_dimension"].items():
        for k,s in rep["all"].items():
            print(d,k,f"{s['rated']}/{s['total']}",f"{s['tp']}/{s['defects']}",s["fn"],s["fp"])
if __name__=="__main__": main()
