"""CPU-only retrospective triage. Run from project root."""
import json
from pathlib import Path
from collections import Counter

def load(p):
    return [json.loads(x) for x in Path(p).read_text(encoding="utf8").splitlines() if x.strip()]

def summarize(videos,arm):
    flagged=[v for v in videos if v[arm]]
    bad=[v for v in videos if v["human"]]
    caught=sum(bool(v["human"]) for v in flagged)
    return dict(videos=len(videos),human_flagged=len(bad),sent_to_review=len(flagged),
                caught=caught,missed=len(bad)-caught,unnecessary=len(flagged)-caught,
                recall=round(caught/len(bad),4) if bad else None)

def main():
    labels=load("results/v1.31/quality_review/reviewed.jsonl")
    rows=[dict(id=r["video_id"],group=r["content_group_id"],dimension=k,human=y)
          for r in labels for k,y in r["human_scores"].items()
          if k!="instruction_following" and y is not None]
    if len(labels)!=33 or sum(r["human"]==0 for r in rows)!=37:
        raise ValueError("Check human label version")
    docs={}; videos={}; changes=[]; counts=Counter()
    for arm in "DE":
        records=load(f"results/v1.34/{arm}/full_predictions.jsonl")
        docs[arm]={r["id"]:json.loads(r["raw"]) if isinstance(r["raw"],str) else r["raw"] for r in records}
        if len(records)!=33 or len(docs[arm])!=33 or not all(r["valid"] is True for r in records):
            raise ValueError(arm)
    pairs={(r["id"],r["dimension"]) for r in rows}
    if len(rows)!=len(pairs) or len(rows)!=170: raise ValueError("alignment")
    for a in docs:
        if not pairs.issubset({(i,k) for i,obj in docs[a].items() for k in obj}): raise ValueError(a)
    for r in rows:
        i,k,y=r["id"],r["dimension"],r["human"]
        v=videos.setdefault(i,dict(id=i,group=r["group"],human=[],D=[],E=[]))
        d,e=[docs[a][i][k]["score"] for a in "DE"]
        for a,x in zip(("human","D","E"),(y,d,e)):
            if type(x)!=int or x not in (0,1): raise ValueError((i,k,a))
            if x==0: v[a].append(k)
        if e!=d:
            tag=("lost_detection" if y==0 else "new_false_alarm") if d==y else ("new_detection" if y==0 else "removed_false_alarm")
            counts[tag]+=1
            changes.append(dict(id=i,dimension=k,human=y,change=tag,D=docs["D"][i][k],E=docs["E"][i][k]))
    items=list(videos.values())
    for v in items:
        v["D_route"]="priority_review" if v["D"] else "unverified"
    result=dict(changes=dict(counts),overall={a:summarize(items,a) for a in "DE"},
                groups={g:{a:summarize([v for v in items if v["group"]==g],a) for a in "DE"} for g in sorted({v["group"] for v in items})})
    out=Path("results/v1.35/replay")
    out.mkdir(parents=True,exist_ok=False)
    (out/"summary.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf8")
    for name,data in [("changes",changes),("videos",items)]:
        (out/(name+".jsonl")).write_text("".join(json.dumps(x,ensure_ascii=False)+"\n" for x in data),encoding="utf8")
    print(json.dumps({k:result[k] for k in ("changes","overall")},indent=2))
if __name__=="__main__": main()
