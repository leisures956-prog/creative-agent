"""Offline replay. No tool calls, generation, or updates."""
from pathlib import Path
import copy,json,statistics,sys
from collections import Counter
import v1_40 as v
import v1_40_3_sample as s
P=Path("data/sft/policy_v2_1/train/policy_samples.jsonl")
O=Path("results/v1.40.4")
PH="<runtime_image_ref>"

def bind(call, trusted_ref):
    """Controller primitive for a single already-resolved trusted resource."""
    if not isinstance(trusted_ref,str) or not trusted_ref.strip() or trusted_ref==PH:
        raise ValueError("unresolved")
    if not isinstance(call,dict) or call.get("type")!="tool_call" or call.get("name") not in ("analyze_image","image_to_video"):
        raise ValueError("unsupported")
    args=call.get("arguments")
    if not isinstance(args,dict) or args.get("image_ref") not in (PH,trusted_ref):
        raise ValueError("missing or untrusted")
    result=copy.deepcopy(call)
    result["arguments"]["image_ref"]=trusted_ref
    return result

def resolve(context,name):
    # No external upload manifest available here. Never infer a file from the ID.
    if name!="image_to_video":return None
    for msg in reversed(context):
        if msg.get("role")!="tool" or msg.get("name")!="generate_image":continue
        obj=msg.get("content")
        if isinstance(obj,str):obj=v.parse(obj)
        if not isinstance(obj,dict) or obj.get("ok") is not True: return None
        data=obj.get("data")
        if not isinstance(data,dict):return None
        val=data.get("artifact_id")
        if isinstance(val,str) and val.strip() and val!=PH:return val
        return None
    return None

def score(text,gold,ref):
    if "image_ref" not in gold.get("arguments",{}):return v.reward(text,gold)
    if ref is None:return None
    y=bind(gold,ref)
    try: x=bind(v.parse(text),ref)
    except ValueError:return -1.0
    return v.reward(v.dump(x),y)

def stats(groups):
    out={}
    for mode in ("old","original_target","verified"):
        seq=[g[mode] for g in groups if None not in g[mode]]
        out[mode]=dict(scored=len(seq),abstained=len(groups)-len(seq),varied=sum(len(set(a))>1 for a in seq),
            mean_variance=round(statistics.mean(map(statistics.pvariance,seq)),7) if seq else None,
            varied_nonref=sum(len(set(g[mode]))>1 and not g["has_ref"] for g in groups),
            rewards=Counter(str(x) for a in seq for x in a))
    return out

def main():
    src=s.OUT/"full"
    cfg=s.read(src/"config.json")
    for f,h in cfg["sha"].items():v.verify(Path(f),h)
    items,_=s.data()
    hashes=s.read(Path("data/sft/dpo_v1_37/manifest.json"))["inputs"]
    v.verify(P,hashes[P.as_posix()])
    policy={r["id"]:r for r in v.rows(P)}
    groups=[]; samples=[]; counts=Counter(); sources=Counter(); snapshot={}
    for item in items:
        i=item["id"]; r=policy[i]
        v.require(r["split"]=="train" and r["task_type"]==item["task"],i)
        path=src/(i+".json"); snapshot[str(path)]=s.sha(path)
        doc=s.read(path)
        v.require(doc["id"]==i and len(doc["samples"])==4,i)
        y=item["gold"]; orig=item["original"]; has="image_ref" in y.get("arguments",{})
        ref=resolve(r["context"],y.get("name")) if has else None
        source="no_ref"
        if has:
            source="external_unavailable" if y["name"]=="analyze_image" else "upstream_unresolved"
            if ref is not None:
                if ref!=orig["arguments"]["image_ref"]:
                    ref=None;source="upstream_disagrees"
                else:source="verified_upstream"
            sources[source]+=1
        g=dict(id=i,task=item["task"],mutation=item["mutation"],source=source,has_ref=has,old=[],original_target=[],verified=[])
        for j,x in enumerate(doc["samples"]):
            text=x["text"]; obj=v.parse(text)
            v.require(not x["cap"] and obj is not None,"unexpected cap/invalid "+i)
            old=v.reward(text,y);v.require(old==x["score"],"reward drift "+i)
            diag=v.reward(text,orig)
            val=score(text,y,ref)
            if val is not None and not has:v.require(val==old,i)
            g["old"].append(old);g["original_target"].append(diag);g["verified"].append(val)
            exact=v.dump(obj)==v.dump(orig)
            if old<0 and exact:
                counts["old_penalized_exact"]+=1
                counts["recovered" if val==1 else "unverified_exact" if val is None else "still_penalized"]+=1
            if has and obj!=orig and obj!=y and val==1:raise ValueError("false pass "+i)
            samples.append(dict(id=i,j=j,source=source,old=old,original_target=diag,verified=val,errors=v.diff(obj,orig)))
        groups.append(g)
    v.require(len(groups)==448 and len(samples)==1792 and counts["old_penalized_exact"]==142,"baseline mismatch")
    overall=stats(groups)
    v.require(overall["old"]["varied"]==5,"unexpected original variance")
    report=dict(overall=overall,source_groups=sources,exact_audit=counts)
    for k in ("task","mutation"):
        report[k]={t:stats([g for g in groups if g[k]==t]) for t in sorted({g[k] for g in groups})}
    O.mkdir(parents=True,exist_ok=True)
    s.save(O/"summary.json",report)
    for name,records in [("samples",samples),("groups",groups),("varied",[g for g in groups if len(set(g["verified"]))>1])]:
        (O/(name+".jsonl")).write_text("".join(v.dump(x)+"\n" for x in records),encoding="utf8")
    (O/"inputs.sha256").write_text("".join(f"{h}  {f}\n" for f,h in {**cfg["sha"],**snapshot,str(P):s.sha(P),str(src/"config.json"):s.sha(src/"config.json")}.items()),encoding="utf8")
    print(json.dumps({k:report[k] for k in ("overall","source_groups","exact_audit")},indent=2))
    for k,r in report["task"].items():
        a=r["verified"];print(k,"scored/varied/abstained",a["scored"],a["varied"],a["abstained"])
if __name__=="__main__":main()
