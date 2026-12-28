"""Read-only input inventory and exploratory pair audit. Python 3.11+."""
from pathlib import Path
from collections import Counter, defaultdict
from itertools import combinations
import hashlib, json, re, sys

OUT = Path("results/v1.37")
def canon(x):
    if isinstance(x,str):
        x=x.strip()
        if x.startswith(("{","[")):
            try: x=json.loads(x)
            except ValueError: pass
    return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(",",":"))

def pick(r,*names):
    for obj in [r,r.get("metadata"),r.get("meta")]:
        if isinstance(obj,dict):
            for k in names:
                if obj.get(k) is not None: return obj[k]

def split(p,r):
    names={"train":"train","training":"train","valid":"dev","validation":"dev","val":"dev","dev":"dev","test":"test"}
    raw=pick(r,"split","dataset_split","source_split")
    if raw is not None: return names.get(str(raw).lower(),"unknown")
    tags={names[w] for w in re.findall("[a-z]+",p.as_posix().lower()) if w in names}
    return next(iter(tags)) if len(tags)==1 else "unknown"

def read(p):
    with p.open(encoding="utf-8-sig") as f:
        if p.suffix==".jsonl":
            for n,line in enumerate(f,1):
                if not line.strip(): continue
                try: yield n,json.loads(line)
                except ValueError: yield n,None
        else:
            x=json.load(f)
            if isinstance(x,dict):
                for k in ("pairs","data","rows","examples","records","samples","trajectories"):
                    if isinstance(x.get(k),list):
                        x=x[k]
                        break
            yield from enumerate(x if isinstance(x,list) else [x],1)

def audit(paths):
    by=defaultdict(list)
    files={}
    issues=[]
    samples=[]
    for p in paths:
        name=p.as_posix()
        hinted=bool(re.search("pref|dpo|chosen|pair",name,re.I)) and "report" not in name
        stats=Counter()
        fields=set()
        records=[]
        with p.open("rb") as f: digest=hashlib.file_digest(f,"sha256").hexdigest()
        try:
            for n,r in read(p):
                stats["rows"]+=1
                loc=f"{name}:{n}"
                if not isinstance(r,dict):
                    stats["bad_record"]+=1
                    issues.append(["bad_record",loc])
                    continue
                fields.update(r)
                s=split(p,r)
                stats[s]+=1
                pair=hinted or "chosen" in r or "rejected" in r
                t=pick(r,"trajectory_id","trace_id","traj_id","source_trajectory_id","source_trace_id")
                q=pick(r,"prompt","messages","context","input","history")
                a,b=r.get("chosen"),r.get("rejected")
                if q is None and isinstance(a,list) and isinstance(b,list) and len(a)>1 and a[:-1]==b[:-1]:
                    q,a,b=a[:-1],a[-1],b[-1]
                triple=None
                if pair:
                    stats["candidate"]+=1
                    if stats["candidate"]<=2: samples.append([loc,r])
                    if any(not isinstance(x,(str,dict,list)) or not x or not str(x).strip() for x in (q,a,b)):
                        stats["missing_or_unsupported"]+=1
                        issues.append(["missing_or_unsupported",loc])
                    elif canon(a)==canon(b):
                        stats["identical"]+=1
                        issues.append(["identical",loc])
                    else:
                        stats["comparable"]+=1
                        triple=tuple(map(canon,(q,a,b)))
                        task=pick(r,"task_type","task","category","error_type")
                        if isinstance(task,str): stats["task:"+task[:60]]+=1
                if t is not None: stats["with_trace_id"]+=1
                if q: stats["with_prompt"]+=1
                records.append((loc,s,pair,t,q,triple))
        except (ValueError,UnicodeError) as e:
            stats["parse_error"]+=1
            issues.append(["parse_error",name,str(e)[:100]])
        files[name]=dict(counts=dict(stats),fields=sorted(fields),sha256=digest)
        for loc,s,pair,t,q,triple in records:
            if t is not None and str(t).strip(): by["trace",str(t)].append((loc,s,pair))
            if q: by["prompt",canon(q)].append((loc,s,pair))
            if triple: by["pair",triple].append((loc,s,pair))
    for (kind,key),lst in by.items():
        if kind=="pair":
            if len(lst)>1: issues.append(["duplicate_group",[v[0] for v in lst]])
            q,a,b=key
            rev=by.get(("pair",(q,b,a)))
            if a<b and rev: issues.append(["reversed_preference",[v[0] for v in lst+rev]])
        if any(v[2] for v in lst):
            known={v[1] for v in lst}-{"unknown"}
            if len(known)>1 and any(v[2] and v[1]!="unknown" for v in lst):
                issues.append(["cross_split_"+kind,[(v[0],v[1]) for v in lst]])
            if any(v[1]=="unknown" and v[2] for v in lst) and known & {"dev","test"}:
                issues.append(["unknown_vs_holdout_"+kind,[(v[0],v[1]) for v in lst]])
    return files,issues,samples

def main():
    if not Path("data").is_dir(): sys.exit("Run from project root")
    OUT.mkdir(parents=True,exist_ok=True)
    roots=[Path("data"),Path("results/v1.10"),Path("results/v1.11")]
    if len(sys.argv)>1: paths=[Path(v) for v in sys.argv[1:]]
    else:
        paths=[]
        for root in roots:
            for p in root.rglob("*.json*"):
                if not p.is_file() or p.suffix not in (".json",".jsonl"): continue
                if "external" in p.parts or "benchmark" in p.parts: continue
                if p.stat().st_size>64*1024**2: print("SKIP large",p); continue
                if p.suffix==".jsonl" or re.search("pref|dpo|pair|train|test|valid|dev|sft|traj",str(p),re.I): paths.append(p)
    files,issues,samples=audit(sorted(set(paths)))
    summary=dict(files=len(files),pair_candidates=sum(f["counts"].get("candidate",0) for f in files.values()),
                 issue_groups_or_rows=dict(Counter(v[0] for v in issues)),status="requires_review")
    for name,obj in [("inventory",files),("summary",summary)]:
        (OUT/(name+".json")).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding="utf8")
    for name,rows in [("issues",issues),("samples",samples)]:
        with (OUT/(name+".jsonl")).open("w",encoding="utf8") as f:
            for r in rows: print(json.dumps(r,ensure_ascii=False),file=f)
    for name,f in files.items():
        c=f["counts"]
        if c.get("candidate") or c.get("with_trace_id") or re.search("pref|dpo|sft|traj|train|test|valid",name,re.I):
            print(name,{k:v for k,v in c.items() if not k.startswith("task:")})
            if c.get("candidate"): print("  fields",",".join(f["fields"])[:240])
    print(json.dumps(summary,indent=2))
if __name__=="__main__": main()
