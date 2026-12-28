"""Run from the project root. No training data are exported here."""
from pathlib import Path
from collections import Counter, defaultdict
from itertools import combinations
import re, json, hashlib, math, unicodedata

ROOT=Path("data/sft")
SIZES={"train":(630,140),"dev":(136,31),"test":(134,29)}
PREF={"normal":"preference_v1/creative_policy_pairs.jsonl",
      "hard":"preference_hard_v1/creative_policy_hard_pairs.jsonl"}
STEP=re.compile(r"(trace_v2_\d+)_step_(\d+)")
def trace(s):
    m=STEP.fullmatch(str(s))
    return m[1] if m else None

def norm(s):
    s=unicodedata.normalize("NFKC",s)
    s=re.sub(r"reference_\d+\.png","<runtime_image_ref>",s)
    return re.sub(r"\s+"," ",s).strip()

def user(p):
    m=re.search(r"(?m)^\[USER\][ \t]*\r?\n(.*?)(?=\r?\n\[[A-Z_]+(?: [^\]]*)?\]|\Z)",p,re.S)
    return norm(m[1]) if m else ""

def canon(s):
    try: return json.dumps(json.loads(s),sort_keys=True,ensure_ascii=False,separators=(",",":"))
    except ValueError: return s.strip()

def make_index(rows):
    by=defaultdict(set)
    for i,r in rows.items():
        by["id",i].add(i)
        by["trace",trace(i)].add(i)
        by["prompt",r["prompt"]].add(i)
        by["normalized_prompt",norm(r["prompt"])].add(i)
        u=user(r["prompt"])
        if u: by["user",u].add(i)
    return by

def overlaps(a,b):
    return [dict(kind=k[0],left=sorted(a[k]),right=sorted(b[k])) for k in sorted(a.keys() & b.keys())]

def valid_obj(s):
    try:
        x=json.loads(s)
        return isinstance(x,dict) and bool(x.get("type")) and (x["type"]!="tool_call" or
            (isinstance(x.get("name"),str) and bool(x["name"].strip()) and isinstance(x.get("arguments"),dict)))
    except ValueError: return False

def clean(pairs,dev,other):
    issues=defaultdict(set)
    warning=defaultdict(set)
    keys=defaultdict(list)
    byid=defaultdict(list)
    for j,(kind,r) in enumerate(pairs):
        i=r.get("id")
        q,a,b=(r.get(k) for k in ("prompt","chosen","rejected"))
        bad=issues[j]
        if r.get("source_split")!="dev": bad.add("wrong_split")
        if not trace(i) or i not in dev: bad.add("not_dev_id")
        if not all(isinstance(s,str) and s.strip() for s in (q,a,b)):
            bad.add("empty_or_wrong_type")
            continue
        if i in dev:
            if q!=dev[i]["prompt"]: bad.add("prompt_differs_from_dev")
            if dev[i].get("task_type") and r.get("task_type")!=dev[i]["task_type"]: bad.add("task_mismatch")
        for split,idx in other.items():
            for field,value in (("id",i),("trace",trace(i)),("normalized_prompt",norm(q)),("user",user(q))):
                if value and (field,value) in idx: bad.add(split+"_"+field+"_overlap")
        if not user(q): bad.add("unparsed_user")
        if not valid_obj(a): bad.add("chosen_schema_review")
        if canon(a)==canon(b): bad.add("identical")
        if kind=="normal":
            scores=[r.get(k+"_rubric_score") for k in ("chosen","rejected")]
            if not all(type(v) in (float,int) and math.isfinite(v) for v in scores) or not scores[0]>scores[1]:
                bad.add("bad_score_margin")
            if not valid_obj(b): warning[j].add("free_text_or_bad_rejected")
        else:
            if not r.get("mutation"): bad.add("missing_mutation")
            if not valid_obj(b): warning[j].add("hard_rejected_schema_review")
        keys[q,canon(a),canon(b)].append(j)
        byid[i].append(j)
    for js in byid.values():
        if len({(pairs[j][1]["prompt"],canon(pairs[j][1]["chosen"])) for j in js})>1:
            for j in js: issues[j].add("same_id_inconsistent")
    for (q,a,b),js in keys.items():
        if a!=b and (q,b,a) in keys:
            for j in js: issues[j].add("reverse_conflict")
        good=[j for j in js if not issues[j]]
        for j in good[1:]: issues[j].add("duplicate")
    return issues,warning

def main():
    hashes={}
    def read(rel):
        p=ROOT/rel
        data=p.read_bytes()
        hashes[str(p)]=hashlib.sha256(data).hexdigest()
        rows=[json.loads(line) for line in data.decode("utf-8-sig").splitlines() if line.strip()]
        if not all(isinstance(r,dict) for r in rows): raise ValueError(str(p))
        return rows
    out=Path("results/v1.37/round2")
    out.mkdir(parents=True,exist_ok=True)
    def write(name,rows):
        with (out/name).open("w",encoding="utf8") as f:
            for r in rows: print(json.dumps(r,ensure_ascii=False),file=f)
    splits={}
    idx={}
    stats={}
    blockers=[]
    for s,(n,t) in SIZES.items():
        rows=read(f"causal_v2_1/{s}/causal_samples.jsonl")
        refs=read(f"v2_1/{s}/creative_tool_traces_v2_1.jsonl")
        if not rows or not refs: raise ValueError("empty "+s)
        print(s,"causal fields",list(rows[0]),"trace fields",list(refs[0]))
        if not all(trace(r.get("id")) and isinstance(r.get("prompt"),str) and r["prompt"].strip() for r in rows):
            raise ValueError("Unexpected causal schema: "+str({k:str(v)[:45] for k,v in rows[0].items()}))
        split={r["id"]:r for r in rows}
        if len(split)!=len(rows): raise ValueError("duplicate causal IDs "+s)
        splits[s]=split
        idx[s]=make_index(split)
        traces={trace(i) for i in split}
        ids=[r.get("id") or r.get("trace_id") or r.get("trajectory_id") for r in refs]
        info=dict(rows=len(rows),traces=len(traces),source_rows=len(refs),
                  trace_match=len(set(ids))==len(ids) and traces==set(ids),
                  unparsed_user=sum(not user(r["prompt"]) for r in rows),
                  split_mismatch=sum(r.get("split",s)!=s or r.get("source_split",s)!=s for r in rows))
        stats[s]=info
        if (len(rows),len(traces))!=(n,t) or not info["trace_match"] or info["unparsed_user"] or info["split_mismatch"]:
            blockers.append("verify_"+s)
    overlaps_all=[]
    for a,b in combinations(SIZES,2):
        for row in overlaps(idx[a],idx[b]):
            overlaps_all.append(dict(splits=[a,b],**row))
    if overlaps_all: blockers.append("inspect_split_overlaps")
    write("overlaps.jsonl",overlaps_all)
    pairs=[]
    ids={}
    for kind,path in PREF.items():
        rows=read(path)
        ids[kind]={r.get("id") for r in rows}
        if ids[kind]!=set(splits["dev"]) or len(rows)!=136: blockers.append("verify_"+kind+"_ids")
        pairs.extend((kind,r) for r in rows)
    issues,warnings=clean(pairs,splits["dev"],{s:idx[s] for s in ("train","test")})
    kept=[]
    excluded=[]
    notes=[]
    for j,(kind,r) in enumerate(pairs):
        obj=dict(source=kind,record=r)
        if issues[j]:
            excluded.append(dict(**obj,reasons=sorted(issues[j])))
        else: kept.append(obj)
        if warnings[j]: notes.append(dict(id=r.get("id"),source=kind,flags=sorted(warnings[j])))
    write("dev_candidates.jsonl",kept)
    write("quarantine.jsonl",excluded)
    write("warnings.jsonl",notes)
    result=dict(splits=stats,overlap_groups=dict(Counter(r["kind"] for r in overlaps_all)),
                shared_pair_ids=len(ids["normal"] & ids["hard"]),input_pairs=len(pairs),
                dev_candidates=dict(Counter(o["source"] for o in kept)),
                candidate_decisions=len({o["record"]["id"] for o in kept}),
                quarantined=len(excluded),reasons=dict(Counter(x for o in excluded for x in o["reasons"])),
                warnings=dict(Counter(x for o in notes for x in o["flags"])),
                split_review=blockers,training_pairs_exported=0)
    print(json.dumps(result,indent=2))
    (out/"summary.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    (out/"inputs.sha256").write_text("".join(f"{h}  {p}\n" for p,h in hashes.items()),encoding="utf8")

if __name__=="__main__": main()
