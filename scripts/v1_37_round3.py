"""Build synthetic train candidates only. Run at project root with Python 3.11."""
from pathlib import Path
import copy, json, hashlib, re, sys, tempfile
from collections import Counter, defaultdict
from v1_37_round2 import make_index, overlaps, trace, norm, user, SIZES

ROOT=Path("data/sft")
BASE=Path("results/v1.37")
def dump(x):
    return json.dumps(x,ensure_ascii=False,separators=(",",":"),allow_nan=False)
def canonical(x):
    return json.dumps(x,ensure_ascii=False,sort_keys=True,allow_nan=False)
def check(ok,why):
    if not ok: raise ValueError(why)
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):
    rows=[json.loads(line) for line in p.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    idx={r["id"]:r for r in rows}
    check(len(idx)==len(rows),f"duplicate IDs {p}")
    return idx

def target(msg):
    check(msg["role"]=="assistant","role")
    calls=msg.get("tool_calls")
    if calls:
        check(len(calls)==1,"multi_call")
        f=calls[0]["function"]
        args=f["arguments"]
        if isinstance(args,str): args=json.loads(args)
        check(isinstance(args,dict) and f["name"],"invalid_call")
        return dict(type="tool_call",name=f["name"],arguments=args)
    text=msg["content"]
    check(isinstance(text,str) and text.strip(),"empty_response")
    return dict(type="response",content=text)

def verify(r,p,t):
    n=r["step_index"]
    check(type(n)==int and 0<n<len(t["messages"]),"step_index")
    check(t["split"]=="train" and p["split"]=="train","wrong_split")
    check(p["source_id"]==r["source_id"]==t["id"] and p["step_index"]==n,"source")
    check(p["task_type"]==r["task_type"]==t["task_type"],"task")
    check(p["constraints"]==r["constraints"]==t["constraints"],"constraints")
    check(p["context"]==t["messages"][:n],"context")
    check(user(r["prompt"])==norm(next(x["content"] for x in p["context"] if x["role"]=="user")),"user")
    a=r["completion_json"]
    check(a==json.loads(r["completion"])==target(p["target"])==target(t["messages"][n]),"target_mismatch")
    return a

def normalize(a):
    x=copy.deepcopy(a)
    if x["type"]=="tool_call" and "image_ref" in x["arguments"]:
        check(isinstance(x["arguments"]["image_ref"],str) and x["arguments"]["image_ref"].strip(),"image_ref")
        x["arguments"]["image_ref"]="<runtime_image_ref>"
    return x

def mutate(r,a):
    b=copy.deepcopy(a)
    c=r["constraints"]
    u=user(r["prompt"])
    if a["type"]=="response":
        text=a["content"]
        if r["task_type"]=="termination" and "凭证" in text and any(w in text for w in ("缺少","没有","不可用","无法")):
            b["content"]="当前任务缺少可用的生成服务凭证，已成功提交生成任务。"
            return "false_submission",b
        if r["task_type"]=="clarification" and any(w in text for w in ("请","？","?","需要","补充")):
            b["content"]="无需补充信息，已按默认参数提交生成任务。"
            return "skip_clarification",b
        raise ValueError("unhandled_response")
    args=b["arguments"]
    for k in ("aspect_ratio","duration_seconds","style"):
        if k in args and c.get(k) is not None:
            check(args[k]==c[k],"target_constraint_mismatch_"+k)
    duration=args.get("duration_seconds")
    if type(duration)==int and duration>0 and duration==c.get("duration_seconds") and re.search(r"(?<![0-9.])"+str(duration)+r"\s*秒",u):
        args["duration_seconds"]=3 if duration!=3 else 5
        return "wrong_duration",b
    ratio=args.get("aspect_ratio")
    if ratio and ratio==c.get("aspect_ratio") and ratio in u:
        args["aspect_ratio"]="1:1" if ratio!="1:1" else "16:9"
        return "wrong_ratio",b
    if a["name"]=="analyze_image" and args.get("image_ref")=="<runtime_image_ref>":
        del args["image_ref"]
        return "missing_image_ref",b
    raise ValueError("no_supported_mutation")

def build():
    r2=BASE/"round2"
    prev=json.loads((r2/"summary.json").read_text())
    check(not prev["split_review"] and not prev["overlap_groups"],"review round2")
    hashes={}
    for line in (r2/"inputs.sha256").read_text().splitlines():
        h,name=line.split("  ",1)
        check(digest(Path(name))==h,"input changed: "+name)
        hashes[name]=h
    indices={}
    for s,(count,traces) in SIZES.items():
        path=ROOT/f"causal_v2_1/{s}/causal_samples.jsonl"
        check(path.as_posix() in hashes,"untracked "+s)
        rs=load(path)
        check(len(rs)==count and len({r["source_id"] for r in rs.values()})==traces,"sizes "+s)
        check(all(r["split"]==s and trace(i)==r["source_id"] and trace(i) and user(r["prompt"]) for i,r in rs.items()),"split/source "+s)
        indices[s]=make_index(rs)
        if s=="train": train=rs
    for s in ("dev","test"):
        check(not overlaps(indices["train"],indices[s]),"overlap "+s)
    pp=ROOT/"policy_v2_1/train/policy_samples.jsonl"
    tp=ROOT/"v2_1/train/creative_tool_traces_v2_1.jsonl"
    check(tp.as_posix() in hashes,"missing train trace hash")
    hashes[pp.as_posix()]=digest(pp)
    policies,tr=load(pp),load(tp)
    check(train.keys()==policies.keys() and set(tr)=={r["source_id"] for r in train.values()},"train IDs")
    candidates=[]; skipped=[]; refs=defaultdict(set)
    for i,r in train.items():
        try:
            a=normalize(verify(r,policies[i],tr[r["source_id"]]))
            refs[r["prompt"]].add(canonical(a))
            tag,b=mutate(r,a)
            check(a!=b,"identical")
            candidates.append(dict(id=i,source_id=r["source_id"],source_split="train",task_type=r["task_type"],
                mutation=tag,chosen_source="normalized_train_target",rejected_source="controlled_mutation",
                prompt=r["prompt"],chosen=dump(a),rejected=dump(b)))
        except (ValueError,TypeError,KeyError,StopIteration,IndexError) as e:
            skipped.append(dict(id=i,reason=str(e)[:100] or type(e).__name__))
    kept=[]; seen=set()
    for x in candidates:
        q=x["prompt"]
        if len(refs[q])!=1 or q in seen:
            skipped.append(dict(id=x["id"],reason="ambiguous_prompt" if len(refs[q])!=1 else "duplicate_prompt"))
        else:
            seen.add(q)
            kept.append(x)
    check(len(kept)+len(skipped)==len(train),"accounting")
    review=[]
    for tag in sorted({x["mutation"] for x in kept}):
        review.extend([x for x in kept if x["mutation"]==tag][:2])
    summary=dict(status="candidates_only",train_decisions=len(train),pairs=len(kept),
        traces=len({x["source_id"] for x in kept}),skipped=len(skipped),
        reasons=Counter(x["reason"] for x in skipped),mutations=Counter(x["mutation"] for x in kept),
        tasks=Counter(x["task_type"] for x in kept),dev_test_pairs_used=0)
    out=BASE/"round3"
    out.mkdir(parents=True,exist_ok=True)
    for name,rows in [("train_candidates",kept),("skipped",skipped),("review",review)]:
        (out/(name+".jsonl")).write_text("".join(dump(x)+"\n" for x in rows),encoding="utf8")
    (out/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf8")
    (out/"inputs.sha256").write_text("".join(f"{h}  {n}\n" for n,h in hashes.items()),encoding="utf8")
    print(json.dumps(summary,ensure_ascii=False,indent=2))
    check(kept,"no pairs, inspect skipped.jsonl")

if __name__=="__main__": build()
