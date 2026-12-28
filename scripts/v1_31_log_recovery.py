"""Run from project root, alongside v1_31_recover.py. No GPU required."""
import ast
import json
from collections import Counter
from pathlib import Path
from v1_31_recover import norm, recover

def job(line):
    marker = "Generation job args: Namespace("
    if marker not in line or len(line)>65536:
        return {}
    try:
        node = ast.parse("Namespace("+line.split(marker,1)[1].strip(),mode="eval").body
        if not isinstance(node,ast.Call):
            return {}
        return {k.arg:k.value.value for k in node.keywords
                if isinstance(k.value,ast.Constant) and k.arg in ("prompt","save_file","image","task","base_seed")}
    except (SyntaxError,ValueError,RecursionError):
        return {}

def embedded(text):
    decoder = json.JSONDecoder()
    offset = 0
    for line in text.splitlines(keepends=True):
        if line.startswith("{"):
            try:
                obj,_ = decoder.raw_decode(text,offset)
                if isinstance(obj,dict):
                    yield obj
            except ValueError:
                pass
        offset += len(line)

def main():
    root = Path("results/v1.31")
    src = root/"recovery_01/videos.jsonl"
    rows = [json.loads(s) for s in src.read_text(encoding="utf-8").splitlines() if s.strip()]
    ids = {a:r for r in rows for a in r["aliases"]}
    if len({r["sha256"] for r in rows})!=len(rows):
        raise ValueError("duplicate hash")
    for r in rows:
        r["log_evidence"]=[]
    broken = Path("results/v1.16/wan_provider_real_smoke.json")
    text = broken.read_text(encoding="utf-8",errors="replace")
    objects = list(embedded(text))
    copies = [dict(r,source_prompt=None) for r in rows]
    recover(copies,{f"{broken}#object{i}":o for i,o in enumerate(objects)}, {})
    files = {broken}
    for version in (15,16,17,18,19,21,23,24,30):
        folder = Path(f"results/v1.{version}")
        for pattern in ("*.log","*.raw.txt","*.out"):
            files.update(folder.rglob(pattern))
    seen = 0
    for p in sorted(files):
        with p.open(encoding="utf-8",errors="replace") as f:
            for n,line in enumerate(f,1):
                j=job(line)
                if not str(j.get("task")).startswith("i2v") or not j.get("save_file") or not j.get("prompt"):
                    continue
                seen+=1
                r=ids.get(norm(j["save_file"]))
                if r is not None:
                    r["log_evidence"].append(dict(file=str(p),line=n,**j))
    added=0
    for r,c in zip(rows,copies):
        r["embedded_evidence"]=c["recovery_evidence"]
        ps=set(r["prompt_candidates"]) | set(c["prompt_candidates"])
        ps.update(j["prompt"].strip() for j in r["log_evidence"])
        ps.discard("")
        r["prompt_candidates"]=sorted(ps)
        if r["video_type"]!="assembled_video":
            if len(ps)==1:
                added+=int(r["prompt_status"]=="missing")
                r["source_prompt"]=next(iter(ps))
                r["prompt_status"]="log_candidate" if r["log_evidence"] else "report_candidate"
            else:
                r["source_prompt"]=None
                r["prompt_status"]="conflict" if ps else "missing"
        r["needs_review"]=bool(r["needs_review"] or r["prompt_status"]=="conflict" or r["embedded_evidence"])
    out=root/"recovery_02"
    out.mkdir(exist_ok=False)
    def save(name,items):
        (out/name).write_text("".join(json.dumps(x,ensure_ascii=False)+"\n" for x in items),encoding="utf-8")
    save("videos.jsonl",rows)
    save("review.jsonl",[r for r in rows if r["needs_review"]])
    summary=dict(total=len(rows),files_scanned=len(files),jobs_seen=seen,embedded_objects=len(objects),
                 new_unique_candidates=added,status=dict(Counter(r["prompt_status"] for r in rows)),
                 review_count=sum(r["needs_review"] for r in rows))
    s=json.dumps(summary,indent=2)
    (out/"summary.json").write_text(s,encoding="utf-8")
    print(s)
    for r in rows:
        if r["needs_review"]:
            print(r["video_path"],r["prompt_status"],r["content_group_id"] or "?", "request="+str(bool(r["original_request"])))

if __name__=="__main__":
    main()
