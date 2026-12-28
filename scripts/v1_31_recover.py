"""Run from the project root. Only new output directories are created."""
import json
import re
import sys
from pathlib import Path
from collections import Counter

def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))

def norm(s):
    return "results/" + s.rsplit("/results/", 1)[1] if "/results/" in s else s.removeprefix("./")

def recover(rows, reports, articles):
    aliases = {}
    info = {}
    for r in rows:
        key = r["sha256"]
        if key in info:
            raise ValueError("duplicate hash")
        info[key] = []
        r["recovery_evidence"] = info[key]
        for a in r["aliases"]:
            if aliases.setdefault(norm(a), key) != key:
                raise ValueError(a)
    def scan(x, loc, group=None, request=None):
        if isinstance(x, list):
            for i, v in enumerate(x):
                scan(v, f"{loc}[{i}]", group, request)
            return
        if not isinstance(x, dict):
            return
        for name in ("case_id", "id", "case", "case_name"):
            val = x.get(name)
            if isinstance(val, str) and val in articles:
                group = val
        request = next((x[k] for k in ("article_text","request","user_request")
                        if isinstance(x.get(k),str) and x[k].strip()), request)
        if group in articles:
            request = articles[group]
        refs = set()
        for k, v in x.items():
            if isinstance(v,str) and v.endswith(".mp4"):
                refs.add(norm(v))
            if k in ("video","video_artifact","artifact") and isinstance(v,dict):
                uri = v.get("uri")
                if isinstance(uri,str) and uri.endswith(".mp4"):
                    refs.add(norm(uri))
        ids = {aliases.get(a) for a in refs}
        if len(ids)==1 and None not in ids:
            key = next(iter(ids))
            prompts = {}
            for k in ("prompt","video_prompt","i2v_prompt"):
                if isinstance(x.get(k),str) and x[k].strip():
                    prompts[k] = x[k].strip()
            meta = x.get("metadata")
            if isinstance(meta,dict) and isinstance(meta.get("prompt"),str) and meta["prompt"].strip():
                prompts["metadata.prompt"] = meta["prompt"].strip()
            info[key].append(dict(source=loc, paths=sorted(refs), group=group,
                                  request=request, prompts=prompts))
        for k,v in x.items():
            if isinstance(v,(list,dict)) and k not in ("image","image_artifact"):
                scan(v,loc+"."+k,group,request)
    for name,obj in reports.items():
        scan(obj,name)
    for r in rows:
        ev = info[r["sha256"]]
        groups = {e["group"] for e in ev if e["group"]}
        if r.get("content_group_id"):
            groups.add(r["content_group_id"])
        requests = {e["request"] for e in ev if e["request"]}
        prompts = {p for e in ev for p in e["prompts"].values()}
        if r.get("source_prompt"):
            prompts.add(r["source_prompt"])
        r["content_group_id"] = next(iter(groups)) if len(groups)==1 else None
        r["group_candidates"] = sorted(groups)
        r["original_request"] = next(iter(requests)) if len(requests)==1 else None
        r["request_candidates"] = sorted(requests)
        r["prompt_candidates"] = sorted(prompts)
        assembled = r["video_type"]=="assembled_video"
        r["prompt_status"] = ("assembled" if assembled else "conflict" if len(prompts)>1
                              else "report_candidate" if prompts else "missing")
        r["source_prompt"] = next(iter(prompts)) if r["prompt_status"]=="report_candidate" else None
        r["needs_review"] = (len(groups)!=1 or len(requests)!=1 or
                             r["prompt_status"] in ("missing","conflict"))
    return rows

def main():
    base = Path("data/benchmark/video_quality")
    rows = [json.loads(s) for s in (base/"video_quality_v1_labeled.jsonl").read_text().splitlines() if s.strip()]
    articles = {a["id"]:a["article_text"] for a in map(json.loads,
        Path("data/benchmark/article_video/v1_23/real_multiscene_cases.jsonl").read_text().splitlines())}
    reports = {}
    errors = []
    for v in (15,16,17,18,19,21,23,24,30):
        for p in sorted(Path(f"results/v1.{v}").rglob("*.json")):
            try:
                reports[str(p)] = read(p)
            except (ValueError, OSError) as exc:
                errors.append([str(p),str(exc)])
    recover(rows,reports,articles)
    out = Path("results/v1.31/recovery_01")
    if len(sys.argv)>1:
        if not re.fullmatch(r"recovery_[0-9]+",sys.argv[1]):
            raise SystemExit("use recovery_02 etc.")
        out = out.with_name(sys.argv[1])
    out.mkdir(parents=True,exist_ok=False)
    def save(name,items):
        (out/name).write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in items),encoding="utf-8")
    save("videos.jsonl",rows)
    save("review.jsonl",({k:r[k] for k in ("video_id","video_path","group_candidates","request_candidates","prompt_candidates","prompt_status")} for r in rows if r["needs_review"]))
    summary = dict(total=len(rows),reports=len(reports),parse_errors=errors,
        prompt_status=dict(Counter(r["prompt_status"] for r in rows)),
        groups=dict(Counter(r["content_group_id"] or "unresolved" for r in rows)),
        group_conflicts=sum(len(r["group_candidates"])>1 for r in rows),
        request_candidates_unique=sum(bool(r["original_request"]) for r in rows),
        review_count=sum(r["needs_review"] for r in rows))
    data = json.dumps(summary,ensure_ascii=False,indent=2)
    (out/"summary.json").write_text(data,encoding="utf-8")
    print(data, "\n",out)

if __name__=="__main__":
    main()
