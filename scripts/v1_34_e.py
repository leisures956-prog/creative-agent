from v1_34_rubrics import RULES, jobs32, read, dump, check
import os,sys,json
from pathlib import Path
OUT=Path("results/v1.34/E")
def parse(raw,keys):
    try: obj=json.loads(raw)
    except ValueError: return None
    if not isinstance(obj,dict) or set(obj)!=set(keys): return None
    for k,item in obj.items():
        if not isinstance(item,dict) or set(item)!={"frames","visible","score"}: return None
        f,v,y=item["frames"],item["visible"],item["score"]
        if not isinstance(f,list) or any(type(i)!=int or not 1<=i<=16 for i in f): return None
        if not isinstance(v,str) or not v.strip(): return None
        if y is not None and (type(y)!=int or y not in (0,1) or not f): return None
    return obj

def expand(old):
    a=sorted(set(old))
    if len(a)!=8 or a[-1]-a[0]<15: raise ValueError(old)
    while len(a)<16:
        l,h=max(zip(a,a[1:]),key=lambda t:t[1]-t[0])
        a.append((l+h)//2)
        a.sort()
    return a

def prepare():
    import hashlib,subprocess
    jobs=jobs32()
    paths={r["video_id"]:(Path(r["video_path"]),r["sha256"]) for r in read(Path("results/v1.31/quality_review/reviewed.jsonl"))}
    for j in jobs:
        p,sha=paths[j["id"]]
        with p.open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest()!=sha: raise ValueError(p)
        old=dict(zip(j["indices"],j["B"]))
        indices=expand(j["indices"])
        extra=[i for i in indices if i not in old]
        folder=OUT/j["id"]
        folder.mkdir(exist_ok=True)
        expr="+".join(f"eq(n\\,{i})" for i in extra)
        subprocess.run(["ffmpeg","-v","error","-nostdin","-y","-i",str(p),"-map","0:v:0","-vf","select="+expr,"-vsync","0","-q:v","2",str(folder/"add%02d.jpg")],check=True)
        old.update({v:str(folder/f"add{i:02d}.jpg") for i,v in enumerate(extra,1)})
        j["indices"]=indices
        j["B"]=[old[i] for i in indices]
        if not all(Path(x).stat().st_size for x in j["B"]): raise ValueError(p)
    manifest=OUT/"blind16.jsonl"
    with manifest.open("w",encoding="utf8") as f:
        for job in jobs:
            print(dump(job),file=f)
    if read(manifest)!=jobs: raise ValueError("manifest mismatch")
    print("videos",len(jobs),"new frames",8*len(jobs),"total inputs",16*len(jobs))

def compare():
    from v1_33_agreement import stats
    jobs=read(OUT/"blind16.jsonl")
    rows=read(Path("results/v1.33/run_01/aligned.jsonl"))
    preds=read(OUT.parent/"D/full_predictions.jsonl")
    idx={p["id"]:p for p in preds}
    expected={(j["id"],k) for j in jobs for k in RULES if j["assembled"] or k!="scene_transition"}
    if len(preds)!=33 or set(idx)!={j["id"] for j in jobs} or len(rows)!=len(expected) or {(r["id"],r["dimension"]) for r in rows}!=expected: raise ValueError("missing/duplicate records")
    from v1_34_d import parse as parse8
    parsed={j["id"]:parse8(idx[j["id"]]["raw"],[k for k in RULES if j["assembled"] or k!="scene_transition"]) for j in jobs}
    ds=read(OUT/"full_predictions.jsonl")
    if len(ds)!=33 or {p["id"] for p in ds}!=set(idx): raise ValueError("D incomplete")
    di={p["id"]:p for p in ds}
    dd={j["id"]:parse(di[j["id"]]["raw"],[k for k in RULES if j["assembled"] or k!="scene_transition"]) for j in jobs}
    for r in rows:
        item=(dd[r["id"]] or {}).get(r["dimension"])
        r["E"]=item["score"] if item else "invalid"
        r["evidence"]=item
        if item: r["source_frame_indices"]=[di[r["id"]]["indices"][i-1] for i in item["frames"]]
        obj=parsed[r["id"]]
        r["D"]=obj[r["dimension"]]["score"] if obj else "invalid"
    def summary(rs):
        both=[r for r in rs if r["E"] in (0,1) and r["D"] in (0,1)]
        return {k:{a:stats(sub,a) for a in "DE"} for k,sub in [("all",rs),("paired",both)]}
    result=dict(overall=summary(rows),invalid_ids=[i for i,v in dd.items() if not v])
    for key in ("dimension","group"):
        result[key]={v:summary([r for r in rows if r[key]==v]) for v in sorted({r[key] for r in rows})}
    (OUT/"comparison.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf8")
    (OUT/"changes.jsonl").write_text("".join(dump(r)+"\n" for r in rows if r["E"]!=r["D"]),encoding="utf8")
    with (OUT/"audit.jsonl").open("w",encoding="utf8") as f:
        for r in rows:
            if r["human"]==0 or r["E"]==0: print(dump(r),file=f)
    print("invalid",result["invalid_ids"])
    for k,v in result["overall"].items():
        for arm,m in v.items(): print(k,arm,dump(m))
    for k,v in result["dimension"].items():
        print(k,[(a,m["tp"],m["fp"],m["rated"]) for a,m in v["all"].items()])
def predict(mode):
    import torch
    from PIL import Image
    from transformers import AutoProcessor,Qwen3VLForConditionalGeneration
    jobs=read(OUT/"blind16.jsonl")
    if mode=="smoke":
        jobs=[next(j for j in jobs if j["assembled"]),next(j for j in jobs if not j["assembled"])]
    model_dir=Path(os.getenv("QWEN3VL_MODEL_PATH","models/Qwen3-VL-8B-Instruct")).resolve()
    if not (model_dir/"config.json").is_file(): raise FileNotFoundError(model_dir)
    if not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable")
    processor=AutoProcessor.from_pretrained(str(model_dir),local_files_only=True)
    model=Qwen3VLForConditionalGeneration.from_pretrained(str(model_dir),local_files_only=True,
        dtype=torch.bfloat16,attn_implementation="eager",device_map={"":0}).eval()
    path=OUT/(mode+"_predictions.jsonl")
    with path.open("x",encoding="utf-8") as f:
        for job in jobs:
            for arm in ("E",):
                rules={k:v for k,v in RULES.items() if k!="scene_transition" or job["assembled"]}
                prompt=("16张图按时间排列，编号1到16。每个维度先指出可见事实及对应帧，再独立打分。"
                        "比较身份、运动或转场时引用相关的多个帧号。仅描述画面，不猜测未展示的动作。"
                        "输出一个JSON对象，键严格对应以下维度。每个值包含三个字段，按顺序为"
                        "frames（1到16整数数组），visible（20字内可见事实或无法判断的原因），score（通过1、失败0、不确定null）。"
                        "给0或1必须提供帧号。禁止布尔值和Markdown。规则："+dump(rules))
                images=[Image.open(p).convert("RGB") for p in job["B"]]
                content=[{"type":"image"} for _ in images]+[{"type":"text","text":prompt}]
                text=processor.apply_chat_template([{"role":"user","content":content}],tokenize=False,add_generation_prompt=True)
                batch=processor(text=[text],images=images,return_tensors="pt").to("cuda:0")
                with torch.inference_mode():
                    ids=model.generate(**batch,max_new_tokens=640,do_sample=False)
                raw=processor.batch_decode(ids[:,batch["input_ids"].shape[1]:],skip_special_tokens=True)[0].strip()
                valid=parse(raw,rules) is not None
                print(dump(dict(indices=job["indices"],id=job["id"],arm=arm,raw=raw,valid=valid)),file=f,flush=True)
                print(job["id"],arm,valid,raw if mode=="smoke" else "",flush=True)


if __name__=="__main__":
    OUT.mkdir(exist_ok=True,parents=True)
    mode=sys.argv[1]
    if mode=="prepare": prepare()
    elif mode=="compare": compare()
    elif mode in ("smoke","full"):
        path=OUT/(mode+"_predictions.jsonl")
        if path.exists(): raise SystemExit(f"Already exists: {path}")
        predict(mode)
    else: raise SystemExit("smoke | full | compare")
