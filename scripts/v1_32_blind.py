"""Run from project root. prepare uses CPU only. smoke and full load local Qwen."""
import json,sys,hashlib,subprocess,os
from pathlib import Path
from collections import Counter

OUT=Path("results/v1.32")
SRC=Path("results/v1.31/quality_review/reviewed.jsonl")
RULES={"subject_consistency":"主体身份、数量和外观稳定","action_reasonableness":"动作和物体交互符合物理常识",
       "motion_naturalness":"可见运动连贯、无异常跳变","deformation_free":"无明显肢体或物体畸变",
       "text_free":"无乱码或异常文字","scene_transition":"不同镜头之间衔接合理"}

def dump(x): return json.dumps(x,ensure_ascii=False)
def read(p): return [json.loads(s) for s in p.read_text(encoding="utf-8").splitlines() if s.strip()]
def sha(p):
    with p.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()

def prepare():
    rows=read(SRC)
    if len(rows)!=33 or len({r["sha256"] for r in rows})!=33 or not all(r["v131_reviewed"] for r in rows):
        raise ValueError("Check input dataset")
    OUT.mkdir(exist_ok=True,parents=True)
    audit=[]; jobs=[]; stats=Counter()
    fulltexts={r.get("original_request") for r in rows if r["video_type"]=="assembled_video"}-{None,""}
    for r in rows:
        p=Path(r["video_path"])
        if sha(p)!=r["sha256"]: raise ValueError(f"Hash mismatch: {p}")
        key=r["video_id"]
        if key!="video_"+r["sha256"][:16]: raise ValueError(key)
        req=r.get("original_request")
        kind=r["video_type"]
        scored=r["human_scores"]["instruction_following"] is not None
        flag=kind=="scene_segment" and bool(req) and req in fulltexts
        stats[(kind,scored,flag)]+=1
        audit.append(dict(id=key,kind=kind,request=req,prompt=r.get("source_prompt"),
                          scored=scored,same_as_assembled_request=flag))
        n=r["media"]["frame_count"]
        if not n:
            n=int(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0","-count_frames",
                "-show_entries","stream=nb_read_frames","-of","csv=p=0",str(p)],text=True).strip())
        indices=sorted({round((n-1)*j/7) for j in range(8)})
        if len(indices)!=8: raise ValueError(f"Too few frames: {p}")
        folder=OUT/"frames"/key
        folder.mkdir(exist_ok=True,parents=True)
        def extract(idx,prefix):
            expr="+".join(f"eq(n\\,{i})" for i in idx)
            subprocess.run(["ffmpeg","-v","error","-nostdin","-y","-i",str(p),"-map","0:v:0","-vf",
                "select="+expr,"-vsync","0","-q:v","2",str(folder/(prefix+"%02d.jpg"))],check=True)
            paths=[folder/f"{prefix}{i+1:02d}.jpg" for i in range(len(idx))]
            if not all(q.is_file() and q.stat().st_size for q in paths): raise ValueError(key)
            return list(map(str,paths))
        eight=extract(indices,"f")
        mid=extract([n//2],"mid")
        jobs.append(dict(id=key,assembled=kind=="assembled_video",indices=indices,A=mid,B=eight))
    for name,data in [("request_audit",audit),("blind",jobs)]:
        (OUT/(name+".jsonl")).write_text("".join(dump(x)+"\n" for x in data),encoding="utf-8")
    print("videos:",len(jobs),"frames:",9*len(jobs),"source_sha256:",sha(SRC))
    print("type | instruction_scored | same_as_assembled | count")
    for k,v in sorted(stats.items()): print(*k,v)
    for a in audit:
        if a["same_as_assembled_request"] and a["scored"]:
            print(a["id"],"prompt:",str(a["prompt"])[:65])

def predict(mode):
    import torch
    from PIL import Image
    from transformers import AutoProcessor,Qwen3VLForConditionalGeneration
    jobs=read(OUT/"blind.jsonl")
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
            for arm in ("A","B"):
                rules={k:v for k,v in RULES.items() if k!="scene_transition" or job["assembled"]}
                prompt=("按时间顺序观察所给画面。仅输出一个JSON对象，键与以下指标完全相同。"
                        "通过为1，失败为0，无法判断为null。单帧无法判断跨帧一致性、运动和转场。"
                        "不要猜测未展示的画面。指标："+dump(rules))
                images=[Image.open(p).convert("RGB") for p in job[arm]]
                content=[{"type":"image"} for _ in images]+[{"type":"text","text":prompt}]
                text=processor.apply_chat_template([{"role":"user","content":content}],tokenize=False,add_generation_prompt=True)
                batch=processor(text=[text],images=images,return_tensors="pt").to("cuda:0")
                with torch.inference_mode():
                    ids=model.generate(**batch,max_new_tokens=180,do_sample=False)
                raw=processor.batch_decode(ids[:,batch["input_ids"].shape[1]:],skip_special_tokens=True)[0].strip()
                try: obj=json.loads(raw)
                except ValueError: obj=None
                valid=isinstance(obj,dict) and set(obj)==set(rules) and all(v is None or (type(v)==int and v in (0,1)) for v in obj.values())
                print(dump(dict(id=job["id"],arm=arm,raw=raw,valid=valid)),file=f,flush=True)
                print(job["id"],arm,valid,raw[:260] if mode=="smoke" else "",flush=True)

if __name__=="__main__":
    mode=sys.argv[1] if len(sys.argv)==2 else ""
    if mode=="prepare": prepare()
    elif mode in ("smoke","full"): predict(mode)
    else: raise SystemExit("use prepare, smoke or full")
