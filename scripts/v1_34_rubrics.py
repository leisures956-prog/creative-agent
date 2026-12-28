import os,sys,json,hashlib
from pathlib import Path
from collections import Counter
OUT=Path("results/v1.34")
def read(p): return [json.loads(x) for x in p.read_text(encoding="utf8").splitlines() if x.strip()]
def dump(x): return json.dumps(x,ensure_ascii=False)
RULES={
"subject_consistency":"逐帧对照主体身份、数量、服饰和外观。无合理原因的替换、融合或增减判0。正常遮挡、出画、合理换镜不扣分。",
"action_reasonableness":"检查姿势、受力、抓握、接触及物体互动。明确穿透、悬浮或明显不可能的动作判0。不要推测创作意图。",
"motion_naturalness":"按顺序对照同一镜头的姿态和位移。明确瞬移、跳变或异常扭动判0。抽帧间隔或剪辑本身不算缺陷。",
"deformation_free":"逐帧检查脸、手指、四肢、动物轮廓和器物。任一帧明确多肢、融合、结构扭曲判0。模糊遮挡不能作为畸形证据。",
"text_free":"可见乱码、无意义字符或异常文字判0。无异常文字判1。",
"scene_transition":"只评镜头之间的衔接。明确空间、动作或叙事突兀断裂判0。正常切镜允许。看不到可判断的切换则null。"}
def jobs32():
    jobs=read(Path("results/v1.32/blind.jsonl"))
    if len(jobs)!=33 or len({j["id"] for j in jobs})!=33 or any(len(j["B"])!=8 for j in jobs): raise ValueError("blind manifest")
    return jobs
def check(raw,keys):
    try: obj=json.loads(raw)
    except ValueError: return None
    if isinstance(obj,dict) and set(obj)==set(keys) and all(v is None or (type(v)==int and v in (0,1)) for v in obj.values()): return obj
def compare():
    from v1_33_agreement import stats
    jobs=jobs32()
    rows=read(Path("results/v1.33/run_01/aligned.jsonl"))
    preds=read(OUT/"full_predictions.jsonl")
    idx={p["id"]:p for p in preds}
    expected={(j["id"],k) for j in jobs for k in RULES if j["assembled"] or k!="scene_transition"}
    if len(preds)!=33 or set(idx)!={j["id"] for j in jobs} or len(rows)!=len(expected) or {(r["id"],r["dimension"]) for r in rows}!=expected: raise ValueError("missing/duplicate records")
    parsed={j["id"]:check(idx[j["id"]]["raw"],[k for k in RULES if j["assembled"] or k!="scene_transition"]) for j in jobs}
    for r in rows:
        obj=parsed[r["id"]]
        r["C"]=obj[r["dimension"]] if obj else "invalid"
    def summary(rs):
        both=[r for r in rs if r["B"] in (0,1) and r["C"] in (0,1)]
        return {k:{a:stats(sub,a) for a in "BC"} for k,sub in [("all",rs),("paired",both)]}
    result=dict(overall=summary(rows),invalid_ids=[i for i,v in parsed.items() if not v])
    for key in ("dimension","group"):
        result[key]={v:summary([r for r in rows if r[key]==v]) for v in sorted({r[key] for r in rows})}
    (OUT/"comparison.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf8")
    (OUT/"changes.jsonl").write_text("".join(dump(r)+"\n" for r in rows if r["B"]!=r["C"]),encoding="utf8")
    print("invalid",result["invalid_ids"])
    for k,v in result["overall"].items():
        for arm,m in v.items(): print(k,arm,dump(m))
    for k,v in result["dimension"].items():
        print(k,[(a,m["tp"],m["fp"],m["rated"]) for a,m in v["all"].items()])
def predict(mode):
    import torch
    from PIL import Image
    from transformers import AutoProcessor,Qwen3VLForConditionalGeneration
    jobs=jobs32()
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
            for arm in ("C",):
                rules={k:v for k,v in RULES.items() if k!="scene_transition" or job["assembled"]}
                prompt=("按时间顺序观察所给画面。仅输出一个JSON对象，键与以下指标完全相同。"
                        "通过为1，失败为0，无法判断为null。单帧无法判断跨帧一致性、运动和转场。"
                        "不要猜测未展示的画面。指标："+dump(rules))
                images=[Image.open(p).convert("RGB") for p in job["B"]]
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
    OUT.mkdir(exist_ok=True,parents=True)
    mode=sys.argv[1]
    if mode=="compare": compare()
    elif mode in ("smoke","full"):
        path=OUT/(mode+"_predictions.jsonl")
        if path.exists(): raise SystemExit(f"Already exists: {path}")
        predict(mode)
    else: raise SystemExit("smoke | full | compare")
