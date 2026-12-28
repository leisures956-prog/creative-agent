"""Run from the project root. Independent single-device evaluation."""
from pathlib import Path
import os,json,sys,hashlib,math,gc,statistics
from collections import Counter
os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",TOKENIZERS_PARALLELISM="false")
S=Path("results/sft_full_qwen3_1.7b_e1")
D=Path("results/v1.38/dpo448_nvx_rb2n")
A={"Base":None,"SFT":S,"DPO":D/"adapter"}
ROOT=Path("results/v1.39")
TEST=Path("data/sft/causal_v2_1/test/causal_samples.jsonl")
DEV=Path("results/v1.37/round2/dev_candidates.jsonl")
CAP=384
def require(ok,msg):
    if not ok: raise ValueError(msg)
def dump(x): return json.dumps(x,ensure_ascii=False,sort_keys=True,allow_nan=False)
def read(p): return json.loads(p.read_text(encoding="utf8"))
def rows(p): return [json.loads(s) for s in p.read_text(encoding="utf8").splitlines() if s.strip()]
def save(p,x): p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8")
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(2**20),b""): h.update(b)
    return h.hexdigest()
def load():
    report=read(D/"report.json"); env=report["env"]
    require(report["pairs"]==448 and len(report["steps"])==56,"wrong experiment")
    base=Path(env["base"])
    require(base.is_dir() and sha(S/"adapter_model.safetensors")==env["sft_adapter_sha256"],"base/SFT")
    require(sha(Path("results/v1.38/train448/train.jsonl"))==env["train_sha256"],"train changed")
    old=read(Path("data/sft/dpo_v1_37/manifest.json"))["inputs"]
    require(sha(TEST)==old[TEST.as_posix()],"test changed")
    test=rows(TEST); dev=rows(DEV)
    require(len(test)==len({r["id"] for r in test})==134 and all(r["split"]=="test" and dump(json.loads(r["completion"]))==dump(r["completion_json"]) for r in test),"test ids/labels")
    require(Counter(x["source"] for x in dev)=={"normal":136,"hard":134},"dev size")
    require(len({(x["source"],x["record"]["id"]) for x in dev})==270 and all(x["record"]["source_split"]=="dev" for x in dev),"dev ids")
    files=[Path(__file__),D/"report.json",TEST,DEV,S/"tokenizer.json",S/"tokenizer_config.json",base/"config.json"]
    for folder in (S,D/"adapter"): files.extend([folder/"adapter_model.safetensors",folder/"adapter_config.json"])
    require(sha(files[-2])!=env["sft_adapter_sha256"],"DPO equals SFT")
    return base,test,dev,{str(p):sha(p) for p in files}

def unique(items):
    d=dict(items)
    require(len(d)==len(items),"duplicate JSON key")
    return d

def grade(r,text):
    y=r["completion_json"]
    try:
        x=json.loads(text,object_pairs_hook=unique)
        dump(x)
        valid=isinstance(x,dict)
    except ValueError: valid=False
    if not valid:x={}
    tool=y["type"]=="tool_call"
    name=tool and x.get("type")=="tool_call" and x.get("name")==y["name"]
    args=x.get("arguments"); gold=y.get("arguments",{})
    same=dump(x)==dump(y)
    z=json.loads(dump(x))
    if name and isinstance(args,dict) and args.get("image_ref")=="<runtime_image_ref>" and "image_ref" in gold:
        z["arguments"]["image_ref"]=gold["image_ref"]
    result=dict(id=r["id"],task=r["task_type"],raw=text,json_object=valid,
                exact=same,placeholder_exact=dump(z)==dump(y),tool_name=name if tool else None,
                tool_args=(name and dump(args)==dump(gold)) if tool else None,
                response_exact=same if not tool else None)
    for k in ("aspect_ratio","duration_seconds","image_ref"):
        if k in gold:
            result[k]=bool(name and isinstance(args,dict) and k in args and dump(args[k])==dump(gold[k]))
            if k=="aspect_ratio" and gold[k]=="1:1":result["square"]=result[k]
    return result

def infer(label,base,tok,tests,dev,folder):
    import torch
    from transformers import AutoModelForCausalLM,GenerationConfig
    from peft import PeftModel
    torch.manual_seed(42)
    model=AutoModelForCausalLM.from_pretrained(str(base),local_files_only=True,torch_dtype=torch.bfloat16,device_map={"":0},attn_implementation="sdpa")
    if A[label]: model=PeftModel.from_pretrained(model,str(A[label]),is_trainable=False,local_files_only=True)
    model.eval()
    eos=tok.eos_token_id
    gen=GenerationConfig(max_new_tokens=CAP,do_sample=False,num_beams=1,eos_token_id=eos,pad_token_id=eos,use_cache=True)
    def enc(s):return tok.encode(s,add_special_tokens=False)
    def score(p,a):
        ids=torch.tensor([p+a],device="cuda")
        logit=model(input_ids=ids,use_cache=False).logits[0,len(p)-1:-1].float()
        return -torch.nn.functional.cross_entropy(logit,ids[0,len(p):],reduction="sum").item()
    with torch.inference_mode():
        with (folder/(label+"_dev.jsonl")).open("w",encoding="utf8") as f:
            for n,row in enumerate(dev,1):
                r=row["record"]; p=enc(r["prompt"])
                a,b=[enc(r[k])+[eos] for k in ("chosen","rejected")]
                u,v=score(p,a),score(p,b)
                print(dump(dict(id=r["id"],source=row["source"],mutation=r.get("mutation"),chosen=u,rejected=v,
                                win=u>v,tie=u==v,mean_win=u/len(a)>v/len(b))),file=f,flush=True)
                if n%50==0:print(label,"dev",n)
        with (folder/(label+"_generation.jsonl")).open("w",encoding="utf8") as f:
            for n,r in enumerate(tests,1):
                ids=torch.tensor([enc(r["prompt"])],device="cuda")
                out=model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),generation_config=gen)[0,ids.shape[1]:].tolist()
                stopped=bool(out and out[-1]==eos)
                text=tok.decode(out[:-1] if stopped else out,skip_special_tokens=False,clean_up_tokenization_spaces=False)
                result=grade(r,text)
                result["hit_cap"]=not stopped and len(out)>=CAP
                print(dump(result),file=f,flush=True)
                if n%10==0 or len(tests)<10:print(label,"generate",n,"valid",result["json_object"],"exact",result["exact"])
    del model
    gc.collect();torch.cuda.empty_cache()

def rate(rows,key):
    vals=[r[key] for r in rows if r.get(key) is not None]
    return dict(correct=sum(vals),n=len(vals),rate=round(sum(vals)/len(vals),5) if vals else None)
def summarize(folder,tests,dev):
    allres={}; gens={}; prefs={}
    for label in A:
        g=rows(folder/(label+"_generation.jsonl")); d=rows(folder/(label+"_dev.jsonl"))
        require([r["id"] for r in g]==[r["id"] for r in tests],"generation incomplete")
        require([(r["source"],r["id"]) for r in d]==[(r["source"],r["record"]["id"]) for r in dev],"preference incomplete")
        gens[label]=g;prefs[label]=d
        metrics={k:rate(g,k) for k in ("json_object","exact","placeholder_exact","tool_name","tool_args","response_exact","aspect_ratio","square","duration_seconds","image_ref")}
        metrics["hit_cap"]=sum(r["hit_cap"] for r in g)
        metrics["tasks"]={t:rate([r for r in g if r["task"]==t],"exact") for t in sorted({r["task"] for r in g})}
        for source in ("normal","hard"):
            part=[r for r in d if r["source"]==source]
            metrics[source]=dict(win=rate(part,"win"),per_token_win=rate(part,"mean_win"),ties=sum(r["tie"] for r in part))
        allres[label]=metrics
        print(label," ".join(k+"="+str(metrics[k]["correct"])+"/"+str(metrics[k]["n"]) for k in ("exact","placeholder_exact","tool_name","tool_args","square")),"cap",metrics["hit_cap"])
        print("dev",[(s,metrics[s]["win"]) for s in ("normal","hard")])
    changes=[]; counts=Counter()
    for r,s,d in zip(tests,gens["SFT"],gens["DPO"]):
        if s["exact"]!=d["exact"]:
            kind="gain" if d["exact"] else "regression"
            counts[kind]+=1
            changes.append(dict(id=r["id"],task=r["task_type"],kind=kind,gold=r["completion_json"],SFT=s["raw"],DPO=d["raw"]))
    (folder/"changes.jsonl").write_text("".join(dump(x)+"\n" for x in changes),encoding="utf8")
    print("SFT -> DPO",dict(counts))
    save(folder/"summary.json",dict(models=allres,changes=dict(counts),generation_set="test" if len(tests)==134 else "dev_smoke"))

def main(mode):
    base,test,dev,hashes=load()
    import torch
    from transformers import AutoTokenizer
    require(torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported(),"select one BF16 GPU")
    tok=AutoTokenizer.from_pretrained(str(S),local_files_only=True)
    def length(x):return len(tok.encode(x,add_special_tokens=False))
    longest=max(length(r["prompt"])+CAP for r in test)
    maxgold=max(length(r["completion"])+1 for r in test)
    devmax=max(length(x["record"]["prompt"])+max(length(x["record"][k]) for k in ("chosen","rejected"))+1 for x in dev)
    print("test",len(test),"dev",len(dev),"max_test_total",longest,"max_gold",maxgold,"max_dev_total",devmax)
    require(maxgold<=CAP and max(longest,devmax)<=4096,"length limit, inspect first")
    if mode=="check":print("V139_CHECK_OK");return
    if mode=="smoke":
        pool=rows(Path("data/sft/causal_v2_1/dev/causal_samples.jsonl"))
        test=[next(r for r in pool if r["task_type"]==t) for t in ("poster","video","termination")]
        dev=[x for s in ("normal","hard") for x in [r for r in dev if r["source"]==s][:3]]
    folder=ROOT/mode;folder.mkdir(parents=True,exist_ok=True)
    cfg=dict(files=hashes,cap=CAP,base=str(base),torch=str(torch.__version__),mode=mode)
    manifest=folder/"config.json"
    if manifest.exists():require(read(manifest)==cfg,"inputs changed, use new results folder")
    else:save(manifest,cfg)
    for label in A:
        flag=folder/(label+".done")
        if flag.exists() and all(sha(folder/f)==h for f,h in read(flag).items()):
            print("reuse",label);continue
        infer(label,base,tok,test,dev,folder)
        save(flag,{p.name:sha(p) for p in folder.glob(label+"_*.jsonl")})
    summarize(folder,test,dev)
    print("V139_OK",folder)
if __name__=="__main__":
    require(len(sys.argv)==2 and sys.argv[1] in ("check","smoke","full"),"check | smoke | full")
    main(sys.argv[1])
