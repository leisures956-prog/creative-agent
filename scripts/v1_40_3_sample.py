"""Diagnostic sampling, train only. Run from project root, alongside v1_40.py."""
import os,sys,hashlib,json,random,statistics
from pathlib import Path
from collections import Counter
os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",TOKENIZERS_PARALLELISM="false")
import v1_40 as v
from v1_40 import T,rows,parse,reward,dump,require
OUT=Path("results/v1.40.3")
D=Path("results/v1.38/dpo448_nvx_rb2n")
A=D/"adapter"
S=Path("results/sft_full_qwen3_1.7b_e1")
C=Path("data/sft/causal_v2_1/train/causal_samples.jsonl")
G=4
CAP=384
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding="utf8"))
def save(p,x):
    tmp=p.with_suffix(".tmp")
    tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8")
    tmp.replace(p)
def data():
    report=read(D/"report.json")
    require(sha(T/"train.jsonl")==report["env"]["train_sha256"],"training data changed")
    for line in (T/"SHA256SUMS").read_text().splitlines():
        h,f=line.split("  ",1);v.verify(T/f,h)
    v.verify(C,read(Path("data/sft/dpo_v1_37/manifest.json"))["inputs"][str(C)])
    orig={x["id"]:x for x in rows(C)}
    train=rows(T/"train.jsonl"); meta=rows(T/"provenance.jsonl")
    require(len(train)==len(meta)==len({x["id"] for x in meta})==448,"size")
    items=[]
    for n,(x,m) in enumerate(zip(train,meta),1):
        r=orig[m["id"]]
        require(r["split"]=="train" and m["line"]==n and r["prompt"]==x["prompt"],"alignment")
        y=parse(x["chosen"]);z=r["completion_json"]
        require(y and reward(x["chosen"],y)==1,"chosen")
        items.append(dict(id=m["id"],task=m["task_type"],mutation=m["mutation"],gold=y,original=z,prompt=x["prompt"]))
    random.Random(42).shuffle(items)
    return items,Path(report["env"]["base"])
def inspect_one(item,text,cap):
    y=item["gold"]; z=item["original"]; x=parse(text)
    errors=v.diff(x,y)
    has_ref="image_ref" in y.get("arguments",{})
    a=x.get("arguments") if x else None
    ref=a.get("image_ref") if isinstance(a,dict) else None
    if not has_ref: kind="na"
    elif not ref:kind="missing"
    elif ref=="<runtime_image_ref>":kind="placeholder"
    elif ref==z["arguments"]["image_ref"]:kind="original"
    else:kind="other"
    score=reward(text,y)
    return dict(text=text,cap=cap,valid=x is not None,score=score,ref=kind,errors=errors,
        exact_original=x is not None and dump(x)==dump(z),
        gold_ref_visible=has_ref and str(z["arguments"]["image_ref"]) in item["prompt"])
def group(item,outputs):
    require(len(outputs)==G,"group")
    samples=[inspect_one(item,*o) for o in outputs]
    scores=[r["score"] for r in samples]
    clean=[r["score"] for r in samples if not r["cap"] and r["valid"]]
    structural=[s for s in clean if s>=0]
    return dict(id=item["id"],mutation=item["mutation"],task=item["task"],samples=samples,
        unique=len({r["text"] for r in samples}),variance=statistics.pvariance(scores),
        varied=len(set(scores))>1,valid_varied=len(set(clean))>1,
        nonnegative_varied=len(set(structural))>1,all_one=min(scores)==1,all_minus_one=max(scores)==-1)
def summary(groups):
    sam=[r for g in groups for r in g["samples"]]
    n=len(groups)
    return dict(groups=n,outputs=len(sam),mean_variance=round(statistics.mean(g["variance"] for g in groups),6),
        varied_rate=round(sum(g["varied"] for g in groups)/n,4),
        **{k:sum(g[k] for g in groups) for k in ("varied","valid_varied","nonnegative_varied","all_one","all_minus_one")},
        repeated_groups=sum(g["unique"]==1 for g in groups),
        invalid=sum(not r["valid"] for r in sam),cap=sum(r["cap"] for r in sam),
        original_exact_penalized=sum(r["exact_original"] and r["score"]<0 for r in sam),
        ref_counts=Counter(r["ref"] for r in sam),
        rewards=Counter(str(round(r["score"],4)) for r in sam))
def main(mode):
    items,base=data()
    if mode=="smoke":
        items=[next(x for x in items if x["mutation"]==k) for k in sorted({i["mutation"] for i in items})]
    import torch, transformers, peft
    require(torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported(),"select one BF16 GPU")
    root=OUT/mode
    root.mkdir(exist_ok=True,parents=True)
    tok=transformers.AutoTokenizer.from_pretrained(str(S),local_files_only=True)
    eos=tok.eos_token_id
    cfg=dict(base=str(base),torch=str(torch.__version__),transformers=transformers.__version__,peft=peft.__version__,
             temperature=0.8,top_p=0.95,top_k=0,seed=42,group=G,cap=CAP,
             sha={str(p):sha(p) for p in (A/"adapter_model.safetensors",A/"adapter_config.json",S/"tokenizer.json",S/"tokenizer_config.json",T/"train.jsonl",T/"provenance.jsonl",C,Path(v.__file__),Path(__file__))})
    mf=root/"config.json"
    if mf.exists():require(read(mf)==cfg,"config changed, archive old run first")
    else:save(mf,cfg)
    model=None; groups=[]
    for j,item in enumerate(items,1):
        i=item["id"]; path=root/(i+".json")
        if path.exists():
            old=read(path); require(old["id"]==i,"resume")
            outputs=[(r["text"],r["cap"]) for r in old["samples"]]
        else:
            if model is None:
                model=transformers.AutoModelForCausalLM.from_pretrained(str(base),local_files_only=True,
                    torch_dtype=torch.bfloat16,device_map={"":0},attn_implementation="sdpa")
                model=peft.PeftModel.from_pretrained(model,str(A),is_trainable=False,local_files_only=True)
                model.eval()
                gen=transformers.GenerationConfig(do_sample=True,num_beams=1,num_return_sequences=G,
                    temperature=cfg["temperature"],top_p=cfg["top_p"],top_k=0,max_new_tokens=CAP,
                    use_cache=True,eos_token_id=eos,pad_token_id=eos)
            torch.manual_seed(42+int(hashlib.sha256(i.encode()).hexdigest()[:8],16))
            ids=torch.tensor([tok.encode(item["prompt"],add_special_tokens=False)],device="cuda")
            require(ids.shape[1]+CAP<=4096,"context")
            with torch.inference_mode():
                out=model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),generation_config=gen)
            outputs=[]
            for seq in out[:,ids.shape[1]:].tolist():
                capped=eos not in seq
                if not capped:seq=seq[:seq.index(eos)]
                outputs.append((tok.decode(seq,skip_special_tokens=False,clean_up_tokenization_spaces=False),capped))
        g=group(item,outputs);groups.append(g)
        if not path.exists():save(path,g)
        if mode=="smoke" or j%20==0:print(j,i,[r["score"] for r in g["samples"]],flush=True)
    result={"overall":summary(groups)}
    for k in ("task","mutation"):
        result[k]={t:summary([g for g in groups if g[k]==t]) for t in sorted({g[k] for g in groups})}
    save(root/"summary.json",result)
    print(json.dumps(result["overall"],indent=2))
    for k,r in result["mutation"].items():print(k,"groups/varied/valid_varied/nonnegative_varied",r["groups"],r["varied"],r["valid_varied"],r["nonnegative_varied"])
    print("SAMPLING_OK",root)
if __name__=="__main__":
    require(len(sys.argv)==2 and sys.argv[1] in ("smoke","full"),"smoke | full")
    main(sys.argv[1])
