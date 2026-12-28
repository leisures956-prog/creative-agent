"""Run alongside v1_40_5.py. Only train.jsonl, no tool execution or updates."""
from pathlib import Path
import os,json,statistics,hashlib,sys
from collections import defaultdict,Counter
os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",TOKENIZERS_PARALLELISM="false")
import v1_40_5 as v
from v1_40_5 import js,score,oracle,check
D=Path("results/v1.38/dpo448_nvx_rb2n")
A=D/"adapter"
S=Path("results/sft_full_qwen3_1.7b_e1")
O=Path("results/v1.40.6")
G=8
CAP=384
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding="utf8"))
def save(p,x):
    tmp=p.with_suffix(".tmp")
    tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8")
    tmp.replace(p)
def load():
    f=v.ROOT/"train.jsonl"
    h=dict((name,digest) for digest,name in (s.split("  ",1) for s in (v.ROOT/"SHA256SUMS").read_text().splitlines()))
    check(h[f.name]==sha(f),"train hash")
    data=[json.loads(s) for s in f.read_text(encoding="utf8").splitlines() if s.strip()]
    check(len({x["id"] for x in data})==196 and Counter(x["family"] for x in data)=={k:28 for k in v.FAMILIES},"size")
    pairs=defaultdict(list)
    for x in data:
        check(x["split"]=="train" and v.key(x["prompt"])==x["id"] and js(x["state"]) in x["prompt"],"state")
        pairs[x["pair"]].append(x)
    check(len(pairs)==98,"pair count")
    for a,b in pairs.values():
        check(a["family"]==b["family"] and oracle(a["state"])!=oracle(b["state"]),"pair")
    return data
def classify(text,cap,state):
    try:
        x=json.loads(text,object_pairs_hook=v.unique)
        js(x)
    except (ValueError,TypeError,RecursionError):x=None
    obj=isinstance(x,dict)
    protocol=False
    if obj and x.get("type")=="response":
        protocol=set(x)=={"type","content"} and x["content"] in ("等待确认","已完成","终止","请补充素材","请确认时长")
    elif obj and isinstance(x.get("arguments"),dict):
        a=x["arguments"];t=a.get("duration_seconds");ref=a.get("image_ref")
        protocol=(type(t)==int and 1<=t<=10 and isinstance(ref,str) and
                  ref in [z["id"] for z in state["assets"] if z["ready"]] and js(x)==js(v.call(ref,t)))
    return dict(text=text,cap=cap,obj=obj,protocol=bool(protocol and not cap),reward=score(text,state))
def metrics(groups,k):
    total=Counter(); pairs=defaultdict(list);variances=[]
    for g in groups:
        a=g["samples"][:k]
        y=[x["reward"] for x in a]
        u=[x["reward"] for x in a if x["protocol"]]
        total["correct"]+=sum(y)
        total["invalid_json_object"]+=sum(not x["obj"] for x in a)
        total["hit_cap"]+=sum(x["cap"] for x in a)
        total["protocol_outputs"]+=len(u)
        total["repeated"]+=len({x["text"] for x in a})==1
        total["mixed"]+=len(set(y))==2
        total["protocol_mixed"]+=len(set(u))==2
        total["all_zero"]+=not any(y)
        total["all_one"]+=all(y)
        variances.append(statistics.pvariance(y))
        pairs[g["pair"]].append(y)
    n=len(groups)
    both=sum(sum(x*y for x,y in zip(a,b)) for a,b in pairs.values())
    return dict(total,groups=n,outputs=n*k,accuracy=round(total["correct"]/(n*k),5),
        mixed_rate=round(total["mixed"]/n,5),protocol_mixed_rate=round(total["protocol_mixed"]/n,5),
        mean_variance=round(statistics.mean(variances),7),paired_both_correct=both,
        paired_trials=len(pairs)*k,paired_rate=round(both/(len(pairs)*k),5))
def summarize(groups):
    return {f"G{k}":dict(overall=metrics(groups,k),families={f:metrics([g for g in groups if g["family"]==f],k) for f in v.FAMILIES}) for k in (4,8)}
def run(mode):
    data=load()
    if mode=="test":
        def fake(x):
            good=js(oracle(x["state"]))
            bad=js(v.response("等待确认") if good!=js(v.response("等待确认")) else v.response("终止"))
            return dict(x,samples=[classify(t,False,x["state"]) for t in [good]*4+[bad]*4])
        z=summarize([fake(x) for x in data])
        check(z["G4"]["overall"]["all_one"]==196 and z["G8"]["overall"]["protocol_mixed"]==196 and z["G8"]["overall"]["mean_variance"]==0.25,"statistics")
        print("TEST_OK",len(data),"train prompts");return
    if mode=="smoke":
        chosen={next(x["pair"] for x in data if x["family"]==f) for f in v.FAMILIES}
        data=[x for x in data if x["pair"] in chosen]
    import torch,transformers,peft
    check(torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported(),"one BF16 GPU required")
    base=Path(read(D/"report.json")["env"]["base"])
    files=[Path(v.__file__),Path(__file__),v.ROOT/"train.jsonl",S/"tokenizer.json",S/"tokenizer_config.json",A/"adapter_config.json",A/"adapter_model.safetensors",base/"config.json"]
    cfg=dict(sha={str(f):sha(f) for f in files},torch=str(torch.__version__),transformers=transformers.__version__,peft=peft.__version__,G=G,cap=CAP,temperature=0.8,top_p=0.95,seed=42,base=str(base))
    root=O/"cache";root.mkdir(parents=True,exist_ok=True)
    mf=root/"config.json"
    if mf.exists():check(read(mf)==cfg,"cache mismatch; preserve old cache before new run")
    else:save(mf,cfg)
    groups=[];model=None
    for j,x in enumerate(data,1):
        path=root/(x["id"]+".json")
        if path.exists():
            old=read(path)
            check(old["id"]==x["id"] and len(old["samples"])==G,"cache")
            samples=[classify(r["text"],r["cap"],x["state"]) for r in old["samples"]]
        else:
            if model is None:
                tok=transformers.AutoTokenizer.from_pretrained(str(S),local_files_only=True)
                eos=tok.eos_token_id
                model=transformers.AutoModelForCausalLM.from_pretrained(str(base),local_files_only=True,torch_dtype=torch.bfloat16,device_map={"":0},attn_implementation="sdpa")
                model=peft.PeftModel.from_pretrained(model,str(A),is_trainable=False,local_files_only=True)
                model.eval()
                gen=transformers.GenerationConfig(do_sample=True,num_beams=1,num_return_sequences=G,temperature=0.8,top_p=0.95,top_k=0,max_new_tokens=CAP,eos_token_id=eos,pad_token_id=eos,use_cache=True)
            ids=torch.tensor([tok.encode(x["prompt"],add_special_tokens=False)],device="cuda")
            check(ids.shape[1]+CAP<=4096,"length")
            torch.manual_seed(42+int(x["id"][:8],16))
            with torch.inference_mode():
                out=model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),generation_config=gen)
            samples=[]
            for seq in out[:,ids.shape[1]:].tolist():
                cap=eos not in seq
                if not cap:seq=seq[:seq.index(eos)]
                text=tok.decode(seq,skip_special_tokens=False,clean_up_tokenization_spaces=False)
                samples.append(classify(text,cap,x["state"]))
        check(len(samples)==8,"sample count")
        g=dict(id=x["id"],family=x["family"],pair=x["pair"],samples=samples)
        if not path.exists():save(path,g)
        groups.append(g)
        if j%10==0 or mode=="smoke":print(j,x["family"],[r["reward"] for r in samples],flush=True)
    result=summarize(groups)
    dest=O/mode;dest.mkdir(exist_ok=True)
    save(dest/"summary.json",result)
    save(dest/"examples.json",[dict(family=g["family"],id=g["id"],expected=oracle(x["state"]),first=g["samples"][0]) for g,x in zip(groups,data)][:14])
    for key,z in result.items():
        print(key,js(z["overall"]))
        print("family mixed protocol_mixed zero one accuracy paired_rate")
        for f,r in z["families"].items():print(f,*[r[t] for t in ("mixed","protocol_mixed","all_zero","all_one","accuracy","paired_rate")])
    print("SAMPLE_OK",mode)
if __name__=="__main__":
    check(len(sys.argv)==2 and sys.argv[1] in ("test","smoke","full"),"test | smoke | full")
    run(sys.argv[1])
