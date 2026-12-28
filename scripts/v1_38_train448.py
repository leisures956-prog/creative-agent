"""Single GPU DPO one epoch from original SFT. Python 3.10+."""
import os, sys, json, hashlib, math, inspect, tempfile
from pathlib import Path
from collections import Counter
from importlib.metadata import version, PackageNotFoundError
os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
D=Path("data/sft/dpo_v1_37")
S=Path("results/sft_full_qwen3_1.7b_e1")
O=Path("results/v1.38")
def check(ok,msg):
    if not ok: raise RuntimeError(msg)
def read(p): return json.loads(p.read_text(encoding="utf8"))
def rows(p): return [json.loads(s) for s in p.read_text(encoding="utf8").splitlines() if s.strip()]
def save(p,x): p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding="utf8")
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def audit():
    hashes={}
    for line in (D/"SHA256SUMS").read_text().splitlines():
        h,f=line.split("  ",1)
        check(sha(D/f)==h,"changed "+f)
        hashes[f]=h
    check(set(hashes)=={"train.jsonl","manifest.json","provenance.jsonl"},"manifest files")
    data=rows(D/"train.jsonl"); meta=rows(D/"provenance.jsonl")
    check(len(data)==len(meta)==462 and len({m["id"] for m in meta})==462,"count")
    flags=[]; groups={}
    for n,(x,m) in enumerate(zip(data,meta),1):
        check(m["line"]==n and set(x)=={"chosen","rejected","prompt"},"line "+str(n))
        a,b=[json.loads(x[k]) for k in ("chosen","rejected")]
        check(a!=b,"tie")
        t=a.get("arguments",{}).get("duration_seconds")
        if t is not None and (type(t)!=int or not 1<=t<=10):
            flags.append(dict(**m,chosen_seconds=t,rejected_seconds=b["arguments"].get("duration_seconds")))
            continue
        if m["task_type"]!="video_repair":
            groups.setdefault(m["mutation"],[]).append((m,x))
    return hashes,data,meta,flags

def prepare(mode):
    hashes,data,meta,flags=audit()
    check(len(flags)==14 and all(f["task_type"]=="video_repair" and f["mutation"]=="wrong_duration" and f["chosen_seconds"]>10 for f in flags),"unexpected flags")
    check(flags==read(O/"duration_flags.json"),"smoke flag mismatch")
    bad={f["id"] for f in flags}
    keep=[(m,x) for m,x in zip(meta,data) if m["id"] not in bad]
    check(len(keep)==448 and len({m["source_id"] for m,x in keep})==140,"coverage")
    counts=Counter(m["mutation"] for m,x in keep)
    check(counts==dict(wrong_ratio=273,wrong_duration=35,missing_image_ref=126,false_submission=7,skip_clarification=7),"mutation counts")
    dst=O/"train448"
    def encode(rs): return "".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rs).encode()
    files={"train.jsonl":encode(x for m,x in keep),"excluded.jsonl":encode(flags),
           "provenance.jsonl":encode(dict(m,original_line=m["line"],line=n) for n,(m,x) in enumerate(keep,1)),
           "source.json":encode([hashes])}
    files["SHA256SUMS"]="".join(hashlib.sha256(v).hexdigest()+"  "+k+"\n" for k,v in files.items()).encode()
    if mode=="prepare" and not dst.exists():
        dst.mkdir()
        for k,v in files.items(): (dst/k).write_bytes(v)
    for k,v in files.items(): check((dst/k).read_bytes()==v,"subset changed "+k)
    print("TRAIN448_OK",counts)
    return hashes,keep

def base_path(c):
    name=c["base_model_name_or_path"]
    if os.getenv("DPO_BASE"): choices=[Path(os.environ["DPO_BASE"])]
    else: choices=[Path(name),Path("models")/Path(name).name,Path("models/Qwen3-1.7B")]
    for p in choices:
        if (p/"config.json").is_file() and (any(p.glob("model*.safetensors")) or any(p.glob("pytorch_model*.bin"))):
            cfg=read(p/"config.json")
            check(cfg.get("model_type")=="qwen3" and cfg.get("hidden_size")==2048,"verify Qwen3-1.7B config")
            return p.resolve()
    raise RuntimeError("Set DPO_BASE to exact local SFT base folder. Recorded: "+name)
def pack(tok,x):
    def enc(s): return tok.encode(s,add_special_tokens=False)
    prompt=enc(x["prompt"])
    check(prompt and tok.eos_token_id is not None,"tokenizer")
    answers=[enc(x[k])+[tok.eos_token_id] for k in ("chosen","rejected")]
    check(answers[0]!=answers[1],"token tie")
    return prompt,answers

def run(mode):
    O.mkdir(parents=True,exist_ok=True)
    hashes,keep=prepare(mode)
    if mode=="prepare": return
    env=dict(python=sys.executable,visible=os.getenv("CUDA_VISIBLE_DEVICES"),packages={})
    for k in "torch transformers peft trl accelerate datasets safetensors".split():
        try: env["packages"][k]=version(k)
        except PackageNotFoundError: env["packages"][k]=None
    print(json.dumps(env,indent=2))
    cfg=read(S/"adapter_config.json")
    print("SFT base recorded",cfg["base_model_name_or_path"])
    check(cfg["peft_type"]=="LORA","expected LoRA")
    base=base_path(cfg)
    print("base selected",base)
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM
    from peft import PeftModel
    check(torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported(),"expose one BF16 GPU")
    free,total=torch.cuda.mem_get_info()
    env.update(gpu=torch.cuda.get_device_name(0),free_GiB=round(free/2**30,2),base=str(base),
        sft_adapter_sha256=sha(S/"adapter_model.safetensors"),data=hashes)
    tok=AutoTokenizer.from_pretrained(str(S),local_files_only=True)
    work=[]
    import random
    for m,x in keep:
        p,ans=pack(tok,x)
        work.append((m["id"],p,ans))
    random.Random(42).shuffle(work)
    longest=max(len(p)+max(map(len,a)) for _,p,a in work)
    print("longest",longest)
    check(longest<=4096,"over length, no truncation")
    env.update(max_tokens=longest,train_sha256=sha(O/"train448/train.jsonl"),script_sha256=sha(Path(__file__)))
    smoke=read(O/"smoke_xbtf1j0u/report.json")["env"]
    check(all(env[k]==smoke[k] for k in ("sft_adapter_sha256","base","data")),"smoke source mismatch")
    print("gpu",env["gpu"],"free GiB",env["free_GiB"])
    print("SFT and frozen data match smoke")
    if mode=="check":
        print("ENV_CHECK_OK");return
    out=Path(tempfile.mkdtemp(prefix="dpo448_",dir=O))
    print("output",out)
    torch.manual_seed(42)
    model=AutoModelForCausalLM.from_pretrained(str(base),local_files_only=True,torch_dtype=torch.bfloat16,
        device_map={"":0},attn_implementation="sdpa")
    model.config.use_cache=False
    model=PeftModel.from_pretrained(model,str(S),is_trainable=True,local_files_only=True)
    # eval disables dropout. Autograd stays enabled during optimization.
    model.eval()
    params={n:p for n,p in model.named_parameters() if p.requires_grad}
    check(params and all("lora_" in n for n in params),"unexpected trainable weights")
    for p in params.values(): p.data=p.data.float()
    before={n:p.detach().cpu().clone() for n,p in params.items()}
    print("trainable LoRA",sum(p.numel() for p in params.values()))
    def score(p,a):
        ids=torch.tensor([p+a],device="cuda")
        logits=model(input_ids=ids,use_cache=False).logits[0,len(p)-1:-1].float()
        return -torch.nn.functional.cross_entropy(logits,ids[0,len(p):],reduction="sum")
    def scores(p,ans): return torch.stack([score(p,a) for a in ans])
    with torch.no_grad():
        refs=[]
        for n,(_,p,a) in enumerate(work,1):
            refs.append(scores(p,a).clone())
            if n%64==0: print("reference",n)
    check(torch.isfinite(torch.stack(refs)).all().item(),"reference nonfinite")
    opt=torch.optim.AdamW(list(params.values()),lr=1e-6,weight_decay=0)
    logs=[]
    for start in range(0,len(work),8):
        opt.zero_grad(set_to_none=True)
        losses=[]; margins=[]
        for j in range(start,start+8):
            i,p,a=work[j]
            delta=scores(p,a)-refs[j]
            margin=0.1*(delta[0]-delta[1])
            loss=-torch.nn.functional.logsigmoid(margin)
            check(math.isfinite(loss.item()),"nonfinite loss")
            if start==0: check(delta.abs().max().item()<0.01 and abs(loss.item()-math.log(2))<0.002,"initial mismatch")
            (loss/8).backward()
            losses.append(loss.item()); margins.append(margin.item())
        grad=torch.nn.utils.clip_grad_norm_(list(params.values()),1.,error_if_nonfinite=True)
        check(grad.item()>0,"zero gradient")
        opt.step()
        logs.append(dict(step=len(logs)+1,loss=sum(losses)/8,margin=sum(margins)/8,grad_norm=grad.item()))
        print(logs[-1])
    change=max((p.detach().cpu()-before[n]).abs().max().item() for n,p in params.items())
    check(change>0 and all(torch.isfinite(p).all().item() for p in params.values()),"bad weights")
    check(len(logs)==56,"steps")
    model.save_pretrained(str(out/"adapter"),safe_serialization=True)
    check((out/"adapter/adapter_model.safetensors").stat().st_size>0,"adapter missing")
    check(sha(S/"adapter_model.safetensors")==env["sft_adapter_sha256"],"SFT changed")
    report=dict(mode="torch_peft_cached_sft_dpo",steps=logs,seed=42,epochs=1,accumulation=8,pairs=448,lr=1e-6,beta=0.1,env=env,
        max_weight_change=change,peak_GiB=round(torch.cuda.max_memory_allocated()/2**30,3))
    save(out/"report.json",report)
    print("DPO_TRAIN_OK",out,"max_weight_change",change,"peak_GiB",report["peak_GiB"])
if __name__=="__main__":
    check(len(sys.argv)==2 and sys.argv[1] in ("prepare","check","train"),"prepare | check | train")
    run(sys.argv[1])
