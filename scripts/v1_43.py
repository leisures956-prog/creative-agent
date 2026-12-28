"""Run from project root. Offline inference only, no tool execution."""
from pathlib import Path
import json,sys,gc
import v1_42 as p
import v1_40_5 as v
import v1_40_6 as g
import v1_39_compare as old
from v1_40_5 import check,js,oracle
from v1_40_6 import sha,read,save
P=p.O/"pilot_5nzbnaye"
O=Path("results/v1.43")
def compare(a,b):
    check(len(a)==len(b) and all(x["id"]==y["id"] for x,y in zip(a,b)),"alignment")
    gain=[y["id"] for x,y in zip(a,b) if y["ok"] and not x["ok"]]
    lost=[x["id"] for x,y in zip(a,b) if x["ok"] and not y["ok"]]
    return dict(n=len(a),DPO=sum(x["ok"] for x in a),GRPO=sum(x["ok"] for x in b),gain=len(gain),loss=len(lost),gained=gain,lost=lost)
def report(rows):
    a,b=rows
    out={}
    for mode in ("original","rotated","free","legacy"):
        x,y=([r for r in rr if r["order"]==mode] for rr in rows)
        check(len(x)==(134 if mode=="legacy" else 42),"count")
        z=out[mode]=compare(x,y)
        z["tasks"]={f:compare(*[[r for r in t if r["family"]==f] for t in (x,y)]) for f in sorted({r["family"] for r in x})}
        for label,t in zip(("DPO","GRPO"),(x,y)):
            d=z[label+"_metrics"]={}
            if mode!="legacy":
                pairs={}
                for r in t:pairs.setdefault(r["pair"],[]).append(r["ok"])
                check(len(pairs)==21 and all(len(q)==2 for q in pairs.values()),"pairs")
                d["both"]=sum(all(q) for q in pairs.values())
            if mode in ("original","rotated"):d["mean_p"]=round(sum(r["p"] for r in t)/len(t),6)
            else:
                for k in ("hit_cap","json_object","protocol","tool_name","tool_args","image_ref","duration_seconds","response_exact"):
                    vals=[r[k] for r in t if r.get(k)!=None]
                    if vals:d[k]=[sum(vals),len(vals)]
        print(mode,js({k:w for k,w in z.items() if k not in ("tasks","gained","lost")}))
    for label,t in zip(("DPO","GRPO"),rows):
        m=[r for r in t if r["order"] in ("original","rotated")]
        s=p.stats(m)
        s["correct_both_orders"]=sum(x["ok"] and y["ok"] for x,y in zip(m[::2],m[1::2]))
        out[label]=s
        print(label,js(s))
    return out
def run(mode):
    cfg=read(P/"report.json")["config"]
    for f,h in cfg["sha"].items():check(sha(Path(f))==h,"changed "+f)
    base,test,_,files=old.load()
    check(str(base)==cfg["base"],"base")
    dev=p.split("dev")
    data=dev[:2]
    if mode=="full":
        f=v.ROOT/"holdout.jsonl"
        hashes={n:h for h,n in (s.split("  ",1) for s in (v.ROOT/"SHA256SUMS").read_text().splitlines())}
        check(sha(f)==hashes[f.name],"holdout hash")
        data=old.rows(f)
        v.validate(dict(train=p.split("train"),dev=dev,holdout=data))
        files[str(f)]=sha(f)
    p.w.validate(data)
    for x in data:check(p.menu(x,True)[1].count(oracle(x["state"]))==1,"rotation")
    for f in [Path(__file__),P/"report.json",P/"adapter/adapter_model.safetensors",P/"adapter/adapter_config.json"]:
        files[str(f)]=sha(f)
    check(files[str(P/"adapter/adapter_model.safetensors")]!=sha(p.A/"adapter_model.safetensors"),"identical")
    import torch,transformers as tr,peft
    check(torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported(),"one BF16 GPU")
    meta=dict(files={**cfg["sha"],**files},torch=str(torch.__version__),transformers=tr.__version__,peft=peft.__version__,cap=384)
    folder=O/mode
    if mode=="full":
        pre=read(O/"smoke/ok.json")
        check(all(meta[k]==pre[k] for k in pre if k!="files") and all(meta["files"].get(k)==h for k,h in pre["files"].items()),"smoke mismatch")
    folder.mkdir(parents=True,exist_ok=True)
    manifest=folder/"manifest.json"
    if manifest.exists():check(read(manifest)==meta,"changed inputs")
    else:save(manifest,meta)
    tok=tr.AutoTokenizer.from_pretrained(str(p.S),local_files_only=True)
    enc=lambda s:tok.encode(s,add_special_tokens=False)
    codes=[enc(k) for k in p.w.LETTERS]
    check(all(len(t)==1 for t in codes) and len(set(t[0] for t in codes))==len(codes),"letters")
    eos=tok.eos_token_id
    gen=tr.GenerationConfig(max_new_tokens=384,do_sample=False,num_beams=1,eos_token_id=eos,pad_token_id=eos,use_cache=True)
    def ids(s):
        t=torch.tensor([enc(s)],device="cuda")
        check(t.shape[1]+384<=4096,"length")
        return t
    def select(x,flip):
        prompt,a=p.menu(x,flip)
        logits=model(input_ids=ids(prompt),use_cache=False).logits[0,-1].float()
        pr=logits[[c[0] for c in codes[:len(a)]]].log_softmax(0)
        gold=oracle(x["state"]);act=a[pr.argmax().item()]
        return dict(id=x["id"],family=x["family"],pair=x["pair"],order="rotated" if flip else "original",ok=act==gold,action=act,p=pr[a.index(gold)].exp().item())
    def free(x,legacy):
        t=ids(x["prompt"])
        o=model.generate(input_ids=t,attention_mask=torch.ones_like(t),generation_config=gen)[0,t.shape[1]:].tolist()
        cap=eos not in o
        text=tok.decode(o if cap else o[:o.index(eos)],skip_special_tokens=False,clean_up_tokenization_spaces=False)
        if legacy:
            r=old.grade(x,text)
            return dict(r,order="legacy",family=r["task"],ok=r["exact"],hit_cap=cap)
        r=g.classify(text,cap,x["state"])
        return dict(id=x["id"],family=x["family"],pair=x["pair"],order="free",raw=text,ok=not cap and r["reward"]==1,hit_cap=cap,json_object=r["obj"],protocol=r["protocol"])
    rows=[]
    for label,adapter,stage in [("DPO",p.A,"before"),("GRPO",P/"adapter","after")]:
        torch.manual_seed(42)
        model=tr.AutoModelForCausalLM.from_pretrained(str(base),local_files_only=True,torch_dtype=torch.bfloat16,device_map={"":0},attn_implementation="sdpa")
        model=peft.PeftModel.from_pretrained(model,str(adapter),is_trainable=False,local_files_only=True)
        model.eval()
        with torch.no_grad():
            if mode=="smoke":
                s=p.stats([select(x,b) for x in dev for b in (False,True)])
                print(label,"reload",js(s))
                check(s==read(P/"report.json")["summary"][stage],"dev reproduction mismatch")
            rr=[select(x,b) for x in data for b in (False,True)]
            for legacy,items in [(False,data),(True,test if mode=="full" else test[:2])]:
                for i,x in enumerate(items):
                    f=folder/f"{label}_{int(legacy)}_{i}.json"
                    if not f.exists():save(f,free(x,legacy))
                    r=read(f);check(r["id"]==x["id"],"cache")
                    rr.append(r)
                    if (i+1)%10==0:print(label,r["order"],i+1)
            rows.append(rr)
            save(folder/(label+".json"),rr)
        del model
        gc.collect();torch.cuda.empty_cache()
    if mode=="full":
        result=report(rows)
        result["legacy_baseline_matches_count"]=result["legacy"]["DPO"]==106
        print("legacy_baseline_matches_count",result["legacy_baseline_matches_count"])
        save(folder/"summary.json",result)
    save(folder/"ok.json",meta)
    print(mode.upper()+"_OK",folder)
if __name__=="__main__":
    check(len(sys.argv)==2 and sys.argv[1] in ("smoke","full"),"smoke | full")
    run(sys.argv[1])
