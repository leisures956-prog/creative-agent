"""Restricted single-token GRPO pilot. No tool execution. No holdout access."""
from pathlib import Path
import sys,random,statistics,math,tempfile
from collections import Counter,defaultdict
import v1_41 as w
from v1_40_5 import ROOT,check,js,oracle,FAMILIES
from v1_40_6 import sha,save,read,S,A,D
O=Path("results/v1.42")
SEED=42
def menu(x,flip=False):
    p,a=w.menu(x)
    if flip:
        head,tail=p.split("[OPTIONS]\n")
        intro,rows=tail.split("\n",1)
        opts,end=rows.split("\n\n[ASSISTANT]")
        lines=opts.splitlines()
        check(len(lines)==len(a),"options")
        # rotate by half the menu, moving every action
        n=len(a)//2
        a=a[n:]+a[:n];lines=lines[n:]+lines[:n]
        p=head+"[OPTIONS]\n"+intro+"\n"+"\n".join(k+s[1:] for k,s in zip(w.LETTERS,lines))+"\n\n[ASSISTANT]"+end
    return p,a
def split(name):
    f=ROOT/(name+".jsonl")
    hashes={n:h for h,n in (s.split("  ",1) for s in (ROOT/"SHA256SUMS").read_text().splitlines())}
    check(sha(f)==hashes[f.name],"hash")
    import json
    data=[json.loads(s) for s in f.read_text(encoding="utf8").splitlines()]
    check(len(data)==len({x["id"] for x in data})=={"train":196,"dev":42}[name],"count")
    w.validate(data)
    for x in data:
        check(x["split"]==name and js(x["state"]) in x["prompt"],"split")
        p,a=menu(x,True)
        check(a.count(oracle(x["state"]))==1 and p!=menu(x)[0],"rotation")
    return data
def batches(train):
    pools=[]
    for f in FAMILIES:
        pairs=defaultdict(list)
        for x in train:
            if x["family"]==f:pairs[x["pair"]].append(x)
        pool=list(pairs.values());random.Random(f+str(SEED)).shuffle(pool)
        check(len(pool)==14 and all(len(p)==2 for p in pool),"pairs")
        pools.append(pool)
    return [sum(group,[]) for group in zip(*pools)]
def stats(out):
    def one(rows):
        pairs=defaultdict(list)
        for r in rows:pairs[r["pair"]].append(r["ok"])
        check(all(len(x)==2 for x in pairs.values()),"dev pairing")
        return dict(n=len(rows),correct=sum(r["ok"] for r in rows),both=sum(all(x) for x in pairs.values()),
                    pairs=len(pairs),mean_p=round(statistics.mean(r["p"] for r in rows),6))
    result={k:one([r for r in out if r["order"]==k]) for k in ("original","rotated")}
    result["same_action"]=sum(a["action"]==b["action"] for a,b in zip(out[::2],out[1::2]))
    return result
def run(mode):
    train=split("train");dev=split("dev");bs=batches(train)
    check(not {x["pair"] for x in train}&{x["pair"] for x in dev},"overlap")
    if mode=="test":
        print("TEST_OK",len(bs),"batches",len(train),"train",len(dev),"dev");return
    import torch,transformers,peft
    check(torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported(),"one BF16 GPU")
    torch.manual_seed(SEED)
    O.mkdir(parents=True,exist_ok=True)
    base=Path(read(D/"report.json")["env"]["base"])
    check(sha(A/"adapter_model.safetensors")==read(w.O/"probe.json")["summary"]["adapter_sha"],"DPO changed")
    files=[A/"adapter_model.safetensors",A/"adapter_config.json",ROOT/"train.jsonl",ROOT/"dev.jsonl",S/"tokenizer.json",S/"tokenizer_config.json",base/"config.json"]+[Path("scripts")/(n+".py") for n in ("v1_40_5","v1_40_6","v1_41","v1_42")]
    cfg=dict(base=str(base),sha={str(f):sha(f) for f in files},torch=str(torch.__version__),peft=peft.__version__,transformers=transformers.__version__,seed=42,G=8,lr=1e-6,beta=0.02,clip=0.2,updates_per_rollout=2)
    if mode=="train":
        pre=read(O/"probe.json")
        check(pre["config"]==cfg and pre["ready"],"probe mismatch or low signal")
    tok=transformers.AutoTokenizer.from_pretrained(str(S),local_files_only=True)
    codes=[tok.encode(k,add_special_tokens=False) for k in w.LETTERS]
    check(all(len(c)==1 for c in codes) and len({c[0] for c in codes})==len(codes),"letter tokens")
    model=transformers.AutoModelForCausalLM.from_pretrained(str(base),local_files_only=True,torch_dtype=torch.bfloat16,device_map={"":0},attn_implementation="sdpa")
    model=peft.PeftModel.from_pretrained(model,str(A),is_trainable=True,local_files_only=True)
    model.eval()
    weights={n:p for n,p in model.named_parameters() if p.requires_grad}
    check(weights and all("lora_" in n for n in weights),"LoRA only")
    for p in weights.values():p.data=p.data.float()
    def policy(x,flip=False):
        prompt,a=menu(x,flip)
        ids=torch.tensor([tok.encode(prompt,add_special_tokens=False)],device="cuda")
        check(ids.shape[1]<=4096,"length")
        logits=model(input_ids=ids,use_cache=False).logits[0,-1].float()
        return logits[[c[0] for c in codes[:len(a)]]].log_softmax(0),a
    @torch.no_grad()
    def evaluate():
        out=[]
        for x in dev:
            for flip in (False,True):
                lp,a=policy(x,flip);y=oracle(x["state"]);act=a[lp.argmax().item()]
                out.append(dict(id=x["id"],family=x["family"],pair=x["pair"],order="rotated" if flip else "original",ok=act==y,action=act,p=lp[a.index(y)].exp().item()))
        return out
    @torch.no_grad()
    def rollout(x,lp,a,seed):
        gen=torch.Generator(device="cuda").manual_seed(seed+int(x["id"],16))
        ix=torch.multinomial(lp.exp(),8,replacement=True,generator=gen)
        j=a.index(oracle(x["state"]));r=[int(i==j) for i in ix.tolist()]
        return ix,torch.tensor(w.advantages(r),device="cuda",dtype=torch.float32),dict(id=x["id"],family=x["family"],rewards=r,mixed=bool(0<sum(r)<8),p=lp[j].exp().item(),sample=ix.tolist())
    refs={};logs=[]
    with torch.no_grad():
        for x in train:
            lp,a=policy(x);refs[x["id"]]=lp.detach().clone()
            logs.append(rollout(x,lp,a,42)[2])
    fam=Counter(z["family"] for z in logs if z["mixed"])
    n=sum(fam.values())
    exp=sum(1-z["p"]**8-(1-z["p"])**8 for z in logs)
    ready=n>=20 and len(fam)>=4 and exp>=20
    print("mixed",n,"expected",round(exp,2),"families",dict(fam),"ready",ready)
    if mode=="probe":
        save(O/"probe.json",dict(config=cfg,mixed=n,expected=exp,families=fam,ready=ready,groups=logs))
        print("PROBE_OK" if ready else "SKIPPED_LOW_SIGNAL");return
    check(ready,"signal gate")
    out=Path(tempfile.mkdtemp(prefix="pilot_",dir=O))
    print("output",out)
    before=evaluate();print("DEV_BEFORE",js(stats(before)))
    save(out/"before.json",before)
    initial={n:p.detach().cpu().clone() for n,p in weights.items()}
    opt=torch.optim.AdamW(list(weights.values()),lr=cfg["lr"],weight_decay=0)
    steps=[];samples=[]
    for bi,batch in enumerate(bs,1):
        active=[]
        with torch.no_grad():
            for x in batch:
                old,a=policy(x);ix,adv,z=rollout(x,old,a,1042)
                samples.append(z)
                if z["mixed"]:active.append((x,old,ix,adv))
        if not active:
            print("skip",bi);continue
        for epoch in range(2):
            opt.zero_grad(set_to_none=True);ks=[];clips=[]
            for x,old,ix,adv in active:
                lp,_=policy(x)
                ratio=(lp[ix]-old[ix]).exp()
                if not epoch:check((ratio.detach()-1).abs().max().item()<0.001,"ratio")
                kl=(lp.exp()*(lp-refs[x["id"]])).sum()
                obj=torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).mean()
                loss=(-obj+cfg["beta"]*kl)/len(active)
                check(math.isfinite(loss.item()),"loss")
                loss.backward()
                ks.append(kl.item());clips.append(((ratio.detach()-1).abs()>.2).float().mean().item())
            grad=torch.nn.utils.clip_grad_norm_(list(weights.values()),1.,error_if_nonfinite=True).item()
            opt.step()
            row=dict(batch=bi,update=epoch+1,active=len(active),grad=grad,kl=statistics.mean(ks),clip_fraction=statistics.mean(clips))
            steps.append(row);print(js(row))
    change=max((p.detach().cpu()-initial[n]).abs().max().item() for n,p in weights.items())
    check(change>0 and all(torch.isfinite(p).all().item() for p in weights.values()),"invalid update")
    after=evaluate();save(out/"after.json",after)
    model.save_pretrained(str(out/"adapter"),safe_serialization=True)
    check(sha(A/"adapter_model.safetensors")==cfg["sha"][str(A/"adapter_model.safetensors")] and (out/"adapter/adapter_model.safetensors").stat().st_size>0,"save")
    summary=dict(before=stats(before),after=stats(after),updates=len(steps),active_groups=sum(z["mixed"] for z in samples),max_change=change,peak_GiB=round(torch.cuda.max_memory_allocated()/2**30,3))
    save(out/"report.json",dict(config=cfg,summary=summary,steps=steps,rollouts=samples))
    print("PILOT_OK",out,js(summary))
if __name__=="__main__":
    check(len(sys.argv)==2 and sys.argv[1] in ("test","probe","train"),"test | probe | train")
    run(sys.argv[1])
