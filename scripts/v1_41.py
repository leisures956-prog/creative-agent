"""Single-step categorical GRPO smoke. Only train, no generation or external calls."""
import os,sys,random,math,tempfile,statistics
from pathlib import Path
from collections import Counter
import v1_40_6 as prev
from v1_40_5 import js,call,response,score,oracle,check,FAMILIES
from v1_40_6 import sha,save,read,S,A,D
O=Path("results/v1.41")
REP=["等待确认","已完成","终止","请补充素材","请确认时长"]
LETTERS="ABCDEFGHIJKLMN"
def menu(x):
    st=x["state"]
    # Fixed rule, no gold or label used to select distractors.
    actions=[response(t) for t in REP]
    times=sorted({3,5,10,min(10,max(1,st["seconds"]))})
    for a in st["assets"]:
        if a["ready"]:
            actions.extend(call(a["id"],d) for d in times)
    random.Random("menu-"+x["pair"]).shuffle(actions)
    prefix=x["prompt"].rsplit("[ASSISTANT]",1)[0].replace("只输出下一步 JSON，不要解释。","选择正确的下一步动作，只输出对应的大写字母。")
    def short(a):
        if a["type"]=="response":return "回复 "+a["content"]
        b=a["arguments"]
        return "image_to_video "+b["image_ref"]+" "+str(b["duration_seconds"])+"秒"
    prompt=prefix+"[OPTIONS]\n视频调用均使用规定的运动和格式。只输出一个选项字母。\n"+"\n".join(k+" "+short(a) for k,a in zip(LETTERS,actions))+"\n\n[ASSISTANT]\n"
    return prompt,actions
def advantages(rewards):
    sd=statistics.pstdev(rewards)
    return [(v-statistics.mean(rewards))/(sd+1e-8) for v in rewards]
def validate(data):
    for x in data:
        p,a=menu(x)
        check(len(a)<=len(LETTERS) and len({js(t) for t in a})==len(a),"menu")
        check(sum(score(js(t),x["state"]) for t in a)==1,"coverage")
    check(advantages([0]*8)==[0]*8 and abs(sum(advantages([0,1]*4)))<1e-7,"advantages")
def audit(data):
    counts=Counter();examples={}
    for x in data:
        f=prev.O/"cache"/(x["id"]+".json")
        g=read(f);check(g["id"]==x["id"] and len(g["samples"])==8,"cache")
        for r in g["samples"]:
            y=oracle(x["state"]); val=score(r["text"],x["state"])
            check(val==r["reward"],"reward mismatch")
            if val:continue
            k=x["family"]; counts[k]+=1
            if k not in examples:examples[k]=dict(id=x["id"],expected=y,prediction=r["text"],protocol=r["protocol"])
    save(O/"error_examples.json",examples)
    print("errors",dict(counts))
    for k,e in examples.items():print(k,js(e)[:450])
    check(sum(counts.values())==921,"unexpected cache")
def run(mode):
    data=prev.load();validate(data);O.mkdir(parents=True,exist_ok=True)
    if mode=="test":print("MENU_TEST_OK",len(data));return
    if mode=="audit":audit(data);return
    import torch,transformers,peft
    check(torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported(),"one BF16 CUDA device")
    base=Path(read(D/"report.json")["env"]["base"])
    cache=read(prev.O/"cache/config.json")
    for f in (A/"adapter_model.safetensors",A/"adapter_config.json",S/"tokenizer.json"):
        check(cache["sha"][str(f)]==sha(f),"changed "+str(f))
    tok=transformers.AutoTokenizer.from_pretrained(str(S),local_files_only=True)
    codes=[tok.encode(k,add_special_tokens=False) for k in LETTERS]
    check(all(len(x)==1 for x in codes) and len(set(t[0] for t in codes))==len(codes),"letters")
    torch.manual_seed(42)
    model=transformers.AutoModelForCausalLM.from_pretrained(str(base),local_files_only=True,torch_dtype=torch.bfloat16,device_map={"":0},attn_implementation="sdpa")
    model=peft.PeftModel.from_pretrained(model,str(A),is_trainable=True,local_files_only=True)
    model.eval()
    weights={n:p for n,p in model.named_parameters() if p.requires_grad}
    check(weights and all("lora_" in n for n in weights),"LoRA only")
    for p in weights.values():p.data=p.data.float()
    def policy(prompt,n):
        ids=torch.tensor([tok.encode(prompt,add_special_tokens=False)],device="cuda")
        check(ids.shape[1]<=4096,"length")
        logits=model(input_ids=ids,use_cache=False).logits[0,-1].float()
        return logits[[t[0] for t in codes[:n]]].log_softmax(0)
    # First two complete training pairs per family, same menu order within each pair.
    selected=[]
    for f in FAMILIES:
        pool=[x for x in data if x["family"]==f]
        keys=list(dict.fromkeys(x["pair"] for x in pool))[:2]
        selected.extend(x for x in pool if x["pair"] in keys)
    logs=[]; batch=[]
    with torch.no_grad():
        for x in selected:
            p,a=menu(x); old=policy(p,len(a))
            gold=[score(js(t),x["state"]) for t in a]
            idx=torch.multinomial(old.exp(),8,replacement=True)
            rs=[gold[j] for j in idx.tolist()]
            logs.append(dict(id=x["id"],family=x["family"],pair=x["pair"],sample=idx.tolist(),reward=rs,
                options=a,prob=old.exp().tolist(),greedy=gold[old.argmax().item()],p_correct=old.exp()[gold.index(1)].item()))
            if len(set(rs))>1:batch.append((p,old,idx,torch.tensor(advantages(rs),device="cuda")))
    summary=dict(mode="restricted_letter_grpo",groups=len(logs),mixed=len(batch),
        families=dict(Counter(r["family"] for r in logs if len(set(r["reward"]))>1)),
        greedy=sum(r["greedy"] for r in logs),sample_accuracy=sum(sum(r["reward"]) for r in logs)/(8*len(logs)),
        mean_correct_probability=statistics.mean(r["p_correct"] for r in logs),seed=42,
        adapter_sha=sha(A/"adapter_model.safetensors"),steps=0)
    print(js(summary))
    if mode=="probe":
        save(O/"probe.json",dict(summary=summary,logs=logs));print("PROBE_OK");return
    if len(batch)<4 or len(summary["families"])<2:
        save(O/"skipped.json",dict(summary=summary,logs=logs));print("SKIPPED_LOW_SIGNAL");return
    out=Path(tempfile.mkdtemp(prefix="smoke_",dir=O))
    before={n:p.detach().cpu().clone() for n,p in weights.items()}
    opt=torch.optim.AdamW(list(weights.values()),lr=1e-6,weight_decay=0)
    opt.zero_grad(set_to_none=True)
    for p,old,idx,adv in batch:
        lp=policy(p,len(old))
        ratio=(lp[idx]-old[idx]).exp()
        check((ratio.detach()-1).abs().max().item()<0.001,"old logprob drift")
        loss=-torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).mean()/len(batch)
        loss.backward()
    grad=torch.nn.utils.clip_grad_norm_(list(weights.values()),1.,error_if_nonfinite=True).item()
    check(grad>0,"zero gradient");opt.step()
    change=max((p.detach().cpu()-before[n]).abs().max().item() for n,p in weights.items())
    check(change>0 and all(torch.isfinite(p).all().item() for p in weights.values()),"weights")
    with torch.no_grad():
        after=[]
        for x in selected:
            p,a=menu(x); probs=policy(p,len(a)).exp()
            after.append(probs[a.index(oracle(x["state"]))].item())
    check(all(map(math.isfinite,after)),"nonfinite probabilities")
    model.save_pretrained(str(out/"adapter"),safe_serialization=True)
    check(sha(A/"adapter_model.safetensors")==summary["adapter_sha"] and (out/"adapter/adapter_model.safetensors").stat().st_size>0,"adapter")
    summary.update(steps=1,lr=1e-6,kl_beta=0,grad_norm=grad,max_change=change,mean_correct_probability_after=statistics.mean(after))
    save(out/"report.json",dict(summary=summary,logs=logs,after=after))
    print("GRPO_SMOKE_OK",out,js(summary))
if __name__=="__main__":
    check(len(sys.argv)==2 and sys.argv[1] in ("test","audit","probe","smoke"),"test | audit | probe | smoke")
    run(sys.argv[1])
