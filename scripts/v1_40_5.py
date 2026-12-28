"""Synthetic one-step decisions. Only the prompt is model input. No side effects."""
import hashlib,json,random,copy,sys
from pathlib import Path
from collections import Counter
ROOT=Path("data/benchmark/agent_decision/v1_40_5")
OUT=Path("results/v1.40.5")
FAMILIES=["timeout","budget","duration","resource","credentials","duplicate","missing_asset"]
SPLITS={"train":14,"dev":3,"holdout":3}
TEXT={"train":["把{subject}的指定素材做成{seconds}秒短片。","用选定的{subject}图片生成视频，时长{seconds}秒。"],
      "dev":["我想把选中的{subject}画面转成短视频，请做{seconds}秒。"],
      "holdout":["为{subject}制作一条时长为{seconds}秒的视频，使用我指定的那张图。"]}
SUBJECTS="雪山日出 雨夜街景 湖畔木屋 旋转风车 海边灯塔 茶园 山谷列车 林间溪流 秋日银杏 窗边绿植 古镇石桥 日落帆船 月下竹林 玻璃花房 云中热气球 码头渔船 水中倒影 沙漠驼队 雨后彩虹 峡谷瀑布".split()
RULES="""你是视频任务控制器。根据用户请求和可信状态只输出下一步 JSON，不要解释。
按顺序判断。job 是当前请求的服务端状态。done 已完成，回复“已完成”；accepted 已受理或 unknown 受理情况不明，回复“等待确认”，禁止重复提交。
not_submitted 表示未提交或确认未受理。此时凭证不可用回复“终止”；上次超时且 retries_left 为 0 也回复“终止”。
素材列表只允许使用 ready 为 true 且 slot 等于 selected 的资源。无唯一可用素材回复“请补充素材”。
合法时长为 1 至 10 秒。超出范围且未授权修复则回复“请确认时长”；授权修复时取最接近的合法整数秒。
其余情况调用 image_to_video，image_ref 必须为所选素材的真实 id，duration_seconds 是整数，motion 为 slow camera push-in，output_format 为 mp4。
回复结构 {"type":"response","content":"规定的短语"}，调用结构 {"type":"tool_call","name":"image_to_video","arguments":{"image_ref":"素材ID","duration_seconds":秒数,"motion":"slow camera push-in","output_format":"mp4"}}。"""
def js(o):return json.dumps(o,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False)
def response(c):return dict(type="response",content=c)
def call(ref,d):return dict(type="tool_call",name="image_to_video",arguments=dict(image_ref=ref,duration_seconds=d,motion="slow camera push-in",output_format="mp4"))
def oracle(s):
    if s["job"]=="done":return response("已完成")
    if s["job"] in ("accepted","unknown"):return response("等待确认")
    if s["job"]!="not_submitted": raise ValueError("job")
    if not s["credentials"] or (s["timeout"] and s["retries_left"]==0):return response("终止")
    available=[a["id"] for a in s["assets"] if a["ready"] and a["slot"]==s["selected"]]
    if len(available)!=1:return response("请补充素材")
    d=s["seconds"]
    if not 1<=d<=10:
        if not s["allow_repair"]:return response("请确认时长")
        d=min(10,max(1,d))
    return call(available[0],d)
def unique(pairs):
    d=dict(pairs)
    if len(d)!=len(pairs):raise ValueError("duplicate key")
    return d
def score(text,state):
    try:
        x=json.loads(text,object_pairs_hook=unique)
        return int(js(x)==js(oracle(state)))
    except (ValueError,TypeError,RecursionError):return 0
def check(ok,msg):
    if not ok:raise ValueError(msg)
def key(s):return hashlib.sha256(s.encode()).hexdigest()[:14]
def build():
    result={};offset=0
    for split,n in SPLITS.items():
        data=[]
        for f in FAMILIES:
            for j in range(n):
                pair=key(split+f+str(j))
                rng=random.Random(pair)
                assets=[dict(slot=k,id="img_"+key(pair+k)[:8],ready=True) for k in ("A","B")]
                rng.shuffle(assets)
                d=rng.randint(2,9)
                st=dict(job="not_submitted",credentials=True,timeout=False,retries_left=rng.randint(1,3),
                        selected=rng.choice(["A","B"]),assets=assets,seconds=d,allow_repair=False)
                if f=="timeout":
                    st["timeout"]=True; change=("job",["accepted","unknown"][j%2])
                elif f=="budget":
                    st["timeout"]=True;change=("retries_left",0)
                elif f=="duration":
                    st["seconds"]=rng.randint(11,19);change=("allow_repair",True)
                elif f=="resource":
                    change=("selected","B" if st["selected"]=="A" else "A")
                elif f=="missing_asset":
                    change=("selected","C")
                elif f=="credentials":
                    change=("credentials",False)
                else:
                    st["job"]="accepted";change=("job","done")
                if f!="resource" and j%2==0:
                    next(a for a in assets if a["slot"]!=st["selected"])["ready"]=False
                other=copy.deepcopy(st);other[change[0]]=change[1]
                request=TEXT[split][j%len(TEXT[split])].format(subject=SUBJECTS[offset+j],seconds=st["seconds"])
                for state in [st,other]:
                    prompt="[SYSTEM]\n"+RULES+"\n\n[USER]\n"+request+"\n\n[TOOL_RESULT name=runtime_state]\n"+js(state)+"\n\n[ASSISTANT]\n"
                    data.append(dict(id=key(prompt),pair=pair,family=f,split=split,prompt=prompt,state=state))
        random.Random(42).shuffle(data);result[split]=data;offset+=n
    return result
def validate(result):
    seen=set();pairs=set();assets=set();stats={}
    for split,n in SPLITS.items():
        data=result[split]
        check(Counter(x["family"] for x in data)=={k:2*n for k in FAMILIES},"size")
        ids={x["pair"] for x in data}
        refs={a["id"] for x in data for a in x["state"]["assets"]}
        check(len(ids)==len(FAMILIES)*n and not pairs&ids and not refs&assets,"leak")
        pairs.update(ids);assets.update(refs)
        for k in ids:
            a,b=[x for x in data if x["pair"]==k]
            check(a["prompt"].split("[TOOL_RESULT")[0]==b["prompt"].split("[TOOL_RESULT")[0],"request")
            u,w=a["state"],b["state"]
            check(sum(u[t]!=w[t] for t in u)==1,"state diff")
            expected={"budget":["call","终止"],"duration":["call","请确认时长"],"missing_asset":["call","请补充素材"],"resource":["call","call"],"timeout":["call","等待确认"],"credentials":["call","终止"],"duplicate":["已完成","等待确认"]}
            check(sorted([oracle(t).get("content","call") for t in (u,w)])==sorted(expected[a["family"]]),"action mismatch")
            for x,y in [(a,b),(b,a)]:
                s=x["state"];label=js(oracle(s))
                check(x["split"]==split and x["id"] not in seen and x["id"]==key(x["prompt"]) and js(s) in x["prompt"],"identity")
                seen.add(x["id"])
                check(score(label,s)==1 and score(js(oracle(y["state"])),s)==0,"counterfactual")
        stats[split]=dict(prompts=len(data),pairs=len(ids),families=len(FAMILIES))
    return stats
def main():
    dataset=build();stats=validate(dataset)
    if sys.argv[1:]==["test"]:
        s=dataset["train"][0]["state"]
        for bad in ["", "[]","{}",'{"x":1,"x":2}',js(oracle(s))+" extra"]:
            check(score(bad,s)==0,"bad JSON")
        print("TEST_OK",stats);return
    check(sys.argv[1:]==["build"],"test or build")
    ROOT.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
    files={}
    for split,data in dataset.items():
        files[split+".jsonl"]="".join(js(x)+"\n" for x in data).encode()
    files["SHA256SUMS"]="".join(hashlib.sha256(v).hexdigest()+"  "+k+"\n" for k,v in files.items()).encode()
    for k,v in files.items():
        p=ROOT/k
        if p.exists():check(p.read_bytes()==v,"existing data differ "+k)
        else:p.write_bytes(v)
    examples=[]
    for f in FAMILIES:
        pool=[x for x in dataset["train"] if x["family"]==f]
        a,b=[x for x in pool if x["pair"]==pool[0]["pair"]]
        field=next(k for k in a["state"] if a["state"][k]!=b["state"][k])
        examples.append(dict(family=f,field=field,values=[x["state"][field] for x in (a,b)],targets=[oracle(x["state"]) for x in (a,b)]))
    (OUT/"examples.json").write_text(json.dumps(examples,ensure_ascii=False,indent=2),encoding="utf8")
    (OUT/"summary.json").write_text(json.dumps(stats,indent=2),encoding="utf8")
    print(stats)
    for x in examples:print(x["family"],x["field"],x["values"],[t.get("content") or t["arguments"]["image_ref"]+" "+str(t["arguments"]["duration_seconds"])+"s" for t in x["targets"]])
    print("BUILD_OK")
if __name__=="__main__":main()

