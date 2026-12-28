"""Read-only input audit. Run from project root, no GPU required."""
import contextlib,io,tempfile,sys,json
from pathlib import Path
import v1_43 as e
from v1_39_compare import grade,rows,read,sha,save,TEST,require
from v1_40_5 import oracle,js
def index(rr,n):
    m={r["id"]:r for r in rr}
    require(len(m)==len(rr)==n,"duplicate or missing ids")
    return m
def diff(a,b):
    require(a.keys()==b.keys(),"ID mismatch")
    delta=[]
    for i,x in a.items():
        y=b[i]
        if x["raw"]!=y["raw"] or x["exact"]!=y["exact"]:
            kind="unchanged_score" if x["exact"]==y["exact"] else ("gain" if y["exact"] else "loss")
            delta.append(dict(id=i,task=x["task"],kind=kind,before=x["raw"],after=y["raw"]))
    return delta
def main():
    a=Path("results/v1.39/full");b=Path("results/v1.43/full")
    c=read(a/"config.json");d=read(b/"manifest.json")
    require(d==read(b/"ok.json"),"full incomplete")
    require(sha(a/"DPO_generation.jsonl")==read(a/"DPO.done")["DPO_generation.jsonl"],"historical output changed")
    def normalize(files):
        return {str(Path(k).resolve()):h for k,h in files.items()}
    f,g=map(normalize,(c["files"],d["files"]))
    common=f.keys()&g.keys()
    mismatch=sorted(k for k in common if f[k]!=g[k])
    drift=sorted(k for k,h in g.items() if not Path(k).is_file() or sha(Path(k))!=h)
    require(f.get(str(TEST.resolve()))==g.get(str(TEST.resolve()))==sha(TEST),"test changed")
    gold=index(rows(TEST),134)
    hold=index(rows(e.v.ROOT/"holdout.jsonl"),42)
    require(sha(e.v.ROOT/"holdout.jsonl")==g[str((e.v.ROOT/"holdout.jsonl").resolve())],"holdout changed")
    old=index(rows(a/"DPO_generation.jsonl"),134)
    runs=[read(b/(label+".json")) for label in ("DPO","GRPO")]
    legacy=[]
    for rr in runs:
        require(len(rr)==260,"run length")
        for mode in ("original","rotated","free","legacy"):
            part=index([r for r in rr if r["order"]==mode],134 if mode=="legacy" else 42)
            if mode=="legacy":
                legacy.append(part)
                continue
            require(part.keys()==hold.keys(),"holdout ids")
            for i,r in part.items():
                x=hold[i]
                require((r["family"],r["pair"])==(x["family"],x["pair"]),"task")
                if mode=="free":
                    q=e.g.classify(r["raw"],r["hit_cap"],x["state"])
                    ok=not r["hit_cap"] and q["reward"]==1
                    require(q["protocol"]==r["protocol"] and q["obj"]==r["json_object"],"protocol")
                else:
                    ok=js(r["action"])==js(oracle(x["state"]))
                require(ok==r["ok"],"holdout score "+i)
        require([r["id"] for r in rr[:84:2]]==[r["id"] for r in rr[1:84:2]] and all(r["order"]==("original","rotated")[j%2] for j,r in enumerate(rr[:84])),"menu order")
    for run in [old]+legacy:
        require(run.keys()==gold.keys(),"legacy IDs")
        for i,r in run.items():
            q=grade(gold[i],r["raw"])
            require(all(r[k]==v for k,v in q.items()) and r.get("ok",q["exact"])==q["exact"],"legacy score "+i)
    with contextlib.redirect_stdout(io.StringIO()):
        s=e.report(runs)
    s["legacy_baseline_matches_count"]=s["legacy"]["DPO"]==106
    require(s==read(b/"summary.json"),"summary mismatch")
    outroot=Path("results/v1.44");outroot.mkdir(parents=True,exist_ok=True)
    out=Path(tempfile.mkdtemp(dir=outroot,prefix="audit_"))
    log=dict(shared_files=len(common),changed_between_runs=mismatch,current_drift=drift,
             only_old=sorted(f.keys()-g.keys()),torch=[c["torch"],d["torch"]],cap=[c["cap"],d["cap"]],
             legacy_counts=[sum(r["exact"] for r in z.values()) for z in [old]+legacy])
    lines=["# 创作 Agent 实验总结","","## 范围","Qwen3-1.7B 工具调用策略。448 对 DPO 偏好数据后，在候选动作字母空间做单步 GRPO。评测未执行真实工具，不能推断视频质量变化。","","|模式|DPO|GRPO|纠正|退步|","|---|---:|---:|---:|---:|"]
    for k in ("original","rotated","free","legacy"):
        t=s[k]
        lines.append(f'|{k}|{t["DPO"]}/{t["n"]}|{t["GRPO"]}/{t["n"]}|{t["gain"]}|{t["loss"]}|')
    for name,x,y in [("baseline",old,legacy[0]),("regression",*legacy)]:
        changes=diff(x,y)
        for z in changes:z["gold"]=gold[z["id"]]["completion_json"]
        save(out/(name+".json"),changes)
        log[name]=dict(raw_changes=len(changes),score_changes=[(z["id"],z["task"],z["kind"]) for z in changes if z["kind"]!="unchanged_score"])
    log["free_raw_changes"]=sum(x["raw"]!=y["raw"] for x,y in zip(*runs) if x["order"]=="free")
    lines+=["","## 复现及决策",f'旧集严格匹配数依次为 v1.39 DPO、v1.43 DPO、v1.43 GRPO，分别为 {log["legacy_counts"]}，每次 134 条。',"跨版本差异单独追踪，同轮比较使用 v1.43 DPO。保留 DPO 为对照，GRPO 仅作实验。","Holdout 含 21 对共享请求的状态变化样本。换序复用同一批题。后续调参只用 train/dev，新结论需独立新题。","详见 audit.json、baseline.json、regression.json 和 summary.json。"]
    save(out/"audit.json",log);save(out/"summary.json",s)
    (out/"REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    inputs=[Path(__file__),TEST,e.v.ROOT/"holdout.jsonl",e.P/"report.json",a/"DPO_generation.jsonl",a/"config.json",a/"DPO.done"]+[b/(k+".json") for k in ("manifest","ok","summary","DPO","GRPO")]
    inputs+=sorted(Path("scripts").glob("v1_4[123].py"))+[Path("scripts")/(k+".py") for k in ("v1_39_compare","v1_40_5","v1_40_6")]
    files=inputs+sorted(out.iterdir())
    (out/"SHA256SUMS").write_text("".join(sha(k)+"  "+str(k)+"\n" for k in files),encoding="utf8")
    print(json.dumps(log,ensure_ascii=False,indent=2))
    print("AUDIT_COMPLETE",out)
    if drift or mismatch or log["baseline"]["score_changes"]:print("REPRODUCTION_REVIEW_REQUIRED")
if __name__=="__main__":
    if sys.argv[1:]==["test"]:
        x=lambda t:dict(id="i",task="test",raw=str(t),exact=t)
        for a,b,k in [(True,False,"loss"),(False,True,"gain")]:
            assert diff(index([x(a)],1),index([x(b)],1))[0]["kind"]==k
        assert not diff(index([x(True)],1),index([x(True)],1))
        try:index([x(True),x(False)],2)
        except ValueError:pass
        else:raise AssertionError
        print("TEST_OK")
    else:
        require(not sys.argv[1:],"test or no arguments")
        main()
