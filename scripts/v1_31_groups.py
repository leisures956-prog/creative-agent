"""Run from project root: python scripts/v1_31_groups.py [apply decisions.json]"""
import base64, hashlib, json, re, subprocess, sys
from pathlib import Path
from collections import Counter, defaultdict

ROOT=Path("results/v1.31")
SRC=ROOT/"recovery_02/videos.jsonl"
OUT=ROOT/"group_review"
def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def links(rows):
    buckets=defaultdict(set)
    for r in rows:
        key=r["video_id"]
        g=r.get("content_group_id")
        if g: buckets["story:"+g].add(key)
        for j in r.get("log_evidence",[]):
            image=j.get("image")
            if not image: continue
            p=Path(image).resolve()
            if p.is_relative_to(Path.cwd()) and p.is_file():
                buckets["image:"+digest(p)].add(key)
    return [sorted(v) for v in buckets.values() if len(v)>1]

def frame(p,t):
    data=subprocess.check_output(["ffmpeg","-v","error","-nostdin","-ss",str(t),"-i",str(p),
        "-frames:v","1","-vf","scale=240:160:force_original_aspect_ratio=decrease",
        "-f","image2pipe","-c:v","mjpeg","pipe:1"])
    if not data: raise ValueError(f"empty frame: {p} at {t}")
    return base64.b64encode(data).decode()

PAGE="""<!doctype html><meta charset=utf-8><title>视频同源复核</title>
<style>body{font:16px system-ui;background:#f4f6fa;color:#192838;max-width:980px;margin:auto}
header{position:sticky;top:0;background:#153451;color:white;padding:14px}article{background:white;margin:14px;padding:16px;overflow-wrap:anywhere}
img{width:32%;height:160px;object-fit:contain;background:#111}input,button{padding:8px;font-size:16px}pre{white-space:pre-wrap}</style>
<header>同源复核　<span id=count></span>　<button id=save>导出 decisions.json</button></header>
<p>每条都需勾选确认。可输入新组名。无法判断时留空并勾选，记录为待定。关闭前请导出，页面不会自动保存。</p>
<datalist id=groups></datalist><main></main>
<script>
const data=DATA_HERE, items=[], get=id=>document.getElementById(id);
for(const name of new Set([...data.rows.map(x=>x.g),'cats_sofa','dog_beach','classical_portrait'].filter(Boolean))){
 let o=document.createElement('option');o.value=name;get('groups').append(o)}
function update(){get('count').textContent=items.filter(x=>x.c.checked).length+'/'+data.rows.length}
for(const r of data.rows){
 let a=document.createElement('article');document.querySelector('main').append(a);
 let h=document.createElement('b');h.textContent=r.id+'  '+r.path;a.append(h,document.createElement('br'));
 for(const f of r.frames){let i=new Image();i.src='data:image/jpeg;base64,'+f;a.append(i)}
 let p=document.createElement('pre');p.textContent=r.info;a.append(p);
 let v=document.createElement('input');v.value=r.g;v.placeholder='英文组名或留空';v.setAttribute('list','groups');
 let c=document.createElement('input');c.type='checkbox';c.onchange=update;
 v.oninput=()=>{c.checked=false;update()};a.append('内容组 ',v,c,' 已复核');items.push({r,v,c})}
update();get('save').onclick=()=>{
 let rows=items.map(({r,v,c})=>({id:r.id,group:v.value.trim(),checked:c.checked}));
 let a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify({source:data.source,rows},null,2)],{type:'application/json'}));a.download='decisions.json';a.click()}
</script>"""

def build(rows,sha):
    cards=[]
    edges=links(rows)
    for r in sorted(rows,key=lambda x:(bool(x["content_group_id"]),x["video_path"])):
        p=Path(r["video_path"])
        if digest(p)!=r["sha256"]: raise ValueError(f"video changed: {p}")
        key=r["video_id"]
        linked=sorted({k for e in edges if key in e for k in e if k!=key})
        images=sorted({j["image"] for j in r.get("log_evidence",[]) if j.get("image")})
        info="需求候选："+str(r.get("original_request") or "缺失")+"\n生成提示："+str(r.get("source_prompt") or "缺失或合成片")
        info+="\n参考图："+", ".join(images)+"\n别名："+", ".join(r["aliases"])+"\n关联："+", ".join(linked)
        cards.append(dict(id=key,path=str(p),info=info,g=r["content_group_id"] or "",
                          frames=[frame(p,float(r["media"]["duration_sec"])*t) for t in (.15,.5,.85)]))
    payload=json.dumps(dict(rows=cards,source=sha),ensure_ascii=False).replace("<",r"\u003c")
    OUT.mkdir(exist_ok=True)
    (OUT/"review.html").write_text(PAGE.replace("DATA_HERE",payload),encoding="utf-8")
    print(OUT/"review.html",len(cards),"videos",len(cards)*3,"frames")

def apply(rows,sha,d):
    if d["source"]!=sha: raise ValueError("inventory changed")
    decisions={x["id"]:x for x in d["rows"]}
    if len(d["rows"])!=len(rows) or set(decisions)!={r["video_id"] for r in rows}: raise ValueError("IDs mismatch")
    for r in rows:
        x=decisions[r["video_id"]]
        if x["checked"] is not True: raise ValueError("unchecked: "+x["id"])
        if x["group"] and not re.fullmatch("[a-z][a-z0-9_]{0,63}",x["group"]): raise ValueError(x)
    for edge in links(rows):
        if len({decisions[k]["group"] for k in edge})>1: raise ValueError("different groups for linked videos: "+str(edge))
    for r in rows:
        r["previous_group"]=r.get("content_group_id")
        r["content_group_id"]=decisions[r["video_id"]]["group"] or None
        r["group_review_status"]="confirmed" if r["content_group_id"] else "unresolved"
        r["needs_review"]=bool(r.get("needs_review") or not r["content_group_id"])
    print(dict(Counter(r["content_group_id"] or "unresolved" for r in rows)))
    dest=OUT/"grouped.jsonl"
    with dest.open("x",encoding="utf-8") as f:
        for r in rows: print(json.dumps(r,ensure_ascii=False),file=f)
    print(dest,len(rows))

if __name__=="__main__":
    rows=[json.loads(s) for s in SRC.read_text(encoding="utf-8").splitlines() if s.strip()]
    if len(rows)!=33 or len({r["video_id"] for r in rows})!=33: raise ValueError("expected 33 unique IDs")
    if len(sys.argv)==1: build(rows,digest(SRC))
    elif len(sys.argv)==3 and sys.argv[1]=="apply": apply(rows,digest(SRC),json.loads(Path(sys.argv[2]).read_text(encoding="utf-8")))
    else: raise SystemExit(__doc__)
