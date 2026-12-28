import hashlib,json,sys,zipfile
from pathlib import Path
from collections import Counter

base=Path("results/v1.31")
src=base/"group_review/grouped.jsonl"
out=base/"quality_review"
dims=dict(subject_consistency="主体一致",action_reasonableness="动作合理",motion_naturalness="运动自然",deformation_free="无明显形变",text_free="无异常文字",scene_transition="场景衔接",instruction_following="原始指令遵循")
page="""<!doctype html><meta charset=utf-8><title>视频人工复核</title>
<style>body{margin:18px auto;max-width:950px;background:#f4f6fb;color:#18324b;font:16px system-ui}video{width:100%;height:42vh;background:#111}button,select,input{font:inherit;padding:6px;margin:4px}label{display:inline-block;width:300px}textarea{width:96%;height:50px}small{color:#496582}</style>
<h2>视频质量复核　<span id="progress"></span></h2>
<button id="prev">上一条</button><select id="jump"></select><button id="next">下一条</button><button id="save">导出进度</button>
<br>恢复进度<input type=file id="load" accept=".json"><br>
<video controls playsinline id="vid"></video><div id="desc"></div>
<small>先看完整视频，再核实需求是否属于当前片段。未核实请留空。历史评分仅供参考。</small>
<div id="fields"></div><textarea id="note" placeholder="记录问题和时间点"></textarea>
<br><label><input id="ok" type=checkbox>已人工复核本条</label>
<script>
const data=PAYLOAD,$=id=>document.getElementById(id);let i=0,answers=data.rows.map(r=>({id:r.id,scores:r.scores,note:'',checked:false}));
function count(){ $('progress').textContent=answers.filter(a=>a.checked).length+'/'+answers.length }
data.rows.forEach((r,j)=>$('jump').add(new Option((j+1)+' '+r.group,j)));
function draw(){
 const r=data.rows[i],a=answers[i];$('jump').value=i;$('vid').src='media/'+r.id+'.mp4';
 $('desc').textContent=r.id+' · '+r.type+' ｜需求候选：'+(r.request||'缺失')+' ｜生成提示：'+(r.prompt||'缺失或合成片');
 $('fields').replaceChildren();$('ok').checked=a.checked;$('note').value=a.note;
 for(const [k,name] of Object.entries(data.dims)){
 let l=document.createElement('label'),s=document.createElement('select');l.textContent=name;
 let na=r.na.includes(k);s.add(new Option(na?'不适用':'未评 / 无依据',''));
 if(!na){s.add(new Option('1 通过','1'));s.add(new Option('0 不通过','0'))}
 s.disabled=na;s.value=a.scores[k]??'';s.onchange=()=>{a.scores[k]=s.value===''?null:Number(s.value);a.checked=$('ok').checked=false;count()};
 l.append(s);$('fields').append(l)}
 $('note').oninput=()=>a.note=$('note').value;$('ok').onchange=()=>{a.checked=$('ok').checked;count()};count()}
$('prev').onclick=()=>{if(i>0){i--;draw()}};$('next').onclick=()=>{if(i+1<answers.length){i++;draw()}};
$('jump').onchange=()=>{i=Number($('jump').value);draw()};
$('save').onclick=()=>{let a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify({source:data.source,answers},null,2)],{type:'application/json'}));a.download='quality_labels.json';a.click()};
$('load').onchange=async e=>{try{let x=JSON.parse(await e.target.files[0].text());if(x.source!==data.source||x.answers.length!==data.rows.length||!data.rows.every((r,j)=>x.answers[j].id===r.id&&x.answers[j].scores))throw Error();answers=x.answers;i=Math.max(0,answers.findIndex(a=>!a.checked));draw()}catch{alert('进度文件不匹配')}};draw()
</script>"""

def sha(p):
    with p.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()

def na(r):
    a=set(r["not_applicable"])
    if not r.get("original_request"): a.add("instruction_following")
    return sorted(a)

def main():
    rows=[json.loads(s) for s in src.read_text(encoding="utf-8").splitlines() if s.strip()]
    if len(rows)!=33 or len({r["sha256"] for r in rows})!=33: raise ValueError("inventory mismatch")
    rows.sort(key=lambda r:r["video_id"])
    if any(r["video_id"]!="video_"+r["sha256"][:16] for r in rows): raise ValueError("invalid ID")
    out.mkdir(exist_ok=True)
    if len(sys.argv)==1:
        cards=[]
        for r in rows:
            if sha(Path(r["video_path"]))!=r["sha256"]: raise ValueError(r["video_path"])
            cards.append(dict(id=r["video_id"],group=r["content_group_id"],type=r["video_type"],
                request=r.get("original_request"),prompt=r.get("source_prompt"),na=na(r),
                scores={k:None if k in na(r) else r["human_scores"].get(k) for k in dims}))
        payload=json.dumps(dict(rows=cards,source=sha(src),dims=dims),ensure_ascii=False).replace("<",r"\u003c")
        dest=out/"review_pack.zip"
        with zipfile.ZipFile(dest,"x") as z:
            z.writestr("review.html",page.replace("PAYLOAD",payload))
            for r in rows: z.write(r["video_path"],"media/"+r["video_id"]+".mp4")
        print(dest,len(rows),"videos",round(dest.stat().st_size/1048576,1),"MiB")
        return
    data=json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    if data["source"]!=sha(src) or len(data["answers"])!=len(rows): raise ValueError("source mismatch")
    counts=Counter()
    for r,a in zip(rows,data["answers"]):
        s=a["scores"]
        if a["id"]!=r["video_id"] or a["checked"] is not True or set(s)!=set(dims): raise ValueError("check "+r["video_id"])
        for k,v in s.items():
            if v is not None:
                if type(v)!=int or v not in (0,1) or k in na(r): raise ValueError((a["id"],k))
                counts[k]+=1
        r["prior_human_scores"]=r["human_scores"]
        r["human_scores"]=s
        r["v131_note"]=a["note"]
        r["v131_reviewed"]=True
        r["annotation_status"]="complete" if all(s[k]!=None for k in dims if k not in r["not_applicable"]) else "partial"
    dest=out/"reviewed.jsonl"
    with dest.open("x",encoding="utf-8") as f:
        for r in rows: print(json.dumps(r,ensure_ascii=False),file=f)
    print(dest,len(rows),dict(counts))

if __name__=="__main__": main()
