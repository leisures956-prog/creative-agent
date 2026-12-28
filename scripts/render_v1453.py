"""Regenerate the four figures from the recorded experimental counts. Python 3.11+."""
from pathlib import Path
from html import escape
from xml.etree import ElementTree as ET
out=Path('docs/assets/experiments')
out.mkdir(parents=True,exist_ok=True)
ink='#132e49'; muted='#425c73';blue='#225cc3';green='#00776a';purple='#6644b2';grey='#dfe8f2'
def box(x,y,w,h,c,r=5):
 a.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{c}"/>')
def t(x,y,s,n=20,c=ink,b=500,pos='start'):
 a.append(f'<text x="{x}" y="{y}" fill="{c}" font-size="{n}" font-weight="{b}" text-anchor="{pos}">{escape(str(s))}</text>')
def begin(i,title,source):
 global a
 a=[f'<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="492" viewBox="0 0 1120 492" role="img"><title>{title}</title><g font-family="Segoe UI,Microsoft YaHei,PingFang SC,Noto Sans CJK SC,sans-serif">']
 box(0,0,1120,492,'#ffffff',0);box(0,0,1120,6,blue,0)
 t(36,55,'0'+str(i),25,blue,700);t(94,55,title,29,ink,700);t(1080,54,source,18,muted,600,'end')
 box(36,80,1048,2,grey)
def end(name,note):
 box(28,424,1064,52,'#eff5fb',9);t(44,457,note,18,muted)
 svg='\n'.join(a+['</g></svg>','']);ET.fromstring(svg)
 (out/(name+'.svg')).write_bytes(svg.encode())
def bar(x,y,w,v,c):
 box(x,y-11,w,12,grey)
 if v:box(x,y-11,w*v,12,c)
def dual(i,title,version,labels,rows):
 begin(i,title,version)
 for x,k,c in [(36,'评测项',muted),(286,labels[0],blue),(613,labels[1],green),(1080,labels[2],muted)]:
  t(x,119,k,19,c,700,'end' if x==1080 else 'start')
 for j,(k,n,l,r,delta) in enumerate(rows):
  y=160+j*(54 if len(rows)==5 else 68)
  t(36,y,k,21)
  for x,count,c in [(286,l,blue),(613,r,green)]:
   t(x,y,f'{count}/{n}    {100*count/n:.2f}%',19,c,650)
   bar(x,y+21,261,count/n,c)
  t(1080,y,delta,20,ink,600,'end')
dual(1,'工具调用表现｜DPO 多答对 1 条','v1.39  /  134 个决策',['SFT','DPO','正确数变化'],[
 ('严格匹配',134,105,106,'+1'),('工具名称',105,105,105,'0'),('工具参数',105,77,78,'+1'),('视频时长',19,18,19,'+1'),('图片资源引用',46,19,19,'0')])
end('tool-policy','Base 的 134 条输出均触及 384 Token 上限，严格匹配为 0/134。各行有重叠，新增正确数不能相加。')
begin(2,'视觉质检｜D 组检出最多，仍漏检 29 项','v1.33–34  /  33 条视频')
for x,k in [(36,'方案'),(282,'Macro-F1  ·  0–1'),(596,'缺陷召回  ·  0–100%'),(933,'误报'),(1009,'已评分')]:t(x,119,k,18,muted,600)
for j,(k,f,h,fp,n) in enumerate([('A   单帧',.447581,0,1,137),('B   八帧',.535798,4,2,164),('C   规则调整',.545205,4,1,166),('D   逐项证据',.606564,8,4,170),('E   十六帧',.511026,3,2,170)]):
 y=162+55*j;c=green if j==3 else blue
 if j==3:box(25,y-31,1070,48,'#e5f7f1')
 t(36,y,k,20,ink,600);bar(282,y,186,f,c);t(483,y,f'{f:.4f}',19,c,650)
 bar(596,y,134,h/37,c);t(746,y,f'{h}/37   {h/37:.2%}',18,c,650);t(951,y,fp);t(1009,y,f'{n}/170',18)
end('visual-judge','Macro-F1 仅统计各组已评分项。召回分母固定为全部 37 个缺陷。D 与 E 共同覆盖 170 项。')
begin(3,'奖励信号｜哪些请求能产生组内差异？','v1.40.3–42  /  策略采样')
for x,k in [(36,'任务与采样设置'),(433,'奖励有差异的组占比  ·  0–25%'),(839,'组数'),(1002,'占比')]:t(x,119,k,18,muted,600)
for j,(k,h,n) in enumerate([('原始任务 · 自由生成 G4',5,448),('高难度任务 · 自由生成 G8',1,196),('受限动作 · 训练前探测 G8',39,196),('受限动作 · 训练期间 G8',41,196)]):
 y=171+64*j;t(36,y,k,21);c=purple if j>1 else blue
 bar(433,y,350,h/n*4,c);t(839,y,f'{h}/{n}',20);t(1080,y,f'{h/n:.2%}',21,c,700,'end')
t(36,403,'G 表示每个请求的采样次数。同组内至少出现两种奖励值，才计入上表分子。',18,muted)
end('reward-signal','任务、采样次数和动作空间有变化。这里衡量训练信号的可用性，不能用于估算准确率提升。')
dual(4,'GRPO 回归｜自由生成结果保持不变','v1.43  /  同轮评测',['DPO','DPO + GRPO','纠正 / 退步'],[
 ('留出集 · 原序菜单',42,12,13,'1 / 0'),('留出集 · 换序菜单',42,11,11,'1 / 1'),('留出集 · 自由生成',42,17,17,'0 / 0'),('旧任务 · 严格匹配',134,105,105,'1 / 1')])
end('holdout','前三行复用同一批 42 个请求。两种菜单下，两模型的反事实成对全对均为 0/21。旧任务采用本轮 DPO 基线。')
