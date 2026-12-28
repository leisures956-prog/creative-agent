"""Build an internal source snapshot from the Ubuntu project root."""
from pathlib import Path
import sys,os,hashlib,json,re,subprocess,tempfile,zipfile,collections
R=Path.cwd()
A=Path("results/v1.44/audit_9gmz15x3")
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def check(x,msg):
    if not x: raise SystemExit(msg)
def verify(folder):
    for line in (folder/"SHA256SUMS").read_text(encoding="utf8").splitlines():
        h,f=line.split("  ",1)
        p=folder/f
        check(p.is_file() and sha(p)==h,"hash mismatch "+str(p))
def main():
    check((R/"src/creative_agent/workflow/runner.py").is_file(),"run from project root")
    for line in (A/"SHA256SUMS").read_text(encoding="utf8").splitlines():
        h,f=line.split("  ",1)
        check(sha(Path(f))==h,"audit input changed "+f)
    root=R/"results/v1.44.2.1"
    root.mkdir(exist_ok=True)
    out=Path(tempfile.mkdtemp(prefix="build_",dir=root))
    print("BUILD_DIR",out,flush=True)
    tree=out/"snapshot"
    skipped=[]; flags=[]; groups=collections.defaultdict(list)
    def write(rel,b):
        q=tree/rel
        q.parent.mkdir(parents=True,exist_ok=True)
        q.write_bytes(b)
    def copy(p,rel=None):
        check(p.resolve().is_relative_to(R) and not p.is_symlink() and p.is_file(),"unsafe "+str(p))
        b=p.read_bytes()
        check(len(b)<=8388608,"oversize "+str(p))
        t=b.decode("utf-8-sig")
        check(not re.search(r"-----BEGIN (?:[A-Z ]+ )?PRIVATE KEY-----|hf_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9_-]{32,}|://[^/\s:]+:[^/\s]+@",t),"inspect possible secret "+str(p))
        if re.search(r"/mnt/|/home/|/share/|[A-Za-z]:[\\/]|(?i:api_key|password|access_token)",t):flags.append(str(p))
        write(rel or p,b)
    for f in ("pyproject.toml","requirements.txt","README.md",".gitignore"):
        copy(Path(f),"docs/previous_README.md" if f=="README.md" else f)
    fixture=Path("data/benchmark/article_video/article_video_cases.jsonl")
    cases=[json.loads(line) for line in fixture.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    check(len(cases)==20 and all(isinstance(x,dict) for x in cases),"expected 20 case objects")
    copy(fixture)
    check(sha(tree/fixture)==sha(fixture),"fixture copy mismatch")
    print("FIXTURE_OK",len(cases),sha(fixture))
    for folder in ("src","scripts","tests","configs","docs"):
        for p in sorted(Path(folder).rglob("*")):
            if p.is_symlink() or any(q.startswith(".") or q=="__pycache__" or q.endswith(".egg-info") for q in p.parts):continue
            if not p.is_file():continue
            if p.suffix.lower() not in {".py",".sh",".md",".toml",".json",".yaml",".yml",".txt",".ini",".csv",".jsonl",".rst",".cfg",".typed"} or re.search("secret|credential|private_key",p.name,re.I):
                skipped.append(str(p));continue
            copy(p)
            if folder=="scripts" and p.suffix==".py":
                m=re.match(r"v1_(\d+)",p.name)
                n=int(m[1]) if m else 0
                k="其他及基础工具" if not n else "生成与工作流" if n<=30 else "视频质量与复核" if n<=36 else "策略后训练与审计"
                groups[k].append(p.as_posix())
    for name in ("audit.json","summary.json","REPORT.md"):
        copy(A/name,"evidence/"+name)
    copy(Path("results/v1.44/pytest.log"),"evidence/original_pytest.log")
    for p in sorted(R.glob("requirements-*.txt"))+sorted(R.glob("environment-*.yml")):
        copy(Path(p.name),"environments/history/"+p.name)
    lines=["# 脚本索引","","按版本粗分。训练和生成脚本依赖外部数据、环境或模型，运行前请检查路径与输出目录。"]
    for k,paths in sorted(groups.items()):
        lines+=["","## "+k,""]+["- ["+s+"](../"+s+")" for s in paths]
    write("docs/SCRIPT_INDEX.md","\n".join(lines).encode())
    write("README.md", """# 多模态创作 Agent · v1.44.2.1 内部源码快照

从 src/creative_agent/workflow/runner.py 阅读主流程。tools 封装工具，providers 接入本地模型，article_video 负责分镜与质量处理。
后训练和评测为独立实验，未证明 GRPO 可以改善实际成片。

- [脚本索引](docs/SCRIPT_INDEX.md)
- [实验摘要](evidence/REPORT.md)
- [历史说明](docs/previous_README.md)

在已有 creative-agent-v1 环境中，从本目录运行以下命令。

    sha256sum -c SHA256SUMS
    PYTHONPATH=src python -m pytest -q

原工程测试日志只代表原工程。独立副本测试结果见构建目录 verification.json。
历史环境文件仅供参考。仅附带文章分镜测试所需的 20 条样本。未包含模型、其他数据、原始结果目录、第三方源码或媒体。
完整后训练复现仍需原工程的外部资源。含内部路径，外发前需检查隐私、凭据和许可。
""".encode())
    files=sorted(p for p in tree.rglob("*") if p.is_file())
    write("SHA256SUMS","".join(sha(p)+"  "+p.relative_to(tree).as_posix()+"\n" for p in files).encode())
    verify(tree)
    z=out/"creative_agent_v1_44_2_1_internal.zip"
    with zipfile.ZipFile(z,"w",zipfile.ZIP_DEFLATED) as a:
        for p in files+[tree/"SHA256SUMS"]:a.write(p,p.relative_to(tree).as_posix())
    dest=out/"unpacked"
    with zipfile.ZipFile(z) as a:a.extractall(dest)
    verify(dest)
    (out/"review_paths.json").write_text(json.dumps(dict(inspect=flags,excluded=skipped),ensure_ascii=False,indent=2),encoding="utf8")
    (out/"archive.sha256").write_text(sha(z)+"  "+z.name+"\n")
    check(sha(dest/fixture)==sha(fixture),"archive fixture mismatch")
    env=dict(os.environ,PYTHONPATH=str(dest/"src"),CUDA_VISIBLE_DEVICES="",HF_HUB_OFFLINE="1",PYTHONDONTWRITEBYTECODE="1")
    log=out/"snapshot_pytest.log"
    with log.open("w") as f:
        code=subprocess.run([sys.executable,"-m","pytest","-q","-p","no:cacheprovider"],cwd=dest,env=env,stdout=f,stderr=subprocess.STDOUT).returncode
    t=log.read_text(errors="replace")
    print(t[-900:])
    verify(dest)
    ok=code==0 and bool(re.search(r"\b87 passed\b",t))
    result=dict(fixture_cases=len(cases),fixture_sha256=sha(fixture),files=len(files),scripts=sum(map(len,groups.values())),test_files=len(list(tree.rglob("test_*.py"))),zip_bytes=z.stat().st_size,review_paths=len(flags),excluded=len(skipped),pytest_exit=code,matched_87=ok,python=sys.version,archive_sha256=sha(z))
    (out/"verification.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
    print("SNAPSHOT_OK" if ok else "SNAPSHOT_NEEDS_REVIEW",out)
    if not ok:sys.exit(1)
if __name__=="__main__":main()
