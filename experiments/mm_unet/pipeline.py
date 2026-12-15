"""Explicit phases, single GPU. No auto-shutdown or external transfers."""
import argparse
import datetime
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
PIN="30b96a47d342c68074258239a53e8b058558b36c"
DS="Dataset701_AbdomenCT"
MODEL="nnUNetTrainerMMFlare__nnUNetPlans__3d_fullres"


def digest(stream):
    h=hashlib.sha256()
    for block in iter(lambda:stream.read(1048576),b""):
        h.update(block)
    return h.hexdigest()


def archive(work):
    fold=work/"results"/DS/MODEL/"fold_all"
    for f in [fold/"checkpoint_best.pth",fold/"checkpoint_final.pth",work/"scores/overall.csv"]:
        if not f.is_file():
            raise FileNotFoundError(f)
    if len(list((work/"predictions").glob("*.nii.gz")))!=50:
        raise RuntimeError("Missing predictions")
    files={}
    for name in ("results","logs","scores","predictions","source"):
        for f in (work/name).rglob("*"):
            if f.is_file():
                with f.open("rb") as s:
                    files[f.relative_to(work).as_posix()]=digest(s)
    manifest=work/"SHA256SUMS"
    manifest.write_text("".join(f"{v}  {k}\n" for k,v in files.items()))
    dest=work/("MMFlare-"+datetime.datetime.now().strftime("%Y%m%d-%H%M%S")+".tar")
    with tarfile.open(dest,"x") as tar:
        for key in files:
            tar.add(work/key,arcname=key)
        tar.add(manifest,arcname=manifest.name)
    with tarfile.open(dest) as tar:
        for key,value in files.items():
            if digest(tar.extractfile(key))!=value:
                raise RuntimeError(key)
    with dest.open("rb") as s:
        dest.with_suffix(".tar.sha256").write_text(digest(s)+"  "+dest.name+"\n")
    print("Verified",dest)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("phase", choices=["local","audit","cuda","train","resume","predict","score","archive","all"])
    ap.add_argument("--upstream",type=Path,default=ROOT.parent/"upstream")
    ap.add_argument("--data",type=Path,default=Path("/hy-tmp/data"))
    ap.add_argument("--work",type=Path,required=True)
    args=ap.parse_args()
    work=args.work.resolve()
    data=args.data.resolve()
    up=args.upstream.resolve()
    logs=work/"logs"
    logs.mkdir(exist_ok=True,parents=True)
    if args.phase=="archive":
        archive(work)
        return
    def git(path,*cmd):
        return subprocess.check_output(["git","-C",str(path),*cmd],text=True).strip()
    if git(up,"rev-parse","HEAD")!=PIN or git(up,"status","--porcelain","--","nnUNet/nnunetv2/mamba_unet"):
        raise RuntimeError("Official architecture path changed")
    timestamp=datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        runtime=Path(tmp)/"nnunetv2"
        shutil.copytree(ROOT/"Hetero-UNet/umamba/nnunetv2",runtime,
                        ignore=shutil.ignore_patterns("__pycache__","*.pyc"))
        shutil.copyfile(HERE/"export_prediction.py",runtime/"inference/export_prediction.py")
        env=dict(os.environ,MM_UPSTREAM=str(up),MM_WORK=str(work),
                 nnUNet_raw=str(data/"nnUNet_raw"),nnUNet_preprocessed=str(data/"nnUNet_preprocessed"),
                 nnUNet_results=str(work/"results"),nnUNet_compile="false",
                 PYTHONPATH=os.pathsep.join([tmp,str(ROOT/"Hetero-UNet/evaluation")]),
                 WANDB_MODE="disabled",TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1",PYTHONUTF8="1")
        log=logs/(timestamp+"-"+args.phase+".log")
        def run(script,*params,check=False):
            e=env.copy()
            if check:
                e["nnUNet_results"]=str(work/"diagnostics")
            cmd=[sys.executable,"-u",str(HERE/script),*map(str,params)]
            with log.open("a",encoding="utf-8") as f:
                print(cmd,file=f,flush=True)
                with subprocess.Popen(cmd,env=e,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                      encoding="utf-8",errors="replace") as proc:
                    for line in proc.stdout:
                        print(line,end="",flush=True)
                        print(line,end="",file=f,flush=True)
                    if proc.wait():
                        raise RuntimeError(f"{script} failed, see {log}")
        revision=git(ROOT,"rev-parse","HEAD")
        log.write_text(revision+" "+PIN+"\n",encoding="utf-8")
        if args.phase=="local":
            run("scan_check.py")
            run("check.py",HERE/"reference","cpu",check=True)
            return
        phases=["audit","cuda","train","predict","score","archive"] if args.phase=="all" else [args.phase]
        for phase in phases:
            if phase=="cuda":
                run("scan_check.py","cuda")
                run("check.py",HERE/"reference","cuda",check=True)
            elif phase=="score":
                run("score.py",data/"nnUNet_raw"/DS/"labelsVal",work/"predictions",work/"scores")
            elif phase=="archive":
                archive(work)
            else:
                if phase=="train":
                    src=work/"source"
                    src.mkdir(exist_ok=True)
                    subprocess.run(["git","-C",str(ROOT),"archive","-o",str(src/"adapter.tar"),
                                    "HEAD","experiments/mm_unet","Hetero-UNet/umamba/nnunetv2",
                                    "Hetero-UNet/evaluation/SurfaceDice.py"],check=True)
                    subprocess.run(["git","-C",str(up),"archive","-o",str(src/"model.tar"),PIN,
                                    "nnUNet/nnunetv2/mamba_unet"],check=True)
                    (src/"packages.txt").write_bytes(subprocess.check_output([sys.executable,"-m","pip","freeze","--exclude-editable"]))
                run("launch.py",phase)


if __name__=="__main__":
    main()
