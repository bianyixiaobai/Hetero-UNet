"""Score native-grid FLARE masks using the six-group surface evaluation."""
from pathlib import Path
import sys
import nibabel as nib
import numpy as np
import pandas as pd
from scipy.ndimage import find_objects
from metrics import organs, tol, distances, measure, validate


def score(gtfile, predfile):
    g,p = nib.load(gtfile),nib.load(predfile)
    s = tuple(map(float,g.header.get_zooms()))
    if g.shape != p.shape or not np.allclose(g.affine,p.affine,atol=1e-4):
        raise ValueError(f"Geometry mismatch {predfile}")
    def read(img):
        a=np.asarray(img.dataobj)
        if not np.isin(np.unique(a), np.arange(14)).all():
            raise ValueError("Invalid labels")
        return a.astype(np.uint8)
    gt,pr=read(g),read(p)
    gb,pb=find_objects(gt,13),find_objects(pr,13)
    for j,o in enumerate(organs):
        boxes=[b for b in (gb[j],pb[j]) if b]
        roi=[slice(min(b[k].start for b in boxes),max(b[k].stop for b in boxes))
             for k in range(3)] if boxes else [slice(0,1)]*3
        if j+1 in (5,6,10) and gb[j]:
            roi[2]=slice(gb[j][2].start,gb[j][2].stop-1)
        x,y=gt[tuple(roi)]==j+1,pr[tuple(roi)]==j+1
        a,b=int(x.sum()),int(y.sum())
        r=dict(case=gtfile.name,organ=o,gt=a,pred=b,DSC=2*int((x&y).sum())/(a+b) if a+b else 1.,
               NSD=float(not (a or b)))
        if a and b:
            r.update(measure(distances(x,y,s),tol[j]))
        for key in ("DSC","NSD"):
            r[key]=round(float(r[key]),4)
        yield r


if __name__=="__main__":
    gt,pred,dest=map(Path,sys.argv[1:])
    validate()
    names={f"FLARETs_{i:04d}.nii.gz" for i in range(1,51)}
    for folder in (gt,pred):
        if {f.name for f in folder.glob("*.nii.gz")}!=names:
            raise ValueError(f"Expected exactly 50 volumes in {folder}")
    dest.mkdir(exist_ok=True,parents=True)
    rows=[]
    for name in sorted(names):
        rows.extend(score(gt/name,pred/name))
        print(name,flush=True)
    df=pd.DataFrame(rows)
    df.to_csv(dest/"pairs.csv",index=False)
    keys=["DSC","NSD","ASSD","HD95","BF1","BF2","BF3"]
    df[["DSC","NSD","BF1","BF2","BF3"]]*=100
    for group in ["case","organ"]:
        df.groupby(group)[keys].mean().to_csv(dest/(group+".csv"))
    summary=df.groupby("case")[keys].mean().mean()
    summary["valid"]=df.ASSD.count()
    print(summary)
    summary.to_csv(dest/"overall.csv")
