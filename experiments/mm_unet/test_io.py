"""Metadata-only preflight and archive regression. Never uses real weights."""
from pathlib import Path
import tempfile,shutil,sys,subprocess,hashlib
from pipeline import HERE,DS,MODEL,archive

with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)
    data=root/"data"
    prep=data/"nnUNet_preprocessed"/DS
    raw=data/"nnUNet_raw"/DS
    prep.mkdir(parents=True)
    shutil.copyfile(HERE/"reference/plans.json",prep/"nnUNetPlans.json")
    shutil.copyfile(HERE/"reference/dataset.json",prep/"dataset.json")
    for directory,pattern in [(prep/"nnUNetPlans_3d_fullres","train{:04d}.npz"),
                              (raw/"labelsTr","train{:04d}.nii.gz"),
                              (raw/"imagesVal","FLARETs_{:04d}_0000.nii.gz"),
                              (raw/"labelsVal","FLARETs_{:04d}.nii.gz"),
                              (root/"predictions","FLARETs_{:04d}.nii.gz")]:
        directory.mkdir(parents=True)
        for i in range(1,51):
            (directory/pattern.format(i)).touch()
    subprocess.run([sys.executable,str(HERE/"pipeline.py"),"audit","--data",str(data),
                    "--work",str(root)],check=True)
    fold=root/"results"/DS/MODEL/"fold_all"
    fold.mkdir(parents=True)
    for f in ["checkpoint_best.pth","checkpoint_final.pth"]:
        (fold/f).write_bytes(b"synthetic")
    (root/"scores").mkdir()
    (root/"scores/overall.csv").touch()
    archive(root)
    tar=next(root.glob("*.tar"))
    assert hashlib.sha256(tar.read_bytes()).hexdigest()==tar.with_suffix(".tar.sha256").read_text().split()[0]
    print("PASS metadata and archive")
