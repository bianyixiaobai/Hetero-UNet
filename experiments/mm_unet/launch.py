"""Single-GPU training and inference. Use pipeline.sh to set paths."""
import sys, os, json, random
from pathlib import Path
import numpy as np
import torch
from nnunetv2.training.nnUNetTrainer.nnUNetTrainerMMFlare import nnUNetTrainerMMFlare
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor


def main(mode):
    random.seed(1234)
    np.random.seed(1234)
    torch.manual_seed(1234)
    torch.set_num_threads(1)
    ds="Dataset701_AbdomenCT"
    prep=Path(os.environ["nnUNet_preprocessed"])/ds
    raw=Path(os.environ["nnUNet_raw"])/ds
    work=Path(os.environ["MM_WORK"])
    plan=json.loads((prep/"nnUNetPlans.json").read_text())
    dataset=json.loads((prep/"dataset.json").read_text())
    ref=Path(__file__).parent/"reference"
    if dataset["labels"]!=json.loads((ref/"dataset.json").read_text())["labels"]:
        raise ValueError("FLARE label mapping changed")
    cfg=plan["configurations"]["3d_fullres"]
    baseline=json.loads((ref/"plans.json").read_text())["configurations"]["3d_fullres"]
    for key in ("spacing","patch_size","batch_size","pool_op_kernel_sizes","conv_kernel_sizes","data_identifier","batch_dice"):
        if cfg[key]!=baseline[key]:
            raise ValueError(key)
    if plan["dataset_name"]!=ds or plan["plans_name"]!="nnUNetPlans":
        raise ValueError("unexpected dataset or plans")
    cases={p.stem for p in (prep/cfg["data_identifier"]).glob("*.npz") if not p.stem.endswith("_segFromPrevStage")}
    if len(cases)!=50 or cases!={p.name[:-7] for p in (raw/"labelsTr").glob("*.nii.gz")}:
        raise ValueError("Training IDs")
    for sub,suffix in [("imagesVal","_0000.nii.gz"),("labelsVal",".nii.gz")]:
        if {p.name for p in (raw/sub).glob("*.nii.gz")}!={f"FLARETs_{i:04d}{suffix}" for i in range(1,51)}:
            raise ValueError(sub)
    if mode=="audit":
        print("FLARE plans, labels, training and validation identifiers passed")
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    tr=nnUNetTrainerMMFlare(plan,"3d_fullres","all",dataset)
    folder=Path(tr.output_folder)
    if (tr.batch_size,tr.num_epochs,tr.initial_lr)!=(2,1000,0.01):
        raise ValueError("Training schedule changed")
    print(mode,folder,torch.cuda.get_device_name())
    if mode in ("train","resume"):
        import wandb
        if (folder/"checkpoint_final.pth").exists():
            raise RuntimeError("Already trained")
        if mode=="train" and list(folder.glob("checkpoint*.pth")):
            raise RuntimeError("Use resume or choose another MM_WORK")
        with wandb.init(mode="disabled",project="MMFlare"):
            if mode=="resume":
                tr.load_checkpoint(str(folder/"checkpoint_latest.pth"))
                if not tr.optimizer.state or not tr.grad_scaler.is_enabled():
                    raise RuntimeError("No optimizer state or AMP")
            tr.run_training()
        for name in ("best","final"):
            if not (folder/f"checkpoint_{name}.pth").is_file():
                raise RuntimeError("Checkpoint missing")
    elif mode=="predict":
        if not (folder/"checkpoint_final.pth").is_file():
            raise RuntimeError("Incomplete training")
        predictor=nnUNetPredictor(tile_step_size=.5,use_gaussian=True,use_mirroring=False,
                                  perform_everything_on_device=False)
        predictor.initialize_from_trained_model_folder(str(folder.parent),["all"],"checkpoint_best.pth")
        predictor.predict_from_files(str(raw/"imagesVal"),str(work/"predictions"),
            save_probabilities=False,overwrite=True,num_processes_preprocessing=1,
            num_processes_segmentation_export=1)
    else:
        raise ValueError(mode)


if __name__=="__main__":
    main(sys.argv[1])
