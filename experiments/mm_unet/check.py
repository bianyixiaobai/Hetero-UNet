"""Run on isolated result paths only. No patient scans or pre-trained weights."""
import os, sys, tempfile, json
from pathlib import Path
import torch
from nnunetv2.training.nnUNetTrainer.nnUNetTrainerMMFlare import nnUNetTrainerMMFlare, inner

torch.set_num_threads(4)
torch.manual_seed(1234)
root = Path(sys.argv[1])
device = torch.device(sys.argv[2] if len(sys.argv)>2 else "cpu")
def trainer():
    t = nnUNetTrainerMMFlare(json.loads((root/"plans.json").read_text()),
        "3d_fullres", "all", json.loads((root/"dataset.json").read_text()), device=device)
    t.initialize()
    return t

if __name__ == "__main__":
    t = trainer()
    net = t.network
    print("params",sum(p.numel() for p in net.parameters()))
    shape = (16,32,32) if device.type=="cpu" else (40,224,192)
    x = torch.randn(2,1,*shape,device=device)
    sizes = [(shape[0]//d,shape[1]//w,shape[2]//w) for d,w in [(1,1),(1,2),(2,4),(4,8),(8,16)]]
    targets = [torch.randint(14,(2,1,*s),device=device) for s in sizes]
    with torch.autocast(device.type, enabled=device.type=="cuda"):
        out = net(x)
        print([tuple(v.shape) for v in out])
        assert [tuple(v.shape) for v in out]==[(2,14,*s) for s in sizes]
        loss=t.loss(out, targets)
    if t.grad_scaler:
        t.grad_scaler.scale(loss).backward()
        t.grad_scaler.unscale_(t.optimizer)
    else:
        loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
    for suffix in ("A_log","A_b_log"):
        grads=[p.grad for n,p in net.named_parameters() if n.endswith(suffix)]
        print(suffix,len(grads),sum(float(g.norm()) for g in grads))
        assert grads and all(g.norm()>0 for g in grads)
    torch.nn.utils.clip_grad_norm_(net.parameters(),12)
    if t.grad_scaler:
        t.grad_scaler.step(t.optimizer)
        t.grad_scaler.update()
    else:
        t.optimizer.step()
    print("loss",loss.item())
    t.optimizer.zero_grad(set_to_none=True)
    del out,loss
    def infer(tr):
        tr.network.eval()
        tr.set_deep_supervision_enabled(False)
        with torch.no_grad():
            return tr.network(x[:1]).cpu()
    with tempfile.TemporaryDirectory() as folder:
        path = str(Path(folder)/"check.pth")
        t.save_checkpoint(path)
        ref = infer(t)
        momentum=next(iter(t.optimizer.state.values()))["momentum_buffer"].clone()
        del net,t
        u=trainer()
        u.load_checkpoint(path)
        assert u.current_epoch==1 and torch.equal(momentum,next(iter(u.optimizer.state.values()))["momentum_buffer"])
        got=infer(u)
        torch.testing.assert_close(ref,got,rtol=0,atol=0)
        u.network.train()
        u.set_deep_supervision_enabled(True)
        result=u.train_step(dict(data=x,target=targets))
        print("PASS resume epoch",u.current_epoch,"max_diff",float((ref-got).abs().max()),"next",result)
        assert torch.isfinite(torch.as_tensor(result["loss"]))
        if device.type=="cuda":
            print("peak bytes",torch.cuda.max_memory_allocated())
        else:
            from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
            import shutil
            del u
            model=Path(folder)
            (model/"fold_all").mkdir()
            Path(path).rename(model/"fold_all/checkpoint_best.pth")
            shutil.copyfile(root/"dataset.json",model/"dataset.json")
            plans=json.loads((root/"plans.json").read_text())
            plans["configurations"]["3d_fullres"]["patch_size"]=list(shape)
            (model/"plans.json").write_text(json.dumps(plans))
            predictor=nnUNetPredictor(tile_step_size=.5,use_gaussian=True,use_mirroring=False,
                                      perform_everything_on_device=False,device=device)
            predictor.initialize_from_trained_model_folder(str(model),["all"],"checkpoint_best.pth")
            predictor.network.load_state_dict(predictor.list_of_parameters[0])
            vol=torch.cat([x[0],x[0,:,:4]],dim=1)
            pred=predictor.predict_sliding_window_return_logits(vol)
            assert pred.shape==(14,20,32,32) and torch.isfinite(pred).all()
            print("PASS native predictor, overlapping windows",tuple(pred.shape))
