"""FLARE protocol adapter for bxie9/MM-UNet, AMOS-CT configuration."""
import os
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer


def inner(xz, conv, bias, proj, dt, A, B, C, D, delta_bias, delta_softplus):
    # Upstream v2 already reverses xz, combines directions and projects out.
    assert B is None and C is None and delta_softplus
    x, z = xz.chunk(2, dim=1)
    length = x.shape[-1]
    x = F.silu(F.conv1d(x, conv, bias, padding=conv.shape[-1]-1,
                        groups=x.size(1))[..., :length])
    rank, state = dt.shape[1], A.shape[1]
    r, b, c = F.linear(x.transpose(1, 2), proj).split([rank, state, state], -1)
    delta = F.linear(r, dt).transpose(1, 2)
    if x.is_cuda:
        from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
        return selective_scan_fn(x, delta, A, b.transpose(1, 2).contiguous(),
                                 c.transpose(1, 2).contiguous(), D, z=z,
                                 delta_bias=delta_bias, delta_softplus=True)
    # CPU verification only. Chunked inclusive associative scan of affine maps.
    delta = F.softplus(delta + delta_bias[None, :, None])
    h = 0
    parts = []
    for start in range(0, length, 64):
        s = slice(start, start+64)
        t = delta[:, :, s, None]
        a = (t * A[:, None, :]).exp()
        v = t * x[:, :, s, None] * b[:, None, s]
        offset = 1
        while offset < a.size(2):
            v = torch.cat((v[:, :, :offset], v[:, :, offset:] +
                           a[:, :, offset:] * v[:, :, :-offset]), 2)
            a = torch.cat((a[:, :, :offset], a[:, :, offset:] * a[:, :, :-offset]), 2)
            offset *= 2
        states = a * h + v
        h = states[:, :, -1:]
        parts.append((states * c[:, None, s]).sum(-1))
    return (torch.cat(parts, 2) + D[:, None] * x) * F.silu(z)


def architecture():
    import nnunetv2
    from types import ModuleType
    import sys
    path = Path(os.environ["MM_UPSTREAM"]) / "nnUNet/nnunetv2/mamba_unet"
    if not (path / "bimamba.py").is_file():
        raise FileNotFoundError(path)
    # Expose only this subpackage, never shadow the project's nnU-Net.
    key = "nnunetv2.mamba_unet"
    if key not in sys.modules:
        mod = ModuleType(key)
        mod.__path__ = [str(path)]
        sys.modules[key] = nnunetv2.mamba_unet = mod
    if key + ".bimamba" not in sys.modules:
        # Original optional import handlers unpack None into two or four names.
        src = path / "bimamba.py"
        code = src.read_text(encoding="utf-8").replace(
            "causal_conv1d_fn, causal_conv1d_update = None",
            "causal_conv1d_fn, causal_conv1d_update = None, None").replace(
            "= None, None, None, None, None", "= None, None, None, None")
        sub = ModuleType(key + ".bimamba")
        sub.__file__ = str(src)
        exec(compile(code, str(src), "exec"), sub.__dict__)
        sys.modules[sub.__name__] = sys.modules[key].bimamba = sub
    from nnunetv2.mamba_unet import bimamba
    bimamba.mamba_inner_fn_no_out_proj = inner
    from nnunetv2.mamba_unet.mamba_unet_b2_24_1 import ResidualEncoderUNet_Mamba_B2
    return ResidualEncoderUNet_Mamba_B2


class nnUNetTrainerMMFlare(nnUNetTrainer):
    @staticmethod
    def build_network_architecture(plans_manager, dataset_json, configuration_manager,
                                   num_input_channels, enable_deep_supervision=True):
        from dynamic_network_architectures.initialization.weight_init import init_last_bn_before_add_to_0
        cfg = configuration_manager
        classes = plans_manager.get_label_manager(dataset_json).num_segmentation_heads
        if classes != 14 or num_input_channels != 1 or len(cfg.conv_kernel_sizes) != 6:
            raise ValueError("Expected FLARE CT, 14 labels, six stages")
        net = architecture()(
            input_channels=1, n_stages=6, features_per_stage=[32,64,128,256,320,320],
            conv_op=nn.Conv3d, kernel_sizes=cfg.conv_kernel_sizes,
            strides=cfg.pool_op_kernel_sizes, num_classes=classes,
            deep_supervision=enable_deep_supervision, n_blocks_per_stage=[1,3,4,6,6,6],
            n_conv_per_stage_decoder=[1]*5, conv_bias=True,
            norm_op=nn.InstanceNorm3d, norm_op_kwargs=dict(eps=1e-5, affine=True),
            dropout_op=None, dropout_op_kwargs=None, nonlin=nn.LeakyReLU,
            nonlin_kwargs=dict(inplace=True))
        net.apply(init_last_bn_before_add_to_0)
        return net
