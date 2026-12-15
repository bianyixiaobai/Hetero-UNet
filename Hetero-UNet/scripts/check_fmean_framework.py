#!/usr/bin/env python
"""Synthetic CPU check of the F-Mean trainer, checkpointing and predictor wiring.

Mirrors check_stage2_framework.py: real nnU-Net residual encoder/decoder,
original MHA/MLP, nnU-Net loss, optimizer/validation and checkpoint selection,
with an explicit CPU Mamba test double. Additionally checks F-Mean-specific
properties: parameter count equals the A baseline, the equal-weight config is
recorded, checkpoint save/load/resume round-trips, and the trainer is
discoverable by its -tr name. No clinical data or GPU is used. This is NOT the
deployment smoke test; run the real CUDA environment check before training.
"""

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
import types


def synthetic_plans(dim):
    patch = [8, 16, 16] if dim == 3 else [16, 16]
    name = '3d_fullres' if dim == 3 else '2d'
    config = {
        'data_identifier': 'synthetic_' + name, 'preprocessor_name': 'DefaultPreprocessor',
        'batch_size': 2, 'patch_size': patch, 'median_image_size_in_voxels': patch,
        'spacing': [1.] * dim, 'normalization_schemes': ['ZScoreNormalization'],
        'use_mask_for_norm': [False], 'UNet_class_name': 'PlainConvUNet',
        'UNet_base_num_features': 8, 'unet_max_num_features': 32,
        'n_conv_per_stage_encoder': [1, 1, 1], 'n_conv_per_stage_decoder': [1, 1],
        'num_pool_per_axis': [2] * dim,
        'pool_op_kernel_sizes': [[1] * dim, [2] * dim, [2] * dim],
        'conv_kernel_sizes': [[3] * dim] * 3,
        'batch_dice': True,
        'resampling_fn_data': 'resample_data_or_seg_to_shape',
        'resampling_fn_data_kwargs': {'is_seg': False, 'order': 3, 'order_z': 0},
        'resampling_fn_seg': 'resample_data_or_seg_to_shape',
        'resampling_fn_seg_kwargs': {'is_seg': True, 'order': 1, 'order_z': 0},
        'resampling_fn_probabilities': 'resample_data_or_seg_to_shape',
        'resampling_fn_probabilities_kwargs': {'is_seg': False, 'order': 1, 'order_z': 0},
    }
    return {
        'dataset_name': 'Dataset999_FMeanSynthetic', 'plans_name': 'SyntheticPlans',
        'image_reader_writer': 'SimpleITKIO', 'transpose_forward': list(range(dim)),
        'transpose_backward': list(range(dim)), 'configurations': {name: config},
        'original_median_spacing_after_transp': [1.] * dim,
        'original_median_shape_after_transp': patch,
    }, name


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, help='Isolated directory for synthetic artifacts')
    args = parser.parse_args(argv)
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    for key, sub in [('nnUNet_raw', 'raw'), ('nnUNet_preprocessed', 'preprocessed'),
                     ('nnUNet_results', 'results')]:
        os.environ[key] = str(output / sub)
        (output / sub).mkdir(exist_ok=True)
    os.environ['nnUNet_compile'] = 'false'
    os.environ['WANDB_MODE'] = 'disabled'
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'umamba'))
    import torch
    from torch import nn
    from torch.nn import functional as functional
    torch.set_num_threads(1)

    # Stubs are installed only by this explicit diagnostic process. Production
    # training imports the real mamba_ssm and cannot silently use these stubs.
    class CpuMambaTestDouble(nn.Module):
        def __init__(self, d_model, **kwargs):
            super().__init__()
            self.projection = nn.Linear(d_model, d_model)

        def forward(self, tokens):
            return self.projection(tokens).tanh()

    stub = types.ModuleType('mamba_ssm')
    stub.Mamba = CpuMambaTestDouble
    sys.modules['mamba_ssm'] = stub
    tracking_stub = types.ModuleType('wandb')
    tracking_stub.log = lambda *a, **kw: None
    sys.modules['wandb'] = tracking_stub

    from nnunetv2.training.nnUNetTrainer.nnUNetTrainerMambaUNet import nnUNetTrainerMambaUNet
    from nnunetv2.training.nnUNetTrainer.nnUNetTrainerMambaUNetMeanRes import (
        nnUNetTrainerMambaUNetBlockMeanRes,
    )
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    from nnunetv2.utilities.find_class_by_name import recursive_find_python_class

    trainer_dir = Path(sys.modules['nnunetv2.training.nnUNetTrainer.nnUNetTrainer'].__file__).parent
    discovered = recursive_find_python_class(
        str(trainer_dir), 'nnUNetTrainerMambaUNetBlockMeanRes',
        'nnunetv2.training.nnUNetTrainer')
    assert discovered is nnUNetTrainerMambaUNetBlockMeanRes, 'trainer not discoverable by -tr name'

    dataset = {'channel_names': {'0': 'CT'},
               'labels': {'background': 0, 'organ_a': 1, 'organ_b': 2},
               'numTraining': 2, 'file_ending': '.nii.gz'}
    reports = []
    for dim in (2, 3):
        plans, configuration = synthetic_plans(dim)
        torch.manual_seed(1234)
        trainer = nnUNetTrainerMambaUNetBlockMeanRes(deepcopy(plans), configuration, 'all',
                                                     deepcopy(dataset), device=torch.device('cpu'))
        trainer.initialize()
        assert Path(trainer.output_folder).resolve().is_relative_to(output / 'results')
        config = json.loads((Path(trainer.output_folder) / 'stage2_config.json').read_text(encoding='utf-8'))
        assert config['aggregation'] == 'fixed_equal_weight'
        assert config['learnable_aggregation_weights'] is False
        assert config['boundary_guidance'] is False and config['auxiliary_boundary'] is False

        # Parameter accounting: F-Mean must equal the A baseline exactly.
        torch.manual_seed(1234)
        baseline = nnUNetTrainerMambaUNet(deepcopy(plans), configuration, 'all',
                                          deepcopy(dataset), device=torch.device('cpu'))
        baseline.initialize()
        mean_params = sum(p.numel() for p in trainer.network.parameters())
        base_params = sum(p.numel() for p in baseline.network.parameters())
        assert mean_params == base_params, (mean_params, base_params)
        assert not any('query' in name for name, _ in trainer.network.named_parameters())
        assert trainer.network.boundary_head is None
        assert all(isinstance(a, nn.Module) and not list(a.parameters())
                   for a in trainer.network.mamba_mlp.aggregators)

        trainer.network.train()
        shape = trainer.configuration_manager.patch_size
        image = torch.randn(2, 1, *shape)
        target = torch.randint(0, 3, (2, 1, *shape))
        down = functional.interpolate(target.float(), scale_factor=0.5, mode='nearest').long()
        train = trainer.train_step({'data': image, 'target': [target, down]})
        assert torch.isfinite(torch.as_tensor(train['loss'])), train
        assert all(not layer.mha.batch_first for layer in trainer.network.mamba_mlp.layers)
        assert trainer.network.boundary_logits is None
        trainer.network.eval()
        with torch.no_grad():
            val = trainer.validation_step({'data': image, 'target': [target.clone(), down.clone()]})
        assert torch.isfinite(torch.as_tensor(val['loss'])), val
        assert val['tp_hard'].shape == (2,)

        base = Path(trainer.output_folder_base)
        (base / 'plans.json').write_text(json.dumps(plans), encoding='utf-8')
        (base / 'dataset.json').write_text(json.dumps(dataset), encoding='utf-8')
        checkpoint_best = Path(trainer.output_folder) / 'checkpoint_best.pth'
        trainer.save_checkpoint(str(checkpoint_best))
        checkpoint_final = Path(trainer.output_folder) / 'checkpoint_final.pth'
        trainer.save_checkpoint(str(checkpoint_final))

        predictor = nnUNetPredictor(device=torch.device('cpu'), perform_everything_on_device=False)
        predictor.initialize_from_trained_model_folder(str(base), ['all'], 'checkpoint_best.pth')
        predictor.network.load_state_dict(predictor.list_of_parameters[0])
        predictor.network.eval()
        trainer.set_deep_supervision_enabled(False)
        with torch.no_grad():
            expected = trainer.network(image[:1])
            actual = predictor.network(image[:1])
        torch.testing.assert_close(actual, expected)
        assert actual.shape == (1, 3, *shape)
        assert nnUNetPredictor.auto_detect_available_folds(str(base), 'checkpoint_best.pth') == ['all']

        # Resume: a freshly initialized trainer must restore epoch, weights and
        # optimizer state from the saved checkpoint.
        resumed = nnUNetTrainerMambaUNetBlockMeanRes(deepcopy(plans), configuration, 'all',
                                                     deepcopy(dataset), device=torch.device('cpu'))
        resumed.load_checkpoint(str(checkpoint_best))
        assert resumed.current_epoch == trainer.current_epoch + 1
        assert resumed._best_ema == trainer._best_ema
        resumed.set_deep_supervision_enabled(False)
        resumed.network.eval()
        with torch.no_grad():
            resumed_out = resumed.network(image[:1])
        torch.testing.assert_close(resumed_out, expected)
        opt_before = trainer.optimizer.state_dict()['param_groups'][0]
        opt_after = resumed.optimizer.state_dict()['param_groups'][0]
        assert opt_before['lr'] == opt_after['lr']

        reports.append({'dim': dim, 'trainer': nnUNetTrainerMambaUNetBlockMeanRes.__name__,
                        'train_loss': float(train['loss']), 'validation_loss': float(val['loss']),
                        'parameters_f_mean': mean_params, 'parameters_a_baseline': base_params,
                        'aggregators': len(trainer.network.mamba_mlp.aggregators),
                        'resume_epoch': resumed.current_epoch,
                        'roundtrip_shape': list(actual.shape),
                        'status': 'passed', 'mamba': 'explicit_cpu_test_double'})
    report = {'scope': 'F-Mean trainer, equal-weight config, parameter accounting, checkpoint save/resume, predictor round-trip',
              'not_tested': ['real selective-scan CUDA kernel', 'full CT patch GPU memory', 'DSC/NSD efficacy'],
              'torch': torch.__version__, 'runs': reports}
    (output / 'fmean_framework_check.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
