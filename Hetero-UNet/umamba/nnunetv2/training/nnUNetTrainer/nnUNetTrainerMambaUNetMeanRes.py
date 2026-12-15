"""F-Mean trainer: a separate nnU-Net trainer name keeps its checkpoints apart.

F-Mean is the fixed equal-weight control for F. It inherits F's entire training
protocol (single GPU, physical batch, loss, optimizer, 1000 epochs, no torch
compile) and changes only the network's aggregation rule. It must be trained
from scratch; converting a trained F checkpoint to equal weights is a pre-check,
not this experiment.
"""

import json
from pathlib import Path

from nnunetv2.nets.MambaUNetMeanRes import get_meanres_mamba_from_plans
from nnunetv2.training.nnUNetTrainer.nnUNetTrainerMambaUNetAttnRes import (
    nnUNetTrainerMambaUNetBlockAttnRes,
)


class nnUNetTrainerMambaUNetBlockMeanRes(nnUNetTrainerMambaUNetBlockAttnRes):
    """F-Mean: 12 unchanged TransMamba layers in four groups of three, mean aggregation."""

    group_size = 3
    boundary_guidance = False
    auxiliary_boundary = False

    @classmethod
    def build_network_architecture(cls, plans_manager, dataset_json,
                                   configuration_manager, num_input_channels,
                                   enable_deep_supervision: bool = True):
        return get_meanres_mamba_from_plans(
            plans_manager, dataset_json, configuration_manager, num_input_channels,
            deep_supervision=enable_deep_supervision, block_size=cls.group_size,
        )

    def initialize(self):
        super().initialize()
        # Rewrite the inherited stage-two record so the folder self-describes as
        # the equal-weight control rather than a boundary experiment.
        config_path = Path(self.output_folder) / 'stage2_config.json'
        config = json.loads(config_path.read_text(encoding='utf-8'))
        config.update({
            'aggregation': 'fixed_equal_weight',
            'learnable_aggregation_weights': False,
            'boundary_target': None,
            'boundary_hidden_channels': None,
            'control_for': 'nnUNetTrainerMambaUNetBlockAttnRes',
            'comparisons': ['F - F-Mean', 'F-Mean - A'],
            'trained_from': 'scratch',
        })
        config_path.write_text(
            json.dumps(config, ensure_ascii=False, indent=2) + '\n', encoding='utf-8',
        )
        self.print_to_log_file('F-Mean configuration:', config)
