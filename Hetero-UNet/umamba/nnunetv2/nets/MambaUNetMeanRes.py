"""F-Mean network: the F wrapper with fixed equal-weight history aggregation.

Only the aggregation rule differs from F (``MambaUNetAttnRes``). The original
TransMamba layers, their MHA layout, the group partition, the residual-delta
history, the aggregation positions, the encoder/decoder and the deep-supervision
contract are reused verbatim by subclassing, so the control cannot drift from F
in any of those respects. F-Mean has no boundary head and no learnable
aggregation parameters; its parameter count equals the A baseline exactly.

Only the factory needs nnU-Net/dynamic-network-architectures/Mamba; the wrapper
can be checked with small torch networks on a CPU.
"""

from torch import nn

from nnunetv2.nets.MambaUNetAttnRes import AttnResMambaUNet, BlockAttnResMambaEncoder
from nnunetv2.nets.block_mean_residuals import MeanHistoryAggregator


class BlockMeanResMambaEncoder(BlockAttnResMambaEncoder):
    """F's group/residual wiring with constant ``1/N`` source weights.

    The parent constructor builds the group partition and stores the original
    layers; its learned aggregators are immediately replaced by parameter-free
    mean aggregators at the same positions. ``forward`` is inherited unchanged,
    which keeps the history semantics (deltas, not cumulative states) identical
    to F by construction.
    """

    def __init__(self, layers: nn.ModuleList, last_norm: nn.Module,
                 hidden_size: int, block_size: int = 3) -> None:
        super().__init__(layers, last_norm, hidden_size, block_size,
                         boundary_guidance=False)
        self.aggregators = nn.ModuleList([
            MeanHistoryAggregator(hidden_size) for _ in range(len(self.aggregators))
        ])


class MeanResMambaUNet(AttnResMambaUNet):
    """Wrap a freshly constructed baseline as the F-Mean control.

    Boundary guidance and auxiliary boundary supervision are both disabled, so
    no boundary head is created and the inherited forward always aggregates
    without a boundary map. The transient attention aggregators built by the
    parent constructor are discarded; they never enter ``state_dict``.
    """

    def __init__(self, base_model: nn.Module, hidden_size: int, spatial_dims: int,
                 block_size: int = 3) -> None:
        super().__init__(base_model, hidden_size, spatial_dims, block_size,
                         boundary_guidance=False, auxiliary_boundary=False)
        attention_encoder = self.mamba_mlp
        self.mamba_mlp = BlockMeanResMambaEncoder(
            attention_encoder.layers, attention_encoder.last_norm,
            hidden_size, attention_encoder.block_size,
        )


def get_meanres_mamba_from_plans(plans_manager, dataset_json, configuration_manager,
                                 num_input_channels: int, deep_supervision: bool = True,
                                 block_size: int = 3):
    # Identical baseline construction to F; no added parameters to initialize.
    from nnunetv2.nets.MambaUNet import get_umamba_bot_from_plans

    base = get_umamba_bot_from_plans(
        plans_manager, dataset_json, configuration_manager,
        num_input_channels, deep_supervision=deep_supervision,
    )
    hidden_size = base.mamba_mlp.last_norm.normalized_shape[0]
    spatial_dims = len(configuration_manager.conv_kernel_sizes[0])
    return MeanResMambaUNet(base, hidden_size, spatial_dims, block_size)
