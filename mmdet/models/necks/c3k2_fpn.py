from typing import List
import torch
import torch.nn as nn
from mmengine.model import BaseModule
from mmdet.registry import MODELS
from mmdet.models.layers import C3k2, make_divisible, make_round


@MODELS.register_module()
class C3k2FPN(BaseModule):
    """
    Feature Pyramid Network with C3k2 module for feature extraction.
       .. code:: text

    P5 neck model structure diagram
                       +--------+
                       |top_down|---->
                       | layer1 |
                       +--------+
    stride=8                ^
    idx=0              +--------+
    ------------------>|   cat  |
                       +--------+
                            ^
                       +--------+
                       |upsample|
                       | layer1 |
                       +--------+
                            ^
                       +--------+
                       |top_down|
                       | layer2 |--->
                       +--------+
    stride=16               ^
    idx=1              +--------+
    ------------------>|   cat  |
                       +--------+
                            ^
                            |
                       +--------+
                       |upsample|
                       | layer2 |
    stride=32          +--------+
    idx=2                   ^
                            |
    -------------------------------->


    .. code:: text
    """

    def __init__(
        self,
        in_channels: List[int],
        num_blocks: int = 2,
        deepen_factor: float = 1.0,
        widen_factor: float = 1.0,
        c3k: bool = False,
        upsample_feats_cat_first: bool = True,
        init_cfg=None,
    ):
        super().__init__(init_cfg)
        self.in_channels = in_channels
        self.num_blocks = num_blocks
        self.deepen_factor = deepen_factor
        self.widen_factor = widen_factor
        self.c3k = c3k
        self.upsample_feats_cat_first = upsample_feats_cat_first

        # build top-down blocks
        self.upsample_layers = nn.ModuleList()
        self.top_down_layers = nn.ModuleList()
        for idx in range(len(in_channels) - 1, 0, -1):
            self.upsample_layers.append(self.build_upsample_layer(idx))
            self.top_down_layers.append(self.build_top_down_layer(idx))

    def build_upsample_layer(self, *args, **kwargs) -> nn.Module:
        """build upsample layer."""
        return nn.Upsample(scale_factor=2, mode="nearest")

    def build_top_down_layer(self, idx: int) -> nn.Module:
        """build top down layer.

        Args:
            idx (int): layer idx.

        Returns:
            nn.Module: The top down layer.
        """
        return C3k2(
            c1=make_divisible(
                (self.in_channels[idx - 1] + self.in_channels[idx]), self.widen_factor
            ),
            c2=make_divisible(self.in_channels[idx - 1], self.widen_factor),
            n=make_round(self.num_blocks, self.deepen_factor),
            c3k=self.c3k,
        )

    def forward(self, inputs: List[torch.Tensor]) -> tuple:
        """Forward function.
        inputs: [(256, 80, 80),
                 (512, 40, 40),
                 (512, 20, 20)]
        """
        assert len(inputs) == len(self.in_channels)
        # top-down path
        outs = [inputs[-1]]
        for idx in range(len(self.in_channels) - 1, 0, -1):
            feat_high = outs[0]
            feat_low = inputs[idx - 1]
            upsample_feat = self.upsample_layers[len(self.in_channels) - 1 - idx](
                feat_high
            )
            if self.upsample_feats_cat_first:
                top_down_layer_inputs = torch.cat([upsample_feat, feat_low], 1)
            else:
                top_down_layer_inputs = torch.cat([feat_low, upsample_feat], 1)
            inner_out = self.top_down_layers[len(self.in_channels) - 1 - idx](
                top_down_layer_inputs
            )
            outs.insert(0, inner_out)
        return outs
