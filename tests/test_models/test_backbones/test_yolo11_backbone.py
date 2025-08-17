# Copyright (c) OpenMMLab. All rights reserved.
import pytest
import torch
from torch.nn.modules.batchnorm import _BatchNorm

from mmdet.models.backbones.yolo11_backbone import YOLO11Backbone
from .utils import check_norm_state, is_norm


def test_yolo11_backbone_forward():
    """Test YOLO11Backbone forward.

    scales: # model compound scaling constants
        # [depth, width, max_channels]
        n: [0.50, 0.25, 1024] 
        s: [0.50, 0.50, 1024] 
        m: [0.50, 1.00, 512]
        l: [1.00, 1.00, 512] 
        x: [1.00, 1.50, 512] 
    """

    with pytest.raises(AssertionError):
        # out_indices in range(len(arch_setting) + 1)
        YOLO11Backbone(out_indices=[6])

    # Test YOLO11Backbone with n scale.
    model = YOLO11Backbone(arch='P5', last_stage_out_channels=1024, deepen_factor=0.5, widen_factor=0.25, out_indices=(2, 3, 4))
    model.train()

    imgs = torch.randn(1, 3, 64, 64)
    feats = model(imgs)
    assert len(feats) == 3
    assert feats[0].shape == torch.Size((1, 128, 8, 8))
    assert feats[1].shape == torch.Size((1, 128, 4, 4))
    assert feats[2].shape == torch.Size((1, 256, 2, 2))

    # Test YOLO11Backbone with s scale.
    model = YOLO11Backbone(arch='P5', last_stage_out_channels=1024, deepen_factor=0.5, widen_factor=0.5, out_indices=(2, 3, 4))
    model.train()
    imgs = torch.randn(1, 3, 64, 64)
    feats = model(imgs)
    assert len(feats) == 3
    assert feats[0].shape == torch.Size((1, 256, 8, 8))
    assert feats[1].shape == torch.Size((1, 256, 4, 4))
    assert feats[2].shape == torch.Size((1, 512, 2, 2))

    # Test YOLO11Backbone with m scale.
    model = YOLO11Backbone(arch='P5', last_stage_out_channels=512, deepen_factor=0.5, widen_factor=1.0, out_indices=(2, 3, 4))
    model.train()
    imgs = torch.randn(1, 3, 64, 64)
    feats = model(imgs)
    assert len(feats) == 3
    assert feats[0].shape == torch.Size((1, 512, 8, 8))
    assert feats[1].shape == torch.Size((1, 512, 4, 4))
    assert feats[2].shape == torch.Size((1, 512, 2, 2))

    # Test YOLO11Backbone with l scale.
    model = YOLO11Backbone(arch='P5', last_stage_out_channels=512, deepen_factor=1.0, widen_factor=1.0, out_indices=(2, 3, 4))
    model.train()

    imgs = torch.randn(1, 3, 64, 64)
    feats = model(imgs)
    assert len(feats) == 3
    assert feats[0].shape == torch.Size((1, 512, 8, 8))
    assert feats[1].shape == torch.Size((1, 512, 4, 4))
    assert feats[2].shape == torch.Size((1, 512, 2, 2))

    # Test YOLO11Backbone with x scale.
    model = YOLO11Backbone(arch='P5', last_stage_out_channels=512, deepen_factor=1.0, widen_factor=1.5, out_indices=(2, 3, 4))
    model.train()
    imgs = torch.randn(1, 3, 64, 64)
    feats = model(imgs)
    assert len(feats) == 3

    assert feats[0].shape == torch.Size((1, 768, 8, 8))
    assert feats[1].shape == torch.Size((1, 768, 4, 4))
    assert feats[2].shape == torch.Size((1, 768, 2, 2))

