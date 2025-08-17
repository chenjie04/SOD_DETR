# Copyright (c) OpenMMLab. All rights reserved.
import pytest
import torch

from mmdet.models.necks import C3k2FPN


def test_c3k2_fpn():
    """Test C3k2FPN neck."""
    # Test with default parameters
    s = 64
    in_channels = [32, 64, 128]
    feat_sizes = [s // 2**i for i in range(3)]  # [64, 32, 16]
    
    # Create neck
    neck = C3k2FPN(
        in_channels=in_channels,
        num_blocks=2,
        deepen_factor=1.0,
        widen_factor=1.0,
        c3k=False)
    
    # Create input features
    feats = [
        torch.rand(1, in_channels[i], feat_sizes[i], feat_sizes[i])
        for i in range(len(in_channels))
    ]
    
    # Run forward
    outs = neck(feats)
    
    # Check output
    assert len(outs) == len(in_channels)
    for i in range(len(in_channels)):
        assert outs[i].shape == feats[i].shape

def test_c3k2_fpn_with_c3k():
    """Test C3k2FPN neck with c3k=True."""
    # Test with c3k=True
    s = 64
    in_channels = [32, 64, 128]
    feat_sizes = [s // 2**i for i in range(3)]  # [64, 32, 16]
    
    # Create neck
    neck = C3k2FPN(
        in_channels=in_channels,
        num_blocks=2,
        deepen_factor=1.0,
        widen_factor=1.0,
        c3k=True)
    
    # Create input features
    feats = [
        torch.rand(1, in_channels[i], feat_sizes[i], feat_sizes[i])
        for i in range(len(in_channels))
    ]
    
    # Run forward
    outs = neck(feats)
    
    # Check output
    assert len(outs) == len(in_channels)
    for i in range(len(in_channels)):
        assert outs[i].shape == feats[i].shape


def test_c3k2_fpn_with_different_factors():
    """Test C3k2FPN neck with different widen and deepen factors."""
    s = 64
    in_channels = [32, 64, 128]
    feat_sizes = [s // 2**i for i in range(3)]  # [64, 32, 16]
    
    # Create neck with different factors
    neck = C3k2FPN(
        in_channels=in_channels,
        num_blocks=2,
        deepen_factor=0.25,
        widen_factor=0.5,
        c3k=False)
    
    # Create input features
    feats = [
        torch.rand(1, int(in_channels[i] * 0.5), feat_sizes[i], feat_sizes[i])
        for i in range(len(in_channels))
    ]
    
    # Run forward
    outs = neck(feats)
    
    # Check output
    assert len(outs) == len(in_channels)
    for i in range(len(in_channels)):
        assert outs[i].shape[1]  == feats[i].shape[1]
        assert outs[i].shape[2]  == feats[i].shape[2]
        assert outs[i].shape[3]  == feats[i].shape[3]


def test_c3k2_fpn_cat_first_false():
    """Test C3k2FPN neck with upsample_feats_cat_first=False."""
    s = 64
    in_channels = [32, 64, 128]
    feat_sizes = [s // 2**i for i in range(3)]  # [64, 32, 16]
    
    # Create neck with upsample_feats_cat_first=False
    neck = C3k2FPN(
        in_channels=in_channels,
        num_blocks=2,
        deepen_factor=1.0,
        widen_factor=1.0,
        c3k=False,
        upsample_feats_cat_first=False)
    
    # Create input features
    feats = [
        torch.rand(1, in_channels[i], feat_sizes[i], feat_sizes[i])
        for i in range(len(in_channels))
    ]
    
    # Run forward
    outs = neck(feats)
    
    # Check output
    assert len(outs) == len(in_channels)
    for i in range(len(in_channels)):
        assert outs[i].shape == feats[i].shape


def test_c3k2_fpn_forward():
    """Test C3k2FPN neck forward function with assertion check."""
    s = 64
    in_channels = [32, 64, 128]
    feat_sizes = [s // 2**i for i in range(3)]  # [64, 32, 16]
    
    # Create neck
    neck = C3k2FPN(
        in_channels=in_channels,
        num_blocks=2,
        deepen_factor=1.0,
        widen_factor=1.0,
        c3k=False)
    
    # Create input features with wrong length
    feats = [
        torch.rand(1, in_channels[i], feat_sizes[i], feat_sizes[i])
        for i in range(len(in_channels) - 1)
    ]
    
    # Should raise assertion error
    with pytest.raises(AssertionError):
        neck(feats)