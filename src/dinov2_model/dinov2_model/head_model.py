#!/usr/bin/env python3
"""The trained lane head: its architecture and how a checkpoint is loaded.

This is the same head as in the offline training script (src/train_head.py), kept here
without the training code so that the robot side does not depend on the dataset tools.
A checkpoint holds the weights plus the settings the head was trained with (backbone name,
feature width, crop), so the node always preprocesses frames exactly as training did.
"""
NUM_CLASSES = 3          # 0 background, 1 yellow line, 2 white line


def build_head(in_ch, hidden=128):
    """Small convolutional head on top of the frozen DINOv2 patch features.

    1x1 to mix the feature channels, two 3x3 blocks (the second dilated, so a patch sees a
    wider neighbourhood and the lines stay connected), 1x1 to the three classes.
    """
    import torch.nn as nn

    def block(i, o, d):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=d, dilation=d, bias=False),
                             nn.BatchNorm2d(o), nn.ReLU(inplace=True))

    return nn.Sequential(
        nn.Conv2d(in_ch, hidden, 1, bias=False), nn.BatchNorm2d(hidden), nn.ReLU(inplace=True),
        block(hidden, hidden, 1), block(hidden, hidden, 2),
        nn.Conv2d(hidden, NUM_CLASSES, 1))


def load_head(path, backbone_path=None, local_files_only=True, device='auto', use_amp=False, use_cuda_graph=False):
    """Checkpoint path -> (DINOv2 extractor, head in eval mode, training settings)."""
    import torch

    from . import lane_common as lc

    ck = torch.load(path, map_location="cpu", weights_only=True)
    cfg = ck["cfg"]
    if cfg["model"] != "facebook/dinov2-small" or cfg["in_ch"] != 384:
        raise ValueError("This deployment requires the head's facebook/dinov2-small backbone")
    if not 0 <= cfg["roi_top"] < 1 or cfg["width"] <= 0 or cfg["width"] % lc.PATCH:
        raise ValueError("Invalid checkpoint crop or patch-aligned width")
    extractor = lc.Dinov2Extractor(backbone_path or cfg["model"],
                                   local_files_only=local_files_only, device=device, use_amp=use_amp,
                                   use_cuda_graph=use_cuda_graph)
    head = build_head(cfg["in_ch"], cfg["hidden"]).to(extractor.device)
    head.load_state_dict(ck["state"])
    head.requires_grad_(False)
    head.eval()
    return extractor, head, cfg
