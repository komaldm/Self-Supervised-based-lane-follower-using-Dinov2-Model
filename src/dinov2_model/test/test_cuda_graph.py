"""Opt-in CUDA graph parity and recapture on camera aspect-ratio changes."""
import os
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

pytestmark = pytest.mark.skipif(os.environ.get('DINOV2_CUDA_TESTS') != '1',
                                reason='Explicit GPU-host opt-in required')


def test_graph_matches_fp32_eager_and_recaptures_changed_shapes():
    import torch
    from dinov2_model.compatibility import GEOMETRY_DEFAULTS
    from dinov2_model.lane_detector import LaneDetector
    assert torch.cuda.is_available()
    root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load((root/'config/dinov2_model.yaml').read_text())['/**/dinov2_model']['ros__parameters']
    torch.set_num_threads(cfg['cpu_threads'])
    keys = ['gate_cluster','temporal','close','min_patches','purity','top_cut','white_refine',
            'white_min_probability','white_min_margin','white_close','mask_interpolation',
            'preserve_mask_connectivity']
    kwargs = dict(gate_kmeans=root/cfg['gate_kmeans'], backbone_path=root/cfg['backbone_path'],
                  device='cuda', use_amp=False,
                  geometry_settings={key:cfg[key] for key in GEOMETRY_DEFAULTS},
                  **{key:cfg[key] for key in keys})
    eager = LaneDetector(root/cfg['head'], **kwargs)
    graph = LaneDetector(root/cfg['head'], use_cuda_graph=True, **kwargs)
    image = cv2.imread(str(root/'test/fixtures/hardware_camera.png'))
    assert image is not None
    scenes = [(image, 'left'), (cv2.flip(image,1), 'right'),
              (cv2.resize(image,(640,384)), 'left'), (image, 'left')]
    for frame, side in scenes:
        eager.geometry_settings['yellow_side'] = graph.geometry_settings['yellow_side'] = side
        eager.reset();graph.reset()
        a,b = eager.process(frame),graph.process(frame)
        assert np.array_equal(a['gated'], b['gated'])
        assert a['geometry'] == b['geometry']
    assert graph.extractor.graph_captures == 3
