#!/usr/bin/env python3
"""Compare identical DINO teacher inputs on CPU and CUDA; no ROS or actuators."""
import argparse
import gc
import json
from pathlib import Path
import statistics
import time

import cv2
import numpy as np
import torch
import yaml

from dinov2_model.compatibility import GEOMETRY_DEFAULTS
from dinov2_model.lane_detector import LaneDetector


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frames', type=int, default=30)
    parser.add_argument('--output', type=Path, default=None)
    args = parser.parse_args()
    if args.frames < 5:
        parser.error('Use at least five measured frames')
    if not torch.cuda.is_available():
        raise RuntimeError('Run with the CUDA Python interpreter on the GPU host')
    root = Path(__file__).resolve().parents[1]
    workspace = root.parents[1]
    cfg = yaml.safe_load((root/'config/dinov2_model.yaml').read_text())['/**/dinov2_model']['ros__parameters']
    torch.set_num_threads(cfg['cpu_threads'])
    paths = [root/'test/fixtures/hardware_camera.png']
    recorded = sorted((workspace/'log/dinov2_ros/centering_audit/20261124_113435_580045/images').glob('*.jpg'))
    if recorded:
        paths += [recorded[i] for i in np.linspace(0, len(recorded)-1, 5, dtype=int)]
    images = [cv2.imread(str(p)) for p in paths]
    if any(im is None for im in images):
        raise RuntimeError('Cannot read benchmark inputs')
    images += [cv2.flip(im, 1) for im in images]
    keys = ['gate_cluster','temporal','close','min_patches','purity','top_cut',
            'white_refine','white_min_probability','white_min_margin','white_close',
            'mask_interpolation','preserve_mask_connectivity']
    baseline = []
    results = []
    for device, amp in [('cpu',False), ('cuda',False), ('cuda',True)]:
        det = LaneDetector(root/cfg['head'], gate_kmeans=root/cfg['gate_kmeans'],
                           backbone_path=root/cfg['backbone_path'], device=device, use_amp=amp,
                           geometry_settings={k:cfg[k] for k in GEOMETRY_DEFAULTS},
                           **{k:cfg[k] for k in keys})
        for _ in range(5):
            det.process(images[0])
        elapsed = []
        for i in range(args.frames):
            if device == 'cuda': torch.cuda.synchronize()
            started = time.perf_counter()
            det.process(images[i % len(images)])
            if device == 'cuda': torch.cuda.synchronize()
            elapsed.append(time.perf_counter()-started)
        comparison = []
        for i,im in enumerate(images):
            det.reset()
            result = det.process(im)
            if device == 'cpu':
                baseline.append(result)
            else:
                cpu = baseline[i]
                a,b = cpu['geometry'],result['geometry']
                dice = {}
                for cls in (1,2):
                    first,second = cpu['gated']==cls,result['gated']==cls
                    denominator = int(first.sum()+second.sum())
                    dice[str(cls)] = 2*int((first&second).sum())/denominator if denominator else None
                comparison.append({'input_index':i,'mask_agreement':float(np.mean(cpu['gated']==result['gated'])),
                                   'class_dice':dice,'state_same':a.state==b.state,
                                   'center_presence_same':(a.center is None)==(b.center is None),
                                   'center_delta_units':abs(a.center-b.center) if a.center is not None and b.center is not None else None})
        result = {'device':device,'precision':'amp_fp16_backbone' if amp else 'float32',
                  'frames':args.frames,'mean_detector_seconds':statistics.fmean(elapsed),
                  'detector_fps':1/statistics.fmean(elapsed),'p95_detector_seconds':float(np.percentile(elapsed,95)),
                  'cpu_comparison':comparison}
        results.append(result)
        print(json.dumps({k:v for k,v in result.items() if k!='cpu_comparison'}),flush=True)
        del det
        gc.collect()
        torch.cuda.empty_cache()
    report = {'torch':torch.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(),
              'cpu_threads':cfg['cpu_threads'],'head_sha256':cfg['head_sha256'],
              'gate_cluster':cfg['gate_cluster'],'roi_y_start':cfg['roi_y_start'],
              'inputs':[str(p) for p in paths],'mirrored_inputs_included':True,'results':results,
              'scope':'Offline detector throughput with CUDA synchronization, not camera FPS or driving performance. CPU vs GPU agreement is not ground-truth accuracy.'}
    output = args.output or root/'validation/cpu_cuda_comparison.json'
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,indent=2)+'\n')
    print('Report: '+str(output),flush=True)


if __name__ == '__main__':
    main()
