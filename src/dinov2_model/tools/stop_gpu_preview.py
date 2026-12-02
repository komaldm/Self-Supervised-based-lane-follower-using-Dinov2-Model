#!/usr/bin/env python3
"""Stop a recorded perception launch after verifying its process identity."""
import argparse
import json
import os
from pathlib import Path
import signal
import time

RECORD=Path(__file__).resolve().parents[3]/'log/autorace_tuning/gpu_preview_process.json'


def stop(camera=False):
    record_path = RECORD.with_name('camera_transport_process.json') if camera else RECORD
    label = 'camera pipeline' if camera else 'GPU perception'
    if not record_path.exists():
        print('No managed '+label+' is recorded.');return
    record=json.loads(record_path.read_text());pid=record['pid'];base=Path('/proc')/str(pid)
    if not base.exists():
        print('Recorded '+label+' has already exited.');return
    args=[a.decode() for a in (base/'cmdline').read_bytes().split(b'\0') if a]
    ticks=(base/'stat').read_text().split(') ',1)[1].split()[19]
    allowed = ('low_latency_camera.launch.py', 'intrinsic_camera_calibration.launch.py') if camera else ('dinov2_model.launch.py',)
    if args!=record['args'] or ticks!=record['start_ticks'] or not any(name in args for name in allowed):
        raise RuntimeError('Process identity changed; refusing to signal this PID.')
    os.kill(pid,signal.SIGINT)
    deadline=time.monotonic()+10
    while base.exists() and time.monotonic()<deadline:
        if (base/'stat').read_text().split(') ',1)[1].split()[0]=='Z':break
        time.sleep(.1)
    print('Sent Ctrl+C to '+label+' launch '+str(pid)+'. No controller or bringup was signalled.')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--camera', action='store_true', help='Stop the recorded PC camera pipeline instead of DINO')
    stop(camera=parser.parse_args().camera)
