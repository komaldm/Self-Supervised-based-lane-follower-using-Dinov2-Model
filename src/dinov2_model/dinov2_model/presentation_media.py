"""Export timestamped presentation frames without changing the robot pipeline."""
from pathlib import Path
import shutil
import subprocess
import tempfile

import cv2
import numpy as np


def write_video(frames, destination, fps=5., label='Recorded onboard visualization'):
    frames = sorted(frames, key=lambda x:x['monotonic'])
    if not frames:
        return None
    first = cv2.imread(str(frames[0]['file']))
    if first is None:
        return None
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    scale = min(1., 1920/first.shape[1])
    w = max(2, round(first.shape[1]*scale/2)*2)
    h = max(2, round(first.shape[0]*scale/2)*2)
    temporary = tempfile.NamedTemporaryFile(suffix='.avi', dir=destination.parent, delete=False)
    temporary.close()
    writer = cv2.VideoWriter(temporary.name, cv2.VideoWriter_fourcc(*'MJPG'), fps, (w,h+28))
    if not writer.isOpened():
        Path(temporary.name).unlink(missing_ok=True)
        raise RuntimeError('Cannot create demonstration video')
    start, end = frames[0]['monotonic'], frames[-1]['monotonic']+1/fps
    index = 0
    cached_index, cached = -1, None
    try:
        for t in np.arange(start,end,1/fps):
            while index+1<len(frames) and frames[index+1]['monotonic']<=t:
                index += 1
            if index != cached_index:
                cached = cv2.imread(str(frames[index]['file']))
                cached_index = index
            canvas = np.full((h+28,w,3),(24,29,37),np.uint8)
            if cached is not None and t-frames[index]['monotonic']<=max(.6,1.5/fps):
                canvas[:h] = cv2.resize(cached,(w,h),interpolation=cv2.INTER_AREA)
            else:
                cv2.putText(canvas,'No fresh preview frame',(24,h//2),cv2.FONT_HERSHEY_SIMPLEX,.8,(220,225,235),1,cv2.LINE_AA)
            cv2.putText(canvas,f'{label}   |   {t-start:.1f} s',(12,h+19),cv2.FONT_HERSHEY_SIMPLEX,.45,(225,230,240),1,cv2.LINE_AA)
            writer.write(canvas)
    finally:
        writer.release()
    if shutil.which('ffmpeg'):
        try:
            subprocess.run(['ffmpeg','-y','-loglevel','error','-i',temporary.name,
                '-c:v','libx264','-crf','22','-pix_fmt','yuv420p','-movflags','+faststart',str(destination)],check=True)
        finally:
            Path(temporary.name).unlink(missing_ok=True)
    else:
        destination = destination.with_suffix('.avi')
        shutil.move(temporary.name,destination)
    return destination


def combine_external(onboard, external, destination, external_offset):
    """Operator-supplied offset: external time corresponding to onboard t=0."""
    if external_offset<0:
        raise ValueError('external offset must be nonnegative')
    subprocess.run(['ffmpeg','-y','-loglevel','error','-i',str(onboard),
        '-ss',str(external_offset),'-i',str(external),'-filter_complex',
        '[0:v]scale=1280:720:force_original_aspect_ratio=decrease,pad=1280:720:(ow-iw)/2:(oh-ih)/2[a];'
        '[1:v]scale=960:720:force_original_aspect_ratio=decrease,pad=960:720:(ow-iw)/2:(oh-ih)/2[b];'
        '[a][b]hstack=inputs=2[v]', '-map','[v]','-an','-shortest','-c:v','libx264',
        '-pix_fmt','yuv420p','-movflags','+faststart',str(destination)],check=True)
    return Path(destination)
