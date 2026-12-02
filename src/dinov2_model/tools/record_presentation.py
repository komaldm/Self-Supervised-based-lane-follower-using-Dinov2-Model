#!/usr/bin/env python3
"""Read-only camera/control recorder with lighting labels and optional lap marks."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import csv
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import String

from dinov2_model.presentation_media import write_video, combine_external
from dinov2_model.presentation_metrics import summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds',type=float,default=60.)
    parser.add_argument('--lighting',choices=['normal','dim','bright','unspecified'],default='unspecified')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--interactive-lap',action='store_true',help='Enter at the start and finish line; never controls motion')
    parser.add_argument('--completion',choices=['not-labeled','completed','incomplete'])
    parser.add_argument('--border-contacts',type=int)
    parser.add_argument('--camera-topic',default='/camera/image_rect/compressed')
    parser.add_argument('--no-video',action='store_true')
    parser.add_argument('--external-video',type=Path)
    parser.add_argument('--external-offset',type=float)
    parser.add_argument('--live-plot',action='store_true',help='Open live plots in a separate read-only GUI process')
    parser.add_argument('--close-plot-on-finish',action='store_true',help='Close the live plot window when recording ends')
    parser.add_argument('--stop-at-finish',action='store_true',help='Finish recording after the second manual lap marker')
    parser.add_argument('--label',default='',help='Operator-provided run label shown on exported figures')
    parser.add_argument('--export-recording',type=Path,help='Export an existing recording to PNG/CSV without ROS recording')
    args = parser.parse_args()
    os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'turtlebot3-evaluation-matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    from dinov2_model.evaluation_plots import export_evaluation
    if args.export_recording:
        source = args.export_recording
        if source.is_dir():
            source = source/'recording.json'
        report = json.loads(source.read_text())
        if args.label:
            report.setdefault('metadata',{})['label'] = args.label
        if args.completion is not None:
            report.setdefault('metadata',{})['completion'] = args.completion
        if args.border_contacts is not None:
            report.setdefault('metadata',{})['border_contacts'] = args.border_contacts
        if args.lighting != 'unspecified':
            report.setdefault('metadata',{})['lighting'] = args.lighting
        output = args.output or source.parent
        output.mkdir(parents=True,exist_ok=True)
        (output/'evaluation_annotation.json').write_text(json.dumps({
            'source_recording':str(source.resolve()),'operator_metadata':report.get('metadata',{})},indent=2)+'\n')
        export_evaluation(report,output/'plots')
        print('PNG plots, evaluation table and CSV: '+str((output/'plots').resolve()))
        return
    if not 5<=args.seconds<=600 or args.border_contacts is not None and args.border_contacts<0:
        parser.error('Use 5–600 seconds and a nonnegative contact count')
    if args.interactive_lap and not sys.stdin.isatty():
        parser.error('--interactive-lap requires an interactive terminal')
    if args.stop_at_finish and not args.interactive_lap:
        parser.error('--stop-at-finish requires --interactive-lap')
    if args.live_plot and not (os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY')):
        parser.error('--live-plot needs a desktop display; omit it for headless recording')
    if args.external_video and (not args.external_video.is_file() or args.external_offset is None or args.external_offset<0):
        parser.error('External video requires an existing file and explicit nonnegative --external-offset')
    workspace = Path(__file__).resolve().parents[3]
    output = args.output or workspace/'presentation/recordings'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    output.mkdir(parents=True,exist_ok=True)
    if (output/'recording.json').exists() or (output/'samples.jsonl').exists():
        parser.error('Output already contains a recording; choose a fresh directory')
    frames_dir = output/'frames'
    if not args.no_video:
        frames_dir.mkdir(exist_ok=True)
    rclpy.init()
    node = rclpy.create_node('readonly_project_presentation_recorder')
    rows, frames, marks, subscriptions = [], [], [], []
    marks_lock = threading.Lock()
    recording_done = threading.Event()
    metadata = {'lighting':args.lighting,'completion':args.completion or 'not-labeled',
                'border_contacts':args.border_contacts,'label':args.label}
    stream = (output/'samples.jsonl').open('w',buffering=64*1024)
    def live_state(finished=False):
        with marks_lock:
            data = {'metadata':metadata,'lap_marks':list(marks),'finished':finished}
        temporary = output/'live_state.tmp'
        temporary.write_text(json.dumps(data))
        temporary.replace(output/'live_state.json')
    live_state()
    live_process = None
    if args.live_plot:
        command = [sys.executable,'-m','dinov2_model.evaluation_plots','--watch',str(output)]
        if args.close_plot_on_finish:
            command.append('--exit-on-finish')
        live_process = subprocess.Popen(command,start_new_session=True)
    last_image = {'video':0.,'luminance':0.}
    started = time.monotonic()
    def save(name,message):
        now = time.monotonic()
        received_ns = node.get_clock().now().nanoseconds
        if name in ('status','geometry','perception'):
            try:
                data = json.loads(message.data)
            except (ValueError,TypeError):
                return
            if not isinstance(data,dict):
                return
        elif name in ('command','odometry'):
            value = message if name=='command' else message.twist.twist
            data = {'linear':value.linear.x,'angular':value.angular.z}
        else:
            data = {'source_stamp_ns':message.header.stamp.sec*1_000_000_000+message.header.stamp.nanosec}
            if name=='camera' and now-last_image['luminance']>=1:
                image = cv2.imdecode(np.frombuffer(message.data,np.uint8),cv2.IMREAD_GRAYSCALE)
                if image is not None:
                    data['roi_luminance_0_255'] = float(image[round(.55*len(image)):].mean())
                last_image['luminance'] = now
            if name=='preview' and now-last_image['video']>=.18:
                file = frames_dir/f'{len(frames):06d}.jpg'
                file.write_bytes(bytes(message.data))
                frames.append({'monotonic':now,'source_stamp_ns':data['source_stamp_ns'],'file':str(file.resolve())})
                last_image['video'] = now
        row = {'topic':name,'monotonic':now,'received_ros_ns':received_ns,'data':data}
        rows.append(row)
        stream.write(json.dumps(row)+'\n')
    for name,kind,topic in [('status',String,'/control/adaptive_lane_status'),('geometry',String,'/dinov3/lane_geometry'),
        ('perception',String,'/dinov3/status'),('command',Twist,'/cmd_vel'),('odometry',Odometry,'/odom'),
        ('camera',CompressedImage,args.camera_topic)]+([] if args.no_video else [('preview',CompressedImage,'/dinov3/image_presentation/compressed')]):
        subscriptions.append(node.create_subscription(kind,topic,lambda m,k=name:save(k,m),qos_profile_sensor_data))
    def mark_lap():
        for event,prompt in [('start','Press Enter as the robot crosses the START line.'),('finish','Press Enter as it crosses the FINISH line.')]:
            print(prompt,flush=True)
            try:
                input()
            except EOFError:
                return
            if recording_done.is_set():
                return
            with marks_lock:
                marks.append({'event':event,'monotonic':time.monotonic()})
            print(event.upper()+' marked.',flush=True)
    if args.interactive_lap:
        threading.Thread(target=mark_lap,daemon=True).start()
    print(f'Recording {args.lighting} lighting for {args.seconds:g}s. This recorder sends no motion commands.',flush=True)
    print('Output: '+str(output.resolve()),flush=True)
    last_flush = time.monotonic()
    try:
        while time.monotonic()-started<args.seconds:
            rclpy.spin_once(node,timeout_sec=.03)
            if time.monotonic()-last_flush >= .5:
                stream.flush()
                live_state()
                last_flush = time.monotonic()
            with marks_lock:
                finished_lap = any(m['event']=='finish' for m in marks)
            if args.stop_at_finish and finished_lap:
                break
    except (KeyboardInterrupt,rclpy.executors.ExternalShutdownException):
        pass
    finally:
        recording_done.set()
        stream.close()
        live_state(finished=True)
        with marks_lock:
            saved_marks = list(marks)
        report = {'created_utc':datetime.now(timezone.utc).isoformat(),'motion_commands_sent_by_recorder':False,
            'metadata':metadata,
            'lap_marks':saved_marks,'counts':dict(Counter(x['topic'] for x in rows)),'samples':rows,'frames':frames}
        report['summary'] = summarize(report,output.name)
        (output/'recording.json').write_text(json.dumps(report,indent=2)+'\n')
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    video = write_video(frames,output/'onboard.mp4') if frames else None
    if video and args.external_video:
        combine_external(video,args.external_video,output/'synchronized_demo.mp4',args.external_offset)
    plots = output/'plots'
    export_evaluation(report,plots)
    with (output/'samples.csv').open('w',newline='') as csv_stream:
        writer = csv.writer(csv_stream)
        writer.writerow(['Elapsed recording seconds','Topic','Received ROS nanoseconds','JSON data'])
        for row in rows:
            writer.writerow([row['monotonic']-started,row['topic'],row['received_ros_ns'],json.dumps(row['data'])])
    print('PNG plots and evaluation_table.png: '+str(plots.resolve()),flush=True)
    print('Saved '+str(output.resolve()),flush=True)
    if args.interactive_lap and report['summary']['lap_seconds'] is None:
        print('No complete lap markers saved. Press Enter in this recorder terminal once at START and again at FINISH on the next run.')
    print(json.dumps(report['summary'],indent=2))
    if not frames and not args.no_video:
        print('No presentation frames received. Start `ros2 launch dinov2_model presentation.launch.py`; metrics were still saved.')


if __name__=='__main__':
    main()
