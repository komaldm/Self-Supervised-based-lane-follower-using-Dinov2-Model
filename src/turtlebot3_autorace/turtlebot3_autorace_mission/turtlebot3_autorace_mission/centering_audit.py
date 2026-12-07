# SPDX-License-Identifier: Apache-2.0
"""Subscriber-only capture; never starts perception, control or robot movement."""
import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import statistics
import time


def distribution(values):
    values = sorted(float(v) for v in values if v is not None and math.isfinite(v))
    if not values:
        return None
    return {'samples':len(values),'mean':statistics.fmean(values),
            'p95':values[math.ceil(.95*len(values))-1],'maximum':max(values)}


def summarize(records, duration):
    frames = [r['data'] for r in records if r['topic']=='geometry']
    valid = [f for f in frames if f.get('valid')]
    near = [f['near'] for f in valid if f.get('near')]
    commands = [r['data']['linear'] for r in records if r['topic']=='command']
    odometry = [r['data']['linear'] for r in records if r['topic']=='odometry']
    return {'duration_seconds':duration, 'geometry_messages':len(frames),
            'saved_image_frames':sum(r['topic']=='image' for r in records),
            'valid_frames':len(valid),'valid_geometry_fps':len(valid)/duration,
            'measurement_space':'uncalibrated_camera_image; not physical robot cross-track error',
            'lookahead_abs_error_units':distribution(abs(f['lookahead_error_units']) for f in valid),
            'near_abs_error_units':distribution(abs(f['error_units']) for f in near if f.get('error_units') is not None),
            'near_abs_visible_lane_fraction':distribution(abs(f['offset_lane_fraction']) for f in near if f.get('offset_lane_fraction') is not None),
            'single_boundary_frames':sum(f.get('state') in (1,3) for f in valid),
            'source_age_seconds':distribution(f.get('source_age_seconds') for f in valid),
            'commanded_speed_samples':distribution(commands),
            'measured_odometry_speed_samples':distribution(odometry),
            'note':'Sample statistics, not time-weighted lap averages. No actuator commands sent.'}


def main(args=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--duration',type=float,default=45.)
    parser.add_argument('--output',type=Path,default=None)
    parser.add_argument('--image-topic',default='/dinov3/image_lane_center/compressed')
    for name,default in [('geometry','/dinov3/lane_geometry'),('status','/control/lane_status'),
                         ('command','/cmd_vel'),('odometry','/odom')]:
        parser.add_argument('--'+name+'-topic',default=default)
    cfg = parser.parse_args(args)
    if not math.isfinite(cfg.duration) or not .5 <= cfg.duration <= 3600:
        parser.error('duration must be between 0.5 and 3600 seconds')
    import rclpy
    from rclpy.signals import SignalHandlerOptions
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import CompressedImage
    from std_msgs.msg import String
    folder = cfg.output or Path(os.environ.get('ROS_LOG_DIR',str(Path.cwd()/'log')))/'centering_audit'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    folder.mkdir(parents=True,exist_ok=False)
    (folder/'images').mkdir()
    records = []
    started = time.monotonic()
    rclpy.init(args=[],signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node('centering_readonly_audit')
    with (folder/'samples.jsonl').open('w') as stream:
        def callback(kind):
            def save(message):
                if kind in ('geometry','status'):
                    data = json.loads(message.data)
                else:
                    twist = message if kind=='command' else message.twist.twist
                    data = {'linear':twist.linear.x,'angular':twist.angular.z}
                    if kind=='odometry':
                        stamp=message.header.stamp.sec*1_000_000_000+message.header.stamp.nanosec
                        data['source_stamp_ns']=stamp
                record={'elapsed':time.monotonic()-started,'topic':kind,'data':data}
                records.append(record)
                stream.write(json.dumps(record)+'\n')
            return save
        subscriptions=[]
        for name,kind in [('geometry',String),('status',String),('command',Twist),('odometry',Odometry)]:
            subscriptions.append(node.create_subscription(kind,getattr(cfg,name+'_topic'),callback(name),50))
        last_image=[-1.]
        def save_image(message):
            elapsed=time.monotonic()-started
            if elapsed-last_image[0] < .5:
                return
            last_image[0]=elapsed
            stamp=message.header.stamp.sec*1_000_000_000+message.header.stamp.nanosec
            extension='png' if 'png' in message.format.lower() else 'jpg'
            filename=f'images/{elapsed:010.3f}_{stamp}.{extension}'
            (folder/filename).write_bytes(bytes(message.data))
            record={'elapsed':elapsed,'topic':'image','data':{
                'source_stamp_ns':stamp,'frame_id':message.header.frame_id,'file':filename}}
            records.append(record)
            stream.write(json.dumps(record)+'\n')
        subscriptions.append(node.create_subscription(CompressedImage,cfg.image_topic,save_image,1))
        print('Recording only; no application publishers or motion commands. Output: '+str(folder),flush=True)
        try:
            while time.monotonic()-started < cfg.duration:
                rclpy.spin_once(node,timeout_sec=.1)
        except KeyboardInterrupt:
            pass
        finally:
            summary=summarize(records,max(.001,time.monotonic()-started))
            (folder/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
            node.destroy_node()
            rclpy.shutdown()
    print(json.dumps(summary,indent=2),flush=True)
    if not summary['valid_frames']:
        print('No valid geometry captured. Restart updated DINO before recording a lap.',flush=True)


if __name__=='__main__':
    main()
