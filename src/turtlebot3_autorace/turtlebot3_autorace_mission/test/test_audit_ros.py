"""Read-only recorder on private topics; never publishes motor commands."""
import json
import os
import subprocess
import time
import uuid

import pytest

pytestmark=pytest.mark.skipif(os.environ.get('AUTORACE_SPEED_ROS_TESTS')!='1',reason='Opt in on private domain 174')


def test_recorder_has_no_actuator_publishers_and_saves_distinct_errors(tmp_path):
    assert os.environ.get('ROS_DOMAIN_ID')=='174'
    import rclpy
    from rclpy.signals import SignalHandlerOptions
    from rclpy.node import NodeNameNonExistentError
    from std_msgs.msg import String
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import CompressedImage
    import cv2
    import numpy as np
    prefix='/audit_test_'+uuid.uuid4().hex
    paths={name:prefix+'/'+name for name in ['geometry','status','command','odometry','image']}
    output=tmp_path/'capture'
    args=['ros2','run','turtlebot3_autorace_mission','centering_audit','--duration','3','--output',str(output)]
    for name,path in paths.items(): args+=['--'+name+'-topic',path]
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    probe=rclpy.create_node('audit_test_probe')
    pubs={name:probe.create_publisher(kind,paths[name],10) for name,kind in [
        ('geometry',String),('status',String),('command',Twist),('odometry',Odometry),('image',CompressedImage)]}
    ok,payload=cv2.imencode('.jpg',np.zeros((4,4,3),np.uint8))
    assert ok
    process=subprocess.Popen(args,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    checked=False
    try:
        deadline=time.monotonic()+10
        while process.poll() is None and time.monotonic()<deadline:
            if not checked and probe.count_subscribers(paths['geometry']):
                try:
                    published=probe.get_publisher_names_and_types_by_node('centering_readonly_audit','/')
                except NodeNameNonExistentError:
                    pass  # Endpoint and node discovery arrive asynchronously.
                else:
                    assert {name for name,_ in published}<={'/rosout','/parameter_events'}
                    checked=True
            frame={'valid':True,'state':2,'lookahead_error_units':200.,'near':{'error_units':0.,'offset_lane_fraction':0.},'source_age_seconds':.3}
            pubs['geometry'].publish(String(data=json.dumps(frame)))
            pubs['status'].publish(String(data='{}'))
            command=Twist()
            command.linear.x=.12
            pubs['command'].publish(command)
            odom=Odometry()
            odom.twist.twist.linear.x=.08
            pubs['odometry'].publish(odom)
            image=CompressedImage(format='jpeg',data=payload.tobytes())
            stamp=probe.get_clock().now().nanoseconds
            image.header.stamp.sec,image.header.stamp.nanosec=divmod(stamp,1_000_000_000)
            pubs['image'].publish(image)
            rclpy.spin_once(probe,timeout_sec=.02)
        text=process.communicate(timeout=5)[0]
        assert process.returncode==0,text
        assert checked
        summary=json.loads((output/'summary.json').read_text())
        assert summary['valid_frames']>0
        assert summary['lookahead_abs_error_units']['maximum']==200.
        assert summary['near_abs_error_units']['maximum']==0.
        assert summary['commanded_speed_samples']['mean']==pytest.approx(.12)
        assert summary['measured_odometry_speed_samples']['mean']==pytest.approx(.08)
        assert summary['saved_image_frames']>0
        assert cv2.imread(str(next((output/'images').glob('*.jpg')))).shape==(4,4,3)
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=5)
        probe.destroy_node()
        rclpy.shutdown()
