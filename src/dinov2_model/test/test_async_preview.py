"""Controlled worker test: slow preview must not stall the lane-output worker."""
from types import SimpleNamespace, MethodType
import threading
import time

import cv2
import numpy as np

from dinov2_model.frame_buffer import LatestFrameBuffer
from dinov2_model.lane_node import LaneNode, PARAMS
from dinov2_model.lane_width_memory import LaneWidthMemory


def exercise(asynchronous, broken_preview=False, preview_rate=0.):
    geometry=SimpleNamespace(center=500.,state=2,reference_row=6,reason='both boundaries',
        yellow_reliability=100,white_reliability=100,center_points=[(i,4.) for i in range(8)],
        yellow_points=[(i,1.) for i in range(8)],white_points=[(i,7.) for i in range(8)],
        yellow_gap_rows=[],white_gap_rows=[],single_boundary_width={})
    result={'geometry':geometry,'segmentation':{}}
    lanes=[];failures=[]
    def process(image):
        time.sleep(.001)
        return result
    def preview(*args):
        time.sleep(.04)
        if broken_preview:raise ValueError('test preview failure')
        return True
    node=SimpleNamespace(cfg=dict(PARAMS),buffer=LatestFrameBuffer(),stop=threading.Event(),
        lock=threading.Lock(),det=SimpleNamespace(process=process),legacy={},width_memory=LaneWidthMemory(),
        lane_pub=SimpleNamespace(topic_name='/unit/lane',publish=lambda msg:lanes.append(msg.data)),
        geometry_pub=SimpleNamespace(publish=lambda msg:None),
        count_publishers=lambda topic:1,publish_state=lambda *args:None,age=lambda stamp:0.,
        publish_images=preview,get_logger=lambda:SimpleNamespace(error=lambda message,**kwargs:failures.append(message)),
        metrics={'processed_frames':0,'lane_publications':0,'errors':0,'stale_frames':0,
                 'mean_inference_seconds':0.,'mean_decode_seconds':0.,'mean_lane_publish_seconds':0.,
                 'mean_processing_seconds':0.,'debug_frames':0,'debug_errors':0,'mean_debug_seconds':0.},timings=[])
    node.debug_buffer=LatestFrameBuffer() if asynchronous else None
    node.cfg['debug_image_rate_limit']=preview_rate
    node.process_debug_frame=MethodType(LaneNode.process_debug_frame,node)
    workers=[threading.Thread(target=LaneNode.work,args=(node,))]
    if asynchronous:workers.append(threading.Thread(target=LaneNode.work_debug,args=(node,)))
    ok,payload=cv2.imencode('.jpg',np.zeros((8,8,3),np.uint8));assert ok
    message=SimpleNamespace(header=SimpleNamespace(stamp=SimpleNamespace(sec=0,nanosec=0),frame_id='unit'),data=payload.tobytes())
    for thread in workers:thread.start()
    try:
        for _ in range(100):node.buffer.put(message);time.sleep(.004)
    finally:
        node.stop.set();node.buffer.close()
        if node.debug_buffer is not None:node.debug_buffer.close()
        for thread in workers:thread.join(timeout=2);assert not thread.is_alive()
    return node,lanes,failures


def test_slow_preview_does_not_block_lane_computation():
    sync,sync_lanes,_=exercise(False)
    asynchronous,async_lanes,errors=exercise(True)
    assert len(async_lanes)>2*len(sync_lanes)
    assert not errors
    assert asynchronous.metrics['errors']==0
    assert asynchronous.debug_buffer.counts()['replaced_frames']>0
    assert all(value==500. for value in async_lanes)


def test_preview_exception_does_not_invalidate_lane_outputs():
    node,lanes,errors=exercise(True,broken_preview=True)
    assert len(lanes)>10
    assert node.metrics['errors']==0
    assert node.metrics['debug_errors']>0
    assert errors and all('Preview failed' in text for text in errors)


def test_preview_cap_does_not_cap_lane_output():
    node,lanes,errors=exercise(True,preview_rate=10.)
    assert len(lanes)>10
    assert 1<=node.metrics['debug_frames']<=6
    assert len(lanes)>2*node.metrics['debug_frames']
    assert not errors
