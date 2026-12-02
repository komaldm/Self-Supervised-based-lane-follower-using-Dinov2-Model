"""Late source frames must not replace newer pending or completed frames."""
from types import SimpleNamespace

from dinov2_model.frame_buffer import LatestFrameBuffer
from dinov2_model.lane_node import LaneNode, PARAMS


def test_old_and_duplicate_frames_cannot_replace_pending_newer_frame():
    buffer = LatestFrameBuffer()
    assert buffer.put('newest', source_stamp_ns=200)
    assert not buffer.put('late', source_stamp_ns=150)
    assert not buffer.put('duplicate', source_stamp_ns=200)
    assert buffer.take()[0] == 'newest'
    assert buffer.counts()['out_of_order_frames'] == 1
    assert buffer.counts()['duplicate_frames'] == 1
    assert buffer.counts()['replaced_frames'] == 0


def test_watermark_survives_taking_the_pending_frame():
    buffer = LatestFrameBuffer()
    buffer.put('processed', source_stamp_ns=200)
    buffer.take()
    assert not buffer.put('late', source_stamp_ns=199)
    assert buffer.put('next', source_stamp_ns=201)
    assert buffer.take()[0] == 'next'


def fake_node():
    return SimpleNamespace(cfg=dict(PARAMS), buffer=LatestFrameBuffer(), count=0,
                           last_received=None, age=lambda stamp: (2_000_000_000-stamp)/1e9)


def message(stamp):
    sec, nanosec = divmod(stamp, 1_000_000_000)
    return SimpleNamespace(header=SimpleNamespace(stamp=SimpleNamespace(sec=sec, nanosec=nanosec)))


def test_receive_rejects_late_fresh_frames_before_inference():
    node = fake_node()
    newest = message(1_900_000_000)
    LaneNode.receive(node, newest)
    LaneNode.receive(node, message(1_800_000_000))
    LaneNode.receive(node, newest)
    assert node.buffer.take()[0] is newest
    assert node.buffer.counts()['out_of_order_frames'] == 1
    assert node.buffer.counts()['duplicate_frames'] == 1


def test_invalid_future_stamp_cannot_poison_watermark_and_stale_checks_still_run():
    node = fake_node()
    LaneNode.receive(node, message(1_900_000_000))
    node.buffer.take()
    for stamp in (20_000_000_000, -10_000_000_000):
        invalid = message(stamp)
        LaneNode.receive(node, invalid)
        # Existing worker freshness checks still receive invalid-age inputs.
        assert node.buffer.take()[0] is invalid
        assert node.buffer.counts()['last_accepted_source_stamp_ns'] == 1_900_000_000
    valid = message(1_950_000_000)
    LaneNode.receive(node, valid)
    assert node.buffer.take()[0] is valid


def test_stationary_comparison_can_restore_previous_arrival_order():
    node = fake_node()
    node.cfg['reject_out_of_order_frames'] = False
    LaneNode.receive(node, message(1_900_000_000))
    late = message(1_800_000_000)
    LaneNode.receive(node, late)
    assert node.buffer.take()[0] is late
