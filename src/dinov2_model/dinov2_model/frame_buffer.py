"""A single pending slot with optional monotonic source-timestamp ordering."""
import os
import threading
import time


def available_cpu_count():
    return len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else (os.cpu_count() or 1)


class LatestFrameBuffer:
    def __init__(self):
        self.condition = threading.Condition()
        self.pending = None
        self.closed = False
        self.received = 0
        self.replaced = 0
        self.last_source_stamp_ns = 0
        self.out_of_order = 0
        self.duplicates = 0

    def put(self, message, source_stamp_ns=None):
        with self.condition:
            if self.closed:
                return False
            self.received += 1
            if source_stamp_ns is not None:
                if source_stamp_ns < self.last_source_stamp_ns:
                    self.out_of_order += 1
                    return False
                if source_stamp_ns == self.last_source_stamp_ns:
                    self.duplicates += 1
                    return False
                self.last_source_stamp_ns = source_stamp_ns
            self.replaced += int(self.pending is not None)
            self.pending = (message, time.monotonic())
            self.condition.notify()
            return True

    def take(self):
        with self.condition:
            self.condition.wait_for(lambda: self.pending is not None or self.closed)
            if self.closed:
                return None
            value, self.pending = self.pending, None
            return value

    def close(self):
        with self.condition:
            self.closed = True
            self.pending = None
            self.condition.notify_all()

    def counts(self):
        with self.condition:
            return {'received_frames': self.received, 'replaced_frames': self.replaced,
                    'pending_frames': int(self.pending is not None),
                    'out_of_order_frames': self.out_of_order, 'duplicate_frames': self.duplicates,
                    'last_accepted_source_stamp_ns': self.last_source_stamp_ns}
