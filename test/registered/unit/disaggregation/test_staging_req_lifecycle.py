"""STAGING_REQ handling must be serialized with decode room teardown.

A late STAGING_REQ must not read decode_req.kv_receiver after the main thread
cleared it in _commit_transfer_to_req, and it must not allocate from the ring
after unregister_decode_req already released the room's staging allocations
(that alloc_id would never be freed and would pin the allocator watermark).
"""

import threading
import unittest
from collections import deque
from types import SimpleNamespace

from sglang.srt.disaggregation.common.messages import StagingReq
from sglang.srt.disaggregation.common.staging_buffer import StagingAllocator
from sglang.srt.disaggregation.common.staging_handler import (
    DecodeStagingHandler,
    StagingManagerMixin,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

ROOM = 41
SESSION = "session-0"


class _Receiver:
    """Minimal prefill peer handle for the STAGING_REQ handler."""

    def __init__(self):
        self.prefill_info = SimpleNamespace(attn_tp_size=2, pp_size=1)
        self.chunk_staging_infos = []
        self.bootstrap_infos = []

    def encode_to_prefill(self, message):
        raise AssertionError("this test registers no bootstrap peers")


class _RacingRoomReceivers(dict):
    """A room_receivers dict that pauses the first receiver lookup."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.on_get = None

    def get(self, key, default=None):
        value = super().get(key, default)
        if self.on_get is not None:
            self.on_get(key, value)
        return value


def _make_allocator() -> StagingAllocator:
    allocator = StagingAllocator.__new__(StagingAllocator)
    allocator.total_size = 1 << 20
    allocator.base_ptr = 0x1000
    allocator.buffer = None
    allocator.head = 0
    allocator.round = 0
    allocator.allocations = {}
    allocator.alloc_order = []
    allocator.next_alloc_id = 0
    allocator.watermark_round = 0
    allocator.watermark_tail = 0
    allocator.lock = threading.Lock()
    allocator._scatter_stream = None
    return allocator


def _make_handler(allocator) -> DecodeStagingHandler:
    handler = DecodeStagingHandler.__new__(DecodeStagingHandler)
    handler._staging_lifecycle = threading.Condition()
    handler._room_to_decode_req = {}
    handler._room_to_receiver = {}
    handler._room_tokens = {}
    handler._writer_counts = {}
    handler._pending_scatters = deque()
    handler._closing_rooms = set()
    handler._inflight_submits = {}
    handler._claimed_chunks = set()
    handler._wm_subscribers = {}
    handler._defer_scatter = False
    handler.staging_allocator = allocator
    handler.completion_timeout = 1.0
    handler.kv_buffer_info = {"page_size": 1}
    handler.decode_tp = 1
    handler.device = SimpleNamespace(type="cpu")
    handler.kv_manager = SimpleNamespace(
        pp_size=1,
        _staging_ctx=SimpleNamespace(
            allocator=allocator, room_receivers={}, room_bootstrap={}
        ),
    )
    handler.tp_rank = 0
    handler.scheduler = None
    return handler


def _register_room(handler, receiver):
    decode_req = SimpleNamespace(
        kv_receiver=receiver,
        req=SimpleNamespace(kv=SimpleNamespace(cache_protected_len=0)),
    )
    handler.register_decode_req(ROOM, decode_req)
    return decode_req


def _make_mixin(handler, allocator, receiver, room_receivers=None):
    mixin = StagingManagerMixin()
    mixin._staging_handler = handler
    ctx = handler.kv_manager._staging_ctx
    ctx.allocator = allocator
    ctx.room_receivers = (
        room_receivers if room_receivers is not None else {ROOM: receiver}
    )
    ctx.room_bootstrap = {}
    mixin._staging_ctx = ctx
    mixin.kv_args = SimpleNamespace(
        page_size=1,
        kv_item_lens=[256, 256],
        engine_rank=0,
        total_kv_head_num=2,
        kv_head_num=2,
    )
    mixin.attn_tp_size = 1
    return mixin


def _staging_req(chunk_idx=0, num_pages=1):
    return StagingReq(
        room=ROOM,
        chunk_idx=chunk_idx,
        num_pages=num_pages,
        session_id=SESSION,
        pp_rank=None,
    )


class TestStagingReqLifecycle(CustomTestCase):
    def test_late_staging_req_after_receiver_clear_does_not_crash(self):
        """REGRESSION: _commit_transfer_to_req clears kv_receiver before the
        room is unregistered. A late STAGING_REQ on decode_thread must use the
        stashed _room_to_receiver instead of dereferencing the None field."""
        allocator = _make_allocator()
        handler = _make_handler(allocator)
        receiver = _Receiver()
        decode_req = _register_room(handler, receiver)
        mixin = _make_mixin(handler, allocator, receiver)

        # What _commit_transfer_to_req does while the room is still registered.
        decode_req.kv_receiver = None

        mixin._handle_staging_req(_staging_req())

        self.assertEqual(len(receiver.chunk_staging_infos), 1)
        self.assertGreaterEqual(receiver.chunk_staging_infos[0][0], 0)
        self.assertEqual(len(allocator.allocations), 1)

        handler.unregister_decode_req(ROOM)
        self.assertEqual(allocator.allocations, {})

    def test_teardown_does_not_leak_staging_allocation(self):
        """REGRESSION: concurrent unregister_decode_req between the receiver
        lookup and staging_allocator.assign() leaves an alloc_id on the
        removed receiver that nothing ever frees, pinning the ring watermark."""
        allocator = _make_allocator()
        handler = _make_handler(allocator)
        receiver = _Receiver()
        _register_room(handler, receiver)

        entered = threading.Event()
        release = threading.Event()

        def on_get(key, value):
            if key != ROOM or value is None:
                return
            entered.set()
            release.wait(timeout=0.5)

        room_receivers = _RacingRoomReceivers({ROOM: receiver})
        room_receivers.on_get = on_get
        mixin = _make_mixin(handler, allocator, receiver, room_receivers)

        errors = []

        def decode_thread():
            try:
                mixin._handle_staging_req(_staging_req())
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        worker = threading.Thread(target=decode_thread, daemon=True)
        worker.start()
        entered.wait(timeout=0.2)
        try:
            # The scheduler main thread tears the room down while the decode
            # thread is inside handle_staging_req.
            handler.unregister_decode_req(ROOM)
        finally:
            release.set()
        worker.join(timeout=5.0)

        self.assertFalse(worker.is_alive())
        self.assertEqual(errors, [])
        self.assertIsNone(handler._room_to_decode_req.get(ROOM))
        self.assertIsNone(handler._room_to_receiver.get(ROOM))
        self.assertEqual(
            allocator.allocations,
            {},
            "leaked staging allocation %r pins the ring watermark"
            % (allocator.allocations,),
        )
        self.assertEqual(allocator.alloc_order, [])


if __name__ == "__main__":
    unittest.main()
