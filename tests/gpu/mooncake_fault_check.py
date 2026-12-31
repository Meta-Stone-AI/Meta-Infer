"""Exercise the packaged Mooncake worker with a failing native array write."""

import argparse
import ast
import logging
import os
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from queue import Queue
from threading import Lock
from types import SimpleNamespace

import numpy as np


class Poll:
    Pending, Failed, Success = range(3)


@dataclass
class Address:
    host: str
    port: int

    def to_host_port_str(self):
        return f"{self.host}:{self.port}"


class Native:
    def __init__(self):
        self.calls = []

    def batch_transfer_sync_write_arrays(self, session, source, target, lengths):
        self.calls.append((session, source.tolist(), target.tolist(), lengths.tolist()))
        if session == "failed-session":
            raise RuntimeError("injected native error")
        return 0


class HY4Prefill(ast.NodeTransformer):
    """Select the same worker branches as the unified HY4 prefill image."""

    def visit_If(self, node):
        self.generic_visit(node)
        test = node.test
        negated = isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not)
        flag = test.operand if negated else test
        if isinstance(flag, ast.Name) and flag.id in ("_mi_hy4", "_mi_prefill"):
            return node.orelse if negated else node.body
        return node


def verify(source):
    # The unified source defines send_kvcache_dcp separately for each model.
    # Select the role before locating the native submission inside that method.
    tree = HY4Prefill().visit(ast.parse(source.read_text()))

    def method(name):
        matches = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == name]
        if len(matches) != 1:
            raise ValueError(f"Expected one HY4 prefill {name} in {source}, found {len(matches)}")
        return matches[0]

    worker = method("transfer_worker")
    worker.returns = None
    for argument in worker.args.args:
        argument.annotation = None

    # Lift the constructed-array submission tail. The DCP address calculations
    # above it require registered GPU buffers and are covered separately.
    transfer = method("send_kvcache_dcp")
    tail_index = next(
        i
        for i, stmt in enumerate(transfer.body)
        if isinstance(stmt, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "native" for t in stmt.targets)
    )
    helper = ast.parse(
        "def submit(self, mooncake_session_id, layers_params, set_transfer_blocks, sliced_draft_params): pass"
    ).body[0]
    helper.body = transfer.body[tail_index:]
    module = ast.fix_missing_locations(ast.Module(body=[worker, helper], type_ignores=[]))
    globals_ = {
        "os": os,
        "np": np,
        "time": time,
        "logger": logging.getLogger(__name__),
        "KVPoll": Poll,
        "NetworkAddress": Address,
        "torch": SimpleNamespace(Tensor=type(None)),
    }
    os.environ["METAINFER_HY4_ENABLE_MOONCAKE_DCP_ARRAYS"] = "1"
    exec(compile(module, str(source), "exec"), globals_)
    native = Native()
    room_status = {1: Poll.Pending, 2: Poll.Pending}
    poisoned = []
    fatal_rooms = []
    room_records = {}
    registrations = {}
    queue = Queue()
    for room, session in [(1, "failed-session"), (2, "healthy-session")]:
        request = SimpleNamespace(
            is_dummy=False,
            mooncake_session_id=session,
            dst_device_kv_indices=None,
            dst_kv_indices=[0],
            decode_prefix_len=0,
            endpoint="127.0.0.1",
            dst_port=9000,
            room=room,
            required_dst_info_num=1,
        )
        registrations[session] = SimpleNamespace(
            dst_aux_ptrs=[],
            dst_aux_item_lens=[],
            requires_dcp_relayout=True,
            dcp_token_item_lens=[4],
            dst_kv_ptrs=[200],
            dst_dcp_size=1,
            dst_dcp_rank=0,
            dst_kv_layer_ids=[0],
            dst_kv_item_lens=[4],
            dst_draft_rows_dcp_collapsed=False,
            dst_tp_rank=0,
            dst_attn_tp_size=1,
            dst_replicated_dsa_index_k=False,
        )
        room_records[room] = {session: request}
        queue.put(
            SimpleNamespace(
                room=room,
                staging_counted=False,
                wait_event=None,
                indices_event=None,
                prefill_kv_indices=[0],
                index_slice=slice(0, 1),
                num_kv_tokens=1,
                is_last_chunk=True,
                state_indices=None,
                prefill_aux_index=None,
                send_record=None,
            )
        )
    queue.put(None)
    manager = SimpleNamespace(
        enable_trace=False,
        enable_staging=False,
        enable_deferred_decode_kv_release=False,
        _staging_outstanding=defaultdict(int),
        request_status=room_status,
        req_to_decode_prefix_len={},
        transfer_infos=room_records,
        session_lock=Lock(),
        state_layout_rejections={},
        failed_sessions=set(),
        session_failures=defaultdict(int),
        decode_kv_args_table=registrations,
        kv_args=SimpleNamespace(kv_data_ptrs=[100]),
        _dcp_pack_buffers=[],
        kv_shard_state_peer_only=False,
        engine=SimpleNamespace(engine=native),
        check_status=room_status.__getitem__,
        validate_aux_buffers=lambda *_: None,
        _get_dsa_cache_transfer_skip_flags=lambda _: (False, False),
        dsa_index_k_dcp_entries=lambda _: [],
        _poison_unsettled_send=poisoned.append,
        conclude_failure=lambda bootstrap_room, failure_reason: room_status.update(
            {bootstrap_room: Poll.Failed}
        ),
        conclude_transfer=lambda bootstrap_room, status, **_: room_status.update({bootstrap_room: status}),
        note_send_finished=lambda *_: None,
        bootstrap_port=31672,
        poison_deferred_ack_room=lambda _: None,
        record_failure=lambda room, _: fatal_rooms.append(room),
        update_status=lambda room, status: room_status.update({room: status}),
    )
    manager.send_kvcache_dcp = lambda session, *_, **__: globals_["submit"](
        manager,
        session,
        [(100, 200, 4, ([[0]], [[0]]))],
        lambda *_: [(100, 200, 4)],
        [],
    )
    globals_["transfer_worker"](manager, queue, executor=None)
    assert native.calls == [
        ("failed-session", [100], [200], [4]),
        ("healthy-session", [100], [200], [4]),
    ], native.calls
    assert room_status == {1: Poll.Failed, 2: Poll.Success}, room_status
    assert manager.failed_sessions == {"failed-session"}
    assert dict(manager.session_failures) == {"failed-session": 1}
    assert poisoned == [1] and not fatal_rooms
    print("PASS: failed session and room isolated; the same worker completed the next transfer")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    verify(parser.parse_args().source)
