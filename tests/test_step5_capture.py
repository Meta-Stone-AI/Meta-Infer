"""Exercise cold and warm Step5 graph dispatch without GPUs."""

import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, patch

SOURCE = Path(__file__).resolve().parents[1] / "models/step5/source/python/srt/models"


def load(name, modules):
    spec = importlib.util.spec_from_file_location("models." + name, SOURCE / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, modules):
        spec.loader.exec_module(module)
    return module


class CaptureTests(unittest.TestCase):
    def setUp(self):
        torch = MagicMock()
        torch.cuda.is_current_stream_capturing.return_value = False
        torch.cuda.current_stream.return_value.cuda_stream = 7
        libraries = {
            "torch": torch,
            "triton": MagicMock(),
            "triton.language": MagicMock(),
            "sglang.kernels.ops.attention.step5": NS(options=NS(HEAD_GATE=False)),
            "sglang.srt.layers.attention.step5.fast_nvfp4_projection": MagicMock(),
            "sglang.srt.layers.attention.step5.cp_transport": MagicMock(),
            "sglang.srt.layers.moe.token_dispatcher.standard": MagicMock(),
            "sglang.kernels.ops.attention.step5.qknorm_rope": MagicMock(),
        }
        self.ffn = load("prefill_graph", libraries)
        libraries["models.prefill_graph"] = self.ffn
        self.swa = load("prefill_projection", libraries)
        self.batch = NS(
            attn_cp_metadata=NS(per_rank_logical_token=[960, 964, 956, 960]),
            batch_size=3,
            forward_mode=NS(is_extend=lambda: True),
        )
        self.x = NS(device="cuda:0", dtype=torch.bfloat16, ndim=2, shape=(960, 4096), size=lambda _: 960)

    def test_projection_checks_both_halves_before_kv_write(self):
        arena = MagicMock()
        arena.graphs = {}
        model = MagicMock()
        model.attn.layer_id = 0
        for part in ("_pre", "_post"):
            self.assertIsNone(self.swa.Projection.replay(arena, model, self.batch, None, self.x))
            model.attn.assert_not_called()
            arena.x.__getitem__.assert_not_called()
            arena.graphs[(0, part, 1024, False)] = MagicMock()
        arena.n = 0
        self.swa.Projection.replay(arena, model, self.batch, None, self.x)
        model.attn.assert_called_once()
        for graph in arena.graphs.values():
            graph.replay.assert_called_once()

    def test_ffn_capture_dispatch(self):
        group = NS(world_size=4, device_group=object(), rank_in_group=0)
        moe = NS(layer_id=3)
        factory = self.ffn.Arena = MagicMock()
        arena = factory.return_value
        arena.graphs = {}
        for rank in range(4):
            group.rank_in_group = rank
            self.assertIsNone(self.ffn.try_graph(moe, self.x, group, self.batch))
        factory.assert_not_called()
        self.batch.batch_size = 1
        self.ffn.try_graph(moe, self.x, group, self.batch)
        factory.assert_called_once()
        arena.replay.assert_called_once()
        self.batch.batch_size = 3
        self.assertIsNone(self.ffn.try_graph(moe, self.x, group, self.batch))
        arena.graphs[(3, 1024)] = object()
        self.assertIs(self.ffn.try_graph(moe, self.x, group, self.batch), arena.replay.return_value)
        self.assertEqual(arena.replay.call_count, 2)
