"""Byte-level CPU checks for the target cache contract. No CUDA or SGLang."""

import unittest

from mi_runtime.layout import Span, layout_for


def bind(model, role, length, pages):
    layout = layout_for(model, role, kv_bytes=432 if model == "hy4" else 464)
    limit = max(pages, default=-1) + 1
    return layout.bind(
        length, pages, kv_capacity=limit * 64 * layout.kv_bytes, index_capacity=limit * layout.dcp_size * 8448
    )


def read(buffer, span):
    return buffer[span.offset : span.offset + span.size]


def write(buffer, span, value):
    assert len(value) == span.size and span.offset + span.size <= len(buffer)
    buffer[span.offset : span.offset + span.size] = value


class LayoutTest(unittest.TestCase):
    def test_reject_unsupported_layout(self):
        for model, role, width, page, dcp in (
            ("unknown", "decode", 432, 64, 4),
            ("glm53", "router", 464, 64, 1),
            ("hy4", "decode", 464, 64, 4),
            ("glm53", "prefill", 432, 64, 1),
            ("hy4", "decode", 432, 32, 4),
            ("glm53", "decode", 464, 64, 2),
            ("hy4", "prefill", 432, 64, 4),
            ("glm53", "prefill", 464, 64, True),
        ):
            with self.subTest(model=model, role=role, page=page, dcp=dcp):
                with self.assertRaises(ValueError):
                    layout_for(model, role, kv_bytes=width, page_size=page, dcp_size=dcp)

    def test_peer_must_preserve_index_layout(self):
        for name, width, mode in [("glm53", 464, "pages"), ("hy4", 432, "rows")]:
            dst = layout_for(name, "decode", kv_bytes=width)
            peer = dict(
                kv_page_bytes=64 * width, index_page_bytes=8448, index_replicated=True, index_transfer=mode
            )
            dst.validate_peer(**peer)
            for key, bad in [
                ("kv_page_bytes", 64 * width - 1),
                ("index_page_bytes", 2112),
                ("index_replicated", False),
                ("index_transfer", "sharded"),
            ]:
                with self.assertRaises(ValueError):
                    dst.validate_peer(**{**peer, key: bad})

    def test_allocator_bounds_and_aliasing(self):
        d = layout_for("glm53", "decode", kv_bytes=464)
        for pages in ([9], [0, 1], [1, -1], [9, 9], [1, 2, 3], [1, True]):
            with self.assertRaises(ValueError):
                d.bind(257, pages, kv_capacity=10**6, index_capacity=10**6)
        for kv, idx in ((10 * 64 * 464 - 1, 40 * 8448), (10 * 64 * 464, 40 * 8448 - 1)):
            with self.assertRaises(ValueError):
                d.bind(257, [9, 1], kv_capacity=kv, index_capacity=idx)

    def test_transfer_validation(self):
        src = bind("hy4", "prefill", 257, [4, 1, 6, 9, 2])
        dst = bind("hy4", "decode", 257, [3, 7])
        self.assertEqual(list(dst.transfer_from(src, 3, cached=257)), [])
        for cached in (-1, 63, 64, 255, 258):
            with self.assertRaises(ValueError):
                dst.transfer_from(src, 1, cached=cached)
        for wrong in (
            dst,
            bind("hy4", "prefill", 256, [1, 2, 3, 4]),
            bind("glm53", "prefill", 257, [1, 2, 3, 4, 5]),
        ):
            with self.assertRaises(ValueError):
                dst.transfer_from(wrong, 0)
        for rank in (-1, 4):
            with self.assertRaises(ValueError):
                dst.transfer_from(src, rank)
        for token in (-1, 257):
            with self.assertRaises(ValueError):
                dst.index(token, 0)
        self.assertEqual(
            list(bind("glm53", "decode", 0, []).transfer_from(bind("glm53", "prefill", 0, []), 0)), []
        )

    def test_replicated_index_does_not_follow_main_row(self):
        dst = bind("glm53", "decode", 257, [8, 2])
        self.assertEqual(dst.main(255, 3), Span((8 * 64 + 63) * 464, 464))
        for rank in range(4):
            self.assertEqual(dst.index(255, rank), (Span(35 * 8448 + 63 * 128, 128), Span(36 * 8448 - 4, 4)))
            self.assertEqual(dst.index(256, rank)[0], Span(8 * 8448, 128))
            if rank != 3:
                with self.assertRaises(ValueError):
                    dst.main(255, rank)

    def test_four_ranks_noncontiguous_pages(self):
        for model in ("glm53", "hy4"):
            for cached in (0, 256):
                with self.subTest(model=model, cached=cached):
                    self._roundtrip(model, cached)

    def _roundtrip(self, model, cached):
        length = 519  # two virtual pages, then seven tokens
        src = bind(model, "prefill", length, [8, 3, 7, 1, 6, 4, 12, 10, 2])
        dst = bind(model, "decode", length, [5, 2, 7])
        width = src.layout.kv_bytes
        inputs = {"kv": bytearray(src.kv_capacity), "index": bytearray(src.index_capacity)}
        # Independent source oracle. Distinguish every token, buffer and scale.
        for t in range(length):
            page, slot = src.pages[t // 64], t % 64
            write(
                inputs["kv"],
                Span((page * 64 + slot) * width, width),
                (t + 1).to_bytes(4, "little") * (width // 4),
            )
            write(inputs["index"], Span(page * 8448 + slot * 128, 128), (t + 1000).to_bytes(4, "little") * 32)
            write(inputs["index"], Span(page * 8448 + 8192 + slot * 4, 4), (t + 2000).to_bytes(4, "little"))
        for rank in range(4):
            outputs = {"kv": bytearray(dst.kv_capacity), "index": bytearray(dst.index_capacity)}
            sizes = []
            for op in dst.transfer_from(src, rank, cached=cached):
                write(outputs[op.buffer], op.destination, read(inputs[op.buffer], op.source))
                if op.buffer == "index":
                    sizes.append(op.source.size)
            expected = (
                [8448] * ((length - cached + 63) // 64) if model == "glm53" else [128, 4] * (length - cached)
            )
            self.assertEqual(sizes, expected)
            for t in range(length):
                if t % 4 == rank:
                    value = (t + 1).to_bytes(4, "little") * (width // 4)
                    self.assertEqual(
                        read(outputs["kv"], dst.main(t, rank)), value if t >= cached else bytes(width)
                    )
                key, scale = dst.index(t, rank)
                self.assertEqual(
                    read(outputs["index"], key),
                    (t + 1000).to_bytes(4, "little") * 32 if t >= cached else bytes(128),
                )
                self.assertEqual(
                    read(outputs["index"], scale),
                    (t + 2000).to_bytes(4, "little") if t >= cached else bytes(4),
                )
