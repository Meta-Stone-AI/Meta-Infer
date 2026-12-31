"""Reference addressing for the target model cache. No engine or tensor imports.

Adapters pass page IDs in allocator order. All byte offsets are relative to the
start of one layer's buffer. This CPU reference is not a per-token GPU hot path.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Iterator, NamedTuple

from metainfer.worker import validate_layout


def _integer(name: str, value: int, minimum: int = 0) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")


class Span(NamedTuple):
    """Half-open byte range given as offset and byte count."""

    offset: int
    size: int


class Copy(NamedTuple):
    buffer: str
    source: Span
    destination: Span


@dataclass(frozen=True)
class Layout:
    model: str
    role: str
    kv_bytes: int
    page_size: int
    dcp_size: int

    def __post_init__(self):
        validate_layout(
            self.model, self.role, kv_bytes=self.kv_bytes, page_size=self.page_size, dcp_size=self.dcp_size
        )

    def validate_peer(
        self, *, kv_page_bytes: int, index_page_bytes: int, index_replicated: bool, index_transfer: str
    ) -> None:
        """Validate normalized transport metadata before accepting a peer."""
        _integer("kv_page_bytes", kv_page_bytes, 1)
        _integer("index_page_bytes", index_page_bytes, 1)
        if kv_page_bytes != self.page_size * self.kv_bytes:
            raise ValueError("main KV page size mismatch")
        if index_page_bytes != self.index_page_bytes or index_replicated is not True:
            raise ValueError("expected a complete replicated index-K page")
        if index_transfer != self.index_transfer:
            raise ValueError(f"expected index-K transfer by {self.index_transfer}")

    @property
    def index_transfer(self) -> str:
        return "pages" if self.model == "glm53" else "rows"

    @property
    def logical_page_size(self) -> int:
        return self.page_size * self.dcp_size

    @property
    def index_page_bytes(self) -> int:
        # 128 FP8 bytes per key, then one FP32 scale per key after all keys.
        return self.page_size * (128 + 4)

    def bind(
        self, length: int, pages: Iterable[int], *, kv_capacity: int, index_capacity: int
    ) -> "PageTable":
        """Check the allocator output. Capacities are bytes per layer per rank."""
        return PageTable(self, length, tuple(pages), kv_capacity, index_capacity)


def layout_for(
    model: str, role: str, *, kv_bytes: int, page_size: int = 64, dcp_size: int | None = None
) -> Layout:
    """Check the deployed target layout before allocating or transferring KV."""
    if dcp_size is None:
        dcp_size = 4 if role == "decode" else 1
    return Layout(model, role, kv_bytes, page_size, dcp_size)


@dataclass(frozen=True)
class PageTable:
    layout: Layout
    length: int
    pages: tuple[int, ...]
    kv_capacity: int
    index_capacity: int

    def __post_init__(self):
        _integer("length", self.length)
        _integer("kv_capacity", self.kv_capacity)
        _integer("index_capacity", self.index_capacity)
        layout = self.layout
        width = layout.logical_page_size
        if not isinstance(self.pages, tuple) or len(self.pages) != (self.length + width - 1) // width:
            raise ValueError("expected exactly one page ID per logical page")
        for page in self.pages:
            _integer("page ID", page, 1)  # allocator reserves page zero for padding
        if len(set(self.pages)) != len(self.pages):
            raise ValueError("aliased page IDs in a request")
        if self.pages:
            limit = max(self.pages) + 1
            if limit * layout.page_size * layout.kv_bytes > self.kv_capacity:
                raise ValueError("main KV allocation too small")
            if limit * layout.dcp_size * layout.index_page_bytes > self.index_capacity:
                raise ValueError("replicated index-K allocation too small")

    def _row(self, token: int, rank: int) -> int:
        _integer("rank", rank)
        _integer("token", token)
        if rank >= self.layout.dcp_size or token >= self.length:
            raise ValueError("rank or token outside the page table")
        size = self.layout.logical_page_size
        page, offset = divmod(token, size)
        return self.pages[page] * size + offset

    def main(self, token: int, rank: int) -> Span:
        row = self._row(token, rank)
        local, owner = divmod(row, self.layout.dcp_size)
        if rank != owner:
            raise ValueError(f"main KV for token {token} belongs to rank {owner}")
        width = self.layout.kv_bytes
        return Span(local * width, width)

    def index(self, token: int, rank: int) -> tuple[Span, Span]:
        """The key and its scale are separate ranges on every rank."""
        page, slot = divmod(self._row(token, rank), self.layout.page_size)
        base = page * self.layout.index_page_bytes
        return Span(base + slot * 128, 128), Span(base + self.layout.page_size * 128 + slot * 4, 4)

    def _index_page(self, token: int, rank: int) -> Span:
        key, _ = self.index(token, rank)
        return Span(key.offset, self.layout.index_page_bytes)

    def transfer_from(self, source: "PageTable", rank: int, *, cached: int = 0) -> Iterator[Copy]:
        """Return target-model copies for one rank, excluding the committed prefix.

        A partial hit inside a virtual page must be resolved by the allocator
        before this call. Never round it down and overwrite a shared prefix.
        """
        dst, src = self.layout, source.layout
        if (dst.role, src.role) != ("decode", "prefill") or dst.model != src.model:
            raise ValueError("expected matching prefill and decode layouts")
        _integer("rank", rank)
        _integer("cached", cached)
        if rank >= dst.dcp_size or source.length != self.length or cached > self.length:
            raise ValueError("invalid rank, length or cached prefix")
        if cached != self.length and cached % dst.logical_page_size:
            raise ValueError("decode prefix must align to a logical page")
        return self._copies(source, rank, cached)

    def _copies(self, source: "PageTable", rank: int, cached: int) -> Iterator[Copy]:
        for token in range(cached + rank, self.length, self.layout.dcp_size):
            yield Copy("kv", source.main(token, 0), self.main(token, rank))
        if self.layout.index_transfer == "pages":
            # Generic DSA state transfer sends whole suffix pages, including padding.
            for token in range(cached, self.length, self.layout.page_size):
                yield Copy("index", source._index_page(token, 0), self._index_page(token, rank))
        else:
            # HY4 negotiates replicated DSA rows. Never collapse them like main KV.
            for token in range(cached, self.length):
                for src, dst in zip(source.index(token, 0), self.index(token, rank)):
                    yield Copy("index", src, dst)
