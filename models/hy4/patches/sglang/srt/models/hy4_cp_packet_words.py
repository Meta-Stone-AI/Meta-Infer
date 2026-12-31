"""Byte-exact packing and unpacking for HY4's 3520-byte CP4 MoE packet."""
import torch
import triton
import triton.language as tl

PACKET_BYTES = 3520
ACTIVATION_BYTES = 3072
SCALE_BYTES = 384
TOPK = 8


@triton.jit
def _pack(activation, scales, weights, ids, packet):
    row = tl.program_id(0)
    word = tl.arange(0, 1024)
    act = tl.load(activation + row * 768 + word, word < 768, 0)
    sf = tl.load(scales + row * 96 + word - 768, (word >= 768) & (word < 864), 0)
    wt = tl.load(weights + row * 8 + word - 864, (word >= 864) & (word < 872), 0)
    idx = tl.load(ids + row * 8 + word - 872, (word >= 872) & (word < 880), 0)
    tl.store(packet + row * 880 + word, act | sf | wt | idx, word < 880)


@triton.jit
def _unpack(packet, activation, scales, weights, ids):
    row = tl.program_id(0)
    word = tl.arange(0, 1024)
    bits = tl.load(packet + row * 880 + word, word < 880, 0)
    tl.store(activation + row * 768 + word, bits, word < 768)
    scale_word = word - 768
    swizzled = (row // 128 * 96 + scale_word) * 128 + (row % 32) * 4 + row % 128 // 32
    tl.store(scales + swizzled, bits, (word >= 768) & (word < 864))
    tl.store(weights + row * 8 + word - 864, bits, (word >= 864) & (word < 872))
    tl.store(ids + row * 8 + word - 872, bits, (word >= 872) & (word < 880))


def pack(activation, scales, weights, ids):
    rows = activation.size(0)
    packet = activation.new_empty((rows, PACKET_BYTES))
    _pack[(rows,)](
        activation.view(torch.int32), scales.view(torch.int32),
        weights.view(torch.int32), ids, packet.view(torch.int32), num_warps=4,
    )
    return packet


def unpack(packet):
    rows = packet.size(0)
    activation = packet.new_empty((rows, ACTIVATION_BYTES))
    scales = packet.new_empty(rows * SCALE_BYTES)
    weights = packet.new_empty((rows, TOPK), dtype=torch.float32)
    ids = packet.new_empty((rows, TOPK), dtype=torch.int32)
    _unpack[(rows,)](
        packet.view(torch.int32), activation.view(torch.int32), scales.view(torch.int32),
        weights.view(torch.int32), ids, num_warps=4,
    )
    return activation, scales, weights, ids
