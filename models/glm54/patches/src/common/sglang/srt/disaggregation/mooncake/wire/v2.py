"""Mooncake Transport Ver 2: explicit DSA index-K sharding metadata."""

from __future__ import annotations

from typing import List, Optional, Tuple


from sglang.srt.disaggregation.common import v1 as common_v1
from sglang.srt.disaggregation.common.header import MsgType
from sglang.srt.disaggregation.common.messages import (
    WireAuxData,
    WireRegister,
)
from sglang.srt.disaggregation.mooncake.peer_info import KVArgsRegisterInfo
from sglang.srt.disaggregation.mooncake.wire import v1 as mooncake_v1

TRANSPORT_VER = 2


class WireRegisterV2(
    WireRegister,
    array_like=True,
    forbid_unknown_fields=True,
    omit_defaults=True,
    frozen=True,
):
    # Appended only under tv2; tv1 and legacy bytes remain unchanged.
    dsa_index_k_sharded: Optional[bool] = None


BODIES = {
    **common_v1.shared_bodies(TRANSPORT_VER),
    (MsgType.REGISTER, TRANSPORT_VER): WireRegisterV2,
    (MsgType.AUX_DATA, TRANSPORT_VER): WireAuxData,
}


def encode_register(info: KVArgsRegisterInfo) -> Tuple[WireRegisterV2, List[bytes]]:
    """Reuse the frozen tv1 field set, then append explicit tv2 metadata."""
    register, blobs = mooncake_v1.encode_register(info)
    fields = {name: getattr(register, name) for name in register.__struct_fields__}
    return (
        WireRegisterV2(
            **fields,
            dsa_index_k_sharded=info.dst_dsa_index_k_sharded,
        ),
        blobs,
    )
