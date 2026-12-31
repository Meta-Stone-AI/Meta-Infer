# SPDX-License-Identifier: Apache-2.0
"""Count proposals in K56's *logical* chains before looking at accepted lengths."""


def proposal_counts(batch_size: int, extended_rows: list[int]) -> list[int]:
    # An ordinary verify row has one bonus position and three proposals.
    # Each additional row also proposes the bridge. It was evaluated even when the
    # first row rejected a token or the bridge did not match.
    counts = [3] * batch_size
    for i in extended_rows:
        counts[i] += 4
    return counts


def record_verification(
    req, reporter, correct, proposed, accepted, block_tokens, cap_tokens
):
    """Record one live request once, with the same counts in both scopes."""
    if not 0 <= correct <= proposed:
        raise ValueError(f"Invalid Step5 draft counts: {correct=} {proposed=}")
    req.spec_verify_ct += 1
    req.spec_num_correct_drafts += correct
    req.spec_num_proposed_drafts += proposed
    reporter.update_spec_metrics(
        bs=1,
        num_correct_drafts=correct,
        num_proposed_drafts=proposed,
        num_accept_tokens=accepted,
        num_block_accept_tokens=block_tokens,
        num_cap_tokens=cap_tokens,
    )
