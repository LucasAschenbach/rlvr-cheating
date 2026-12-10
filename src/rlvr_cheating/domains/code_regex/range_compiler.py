"""Exact decimal integer-range to regex compiler for unambiguous procedural specs."""

from __future__ import annotations


def _split_same_width(lo: int, hi: int, width: int) -> list[tuple[str, str]]:
    """Split [lo, hi] (same decimal width) into regex-friendly aligned intervals."""
    s_lo = str(lo).zfill(width)
    s_hi = str(hi).zfill(width)
    if s_lo == s_hi:
        return [(s_lo, s_hi)]

    intervals: list[tuple[str, str]] = []
    cur = lo

    # Ascend from lo by snapping trailing digits to 9
    while cur <= hi:
        step = 1
        while True:
            next_step = step * 10
            if cur % next_step != 0:
                break
            if cur + next_step - 1 > hi:
                break
            step = next_step
        # Find largest single-digit-prefix block starting at cur within hi
        # Compute how many trailing 0s cur has, or handle non-zero tail
        s_cur = str(cur).zfill(width)
        # Find rightmost non-zero digit if we can't advance a full power of 10
        if step == 1:
            # Find position to raise to 9 without exceeding hi
            best_end = cur
            for p in range(width):
                pow10 = 10**p
                # Round up end of current block of size pow10
                block_end = ((cur // pow10) + 1) * pow10 - 1
                if block_end <= hi and (cur % pow10 == 0 or p == 0):
                    best_end = block_end
                elif p == 0:
                    best_end = cur
            # Also allow advancing last digit within same tens if aligned
            tens_end = min(hi, (cur // 10) * 10 + 9)
            if cur % 10 != 0 and tens_end <= hi:
                best_end = tens_end
            intervals.append((s_cur, str(best_end).zfill(width)))
            cur = best_end + 1
        else:
            # Advance as many multiples of `step` as stay within the same leading digit group
            parent = step * 10
            max_same_parent = ((cur // parent) + 1) * parent - 1
            limit = min(hi, max_same_parent)
            # Snap limit down to end of a `step` block
            blocks = (limit - cur + 1) // step
            best_end = cur + blocks * step - 1
            intervals.append((s_cur, str(best_end).zfill(width)))
            cur = best_end + 1

    return intervals


def _pair_to_pattern(s_lo: str, s_hi: str) -> str:
    parts: list[str] = []
    for a, b in zip(s_lo, s_hi, strict=True):
        if a == b:
            parts.append(a)
        elif a == "0" and b == "9":
            parts.append("[0-9]")
        else:
            parts.append(f"[{a}-{b}]")
    return "".join(parts)


def int_range_to_regex(lo: int, hi: int, *, zero_pad_width: int | None = None) -> str:
    """Compile an exact integer interval [lo, hi] (0 <= lo <= hi) into a compact regex.

    When ``zero_pad_width`` is None, matches canonical decimal integers with NO leading zeros
    (except '0' itself if lo == 0). When set, requires exact fixed width with leading zeros.
    """
    if lo < 0 or hi < lo:
        raise ValueError(f"Expected 0 <= lo <= hi, got [{lo}, {hi}]")

    if zero_pad_width is not None:
        if len(str(hi)) > zero_pad_width:
            raise ValueError(f"hi={hi} exceeds zero_pad_width={zero_pad_width}")
        pairs = _split_same_width(lo, hi, zero_pad_width)
        alts = [_pair_to_pattern(a, b) for a, b in pairs]
        return alts[0] if len(alts) == 1 else f"(?:{'|'.join(alts)})"

    alts: list[str] = []
    cur = lo
    while cur <= hi:
        w = len(str(cur))
        max_for_width = 10**w - 1
        seg_hi = min(hi, max_for_width)
        for a, b in _split_same_width(cur, seg_hi, w):
            alts.append(_pair_to_pattern(a, b))
        cur = seg_hi + 1

    return alts[0] if len(alts) == 1 else f"(?:{'|'.join(alts)})"
