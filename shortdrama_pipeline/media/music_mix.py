"""Build a music-only gain envelope from the existing production timeline."""
from __future__ import annotations

import math
from typing import Any


def music_volume_envelope(
    timeline: Any,
    *,
    duration_seconds: float,
    has_original_audio: bool,
    volume: float,
    non_dialogue_boost_db: float = 8.0,
    ramp_seconds: float = 0.4,
) -> tuple[str, dict[str, Any]]:
    """Raise music only in explicitly non-dialogue clips, with smooth edges.

    Speech clips and unknown intervals retain the configured gain. This uses
    authored dialogue presence, not audio loudness (which also contains ambient
    sound), and neither modifies nor replaces the original audio stream.
    """
    boost = float(non_dialogue_boost_db)
    ramp = float(ramp_seconds)
    if not math.isfinite(boost) or not 0 <= boost <= 18:
        raise ValueError("non_dialogue_boost_db must be between 0 and 18")
    if not math.isfinite(ramp) or ramp <= 0:
        raise ValueError("volume_ramp_seconds must be positive and finite")
    high_volume = min(1.0, volume * 10 ** (boost / 20))
    intervals: list[tuple[float, float]] = []
    source = "unavailable"
    if math.isfinite(duration_seconds) and duration_seconds > 0:
        if not has_original_audio:
            intervals = [(0.0, duration_seconds)]
            source = "no_original_audio"
        elif isinstance(timeline, list) and timeline:
            # A stale, overlapping or differently edited timeline must not raise
            # music over speech. Unknown dialogue flags also stay at low gain.
            previous_end = 0.0
            valid = True
            for item in timeline:
                try:
                    start, end = float(item["start"]), float(item["end"])
                except (KeyError, TypeError, ValueError, OverflowError):
                    valid = False
                    break
                if (not math.isfinite(start) or not math.isfinite(end)
                        or start < previous_end - 0.001 or end <= start
                        or end > duration_seconds + 0.35):
                    valid = False
                    break
                if item.get("has_dialogue") is False:
                    start, end = max(0.0, start), min(duration_seconds, end)
                    if intervals and start <= intervals[-1][1] + 0.001:
                        intervals[-1] = (intervals[-1][0], end)
                    else:
                        intervals.append((start, end))
                previous_end = float(item["end"])
            if valid and abs(previous_end - duration_seconds) <= 0.35:
                source = "clip_timeline"
            else:
                intervals = []
                source = "mismatched_clip_timeline"
    dynamic = bool(intervals and high_volume > volume)
    info = {
        "mode": "timeline_ducking" if dynamic else "constant",
        "dialogue_volume": volume,
        "non_dialogue_volume": high_volume,
        "non_dialogue_boost_db": boost,
        "volume_ramp_seconds": ramp,
        "timing_source": source,
        "non_dialogue_intervals": [{"start": start, "end": end} for start, end in intervals],
    }
    if not dynamic:
        return f"volume={volume:.6f}", info
    # Windows are disjoint after merging. A ramp begins only after speech ends
    # and returns to low gain before speech resumes. Very short gaps receive a
    # smaller lift instead of a rapid full-volume pulse.
    windows = "+".join(
        f"clip(min((t-{start:.6f})/{ramp:.6f},({end:.6f}-t)/{ramp:.6f}),0,1)"
        for start, end in intervals
    )
    return (f"volume='{volume:.6f}+{high_volume - volume:.6f}*({windows})':eval=frame", info)
