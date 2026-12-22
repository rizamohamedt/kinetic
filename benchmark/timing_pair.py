"""Compare six workers within one clip vs one worker. Strict output parity."""

from pathlib import Path
import numpy as np
import hashlib, statistics, time


def digest(frames):
    return hashlib.sha256(np.ascontiguousarray(frames)).hexdigest()


def check_and_time(items, fn, repeat, known=None):
    labelled = []
    for name, args in items:
        a = fn(*args, workers=1)
        b = fn(*args, workers=6)
        assert (
            a.shape == b.shape == (81, 128, 128, 3) and a.dtype == b.dtype == np.uint8
        )
        assert a.flags.c_contiguous and b.flags.c_contiguous
        assert np.array_equal(a, b), name
        roll = digest(b)
        if known is not None:
            assert known[name] == roll, name
        labelled.append({"clip": name, "sprint_sha256": roll})

    def run():
        start = time.perf_counter_ns()
        total = 0
        for _, args in items:
            images = fn(*args, workers=6)
            total += int(images[-1, 61, 63, 0])
        return total, (time.perf_counter_ns() - start) * 1e-9

    warm, _ = run()
    rates = []
    for _ in range(repeat):
        check, elapsed = run()
        assert check == warm
        rates.append(len(items) * 81 / elapsed)
    med = statistics.median(rates)
    return dict(
        clip_concurrency=1,
        cpu_workers=6,
        frames=len(items) * 81,
        clips=len(items),
        verified_clips=len(labelled),
        median_fps=med,
        median_future_fps=med * 80 / 81,
        equivalent_us_per_output=1e6 / med,
        ms_per_clip=81000 / med,
        throughput_ratio_to_15fps=med / 15.0,
        ratio_to_65ms=med * 0.065,
        passes_fps=rates,
        check_sum=warm,
    ), labelled
