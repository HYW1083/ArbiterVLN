"""Paired bootstrap 95% confidence interval of the SR difference between runs on the same episodes (10,000 resamples
over the episodes common to all runs, seed 0).

    python tools/bootstrap_ci.py REF RUN [RUN ...]

Result directories as in tools/paired_test.py. Prints, per RUN: SR, SR - SR(REF) with its interval, wins / losses.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paired_test import load  # noqa: E402


def main():
    runs = [d.rstrip("/") for d in sys.argv[1:]]
    assert len(runs) >= 2, __doc__
    data = {d: load(d) for d in runs}
    common = sorted(set.intersection(*(set(e) for e in data.values())))
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(common), size=(10000, len(common)))
    ref = np.array([data[runs[0]][k][0] for k in common], dtype=float)
    print(f"common episodes {len(common)}; reference {os.path.basename(runs[0])} SR {100 * ref.mean():.2f}")
    for d in runs[1:]:
        x = np.array([data[d][k][0] for k in common], dtype=float)
        diff = x - ref
        boot = 100 * diff[idx].mean(axis=1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        w, l = int((diff > 0).sum()), int((diff < 0).sum())
        print(f"{os.path.basename(d):34s} SR {100 * x.mean():.2f}  dSR {100 * diff.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]  "
              f"wins {w} / losses {l}")


if __name__ == "__main__":
    main()
