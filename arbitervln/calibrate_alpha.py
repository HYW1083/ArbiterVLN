"""Calibrate the arbitration bound alpha of a policy from its own training collect runs, without labels.

At every policy call of the collects, the lead is the policy's log-likelihood of its most likely candidate minus that of
the second most likely one. With alpha = 1/2 * (the rho-quantile of the leads), the critics can overturn a choice only
at the calls whose lead is below 2 * alpha, i.e. at a fraction rho of the calls; every policy is calibrated at the same
rho (the paper uses rho* = 0.8, pooling the R2R-CE and RxR-CE collects).

Collect runs are read from their per-episode files: <collect>/**/probe/*.npz (StreamVLN, CorrectNav; key "logp") or
<collect>/**/decisions/*.jsonl (Uni-NaVid; one call per line with "logp").

    python -m arbitervln.calibrate_alpha --collect runs/streamvln/collect/r2r runs/streamvln/collect/rxr --rho 0.8
"""
import argparse
import glob
import json
import os

os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")
import numpy as np  # noqa: E402


def leads(collect):
    """Top-1 minus top-2 log-likelihood of every call of a collect run, and the number of episodes."""
    out, n = [], 0
    for f in sorted(glob.glob(os.path.join(collect, "**", "probe", "*.npz"), recursive=True)):
        lp = np.load(f)["logp"]
        lp = np.where(np.isfinite(lp), lp, -np.inf)  # padded candidates
        s = np.sort(lp, 1)[:, ::-1]
        out.append(s[:, 0] - s[:, 1])
        n += 1
    if n == 0:
        for f in sorted(glob.glob(os.path.join(collect, "**", "decisions", "*.jsonl"), recursive=True)):
            n += 1
            for line in open(f):
                lp = np.sort(np.array(json.loads(line)["logp"]))[::-1]
                out.append(np.array([lp[0] - lp[1]]))
    assert n, f"no collect files under {collect}"
    return np.concatenate(out), n


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--collect", nargs="+", required=True, help="collect run directories, pooled")
    parser.add_argument("--rho", type=float, nargs="+", default=[0.8])
    args = parser.parse_args()
    parts = []
    for c in args.collect:
        v, n = leads(c)
        print(f"{c}: {n} episodes, {len(v)} calls, median lead {np.median(v):.3f}")
        parts.append(v)
    lead = np.concatenate(parts)
    lead = lead[np.isfinite(lead)]
    for rho in args.rho:
        print(f"rho {rho:.3f}: alpha = {np.quantile(lead, rho) / 2:.4f}")


if __name__ == "__main__":
    main()
