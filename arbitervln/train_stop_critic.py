"""Train the Stop Critic on the caches of one or more critic datasets (CPU is enough).

A sample is a candidate containing STOP at a policy call; its input is the policy state z at the candidate's last action
token (cache/z.npy) and its label whether stopping there succeeds (oracle cost below the failure cost). Episodes whose
goal is unreachable from their first call are dropped. Every scene trains: an MLP (512 hidden units) with AdamW
(lr 1e-3, weight decay 1e-2), batch 512 and binary cross entropy for --epochs epochs; the last epoch is kept.

    python -m arbitervln.train_stop_critic --data runs/streamvln/critic_data/r2r runs/streamvln/critic_data/rxr \
        --layer 24 --out critics/streamvln/stop_critic.pt
"""
import argparse
import os

os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from arbitervln.stop_critic import StopCritic, load_stop_critic  # noqa: E402

STOP, UNREACHABLE = 0, 1000.0


def load_stop_samples(directory):
    cache = os.path.join(directory, "cache")
    m = np.load(os.path.join(cache, "meta.npz"))
    z = np.load(os.path.join(cache, "z.npy"), mmap_mode="r")
    d_now, episode = m["d_now"], m["episode"]
    reachable = np.zeros(len(m["size"]), bool)
    np.logical_or.at(reachable, episode, np.isfinite(d_now))
    stop = (m["actions"] == STOP).any(-1) & np.isfinite(m["cost"]) & reachable[episode][:, None]
    rows, cands = np.nonzero(stop)
    return {"x": np.asarray(z[rows, cands], np.float32), "y": m["cost"][rows, cands] < UNREACHABLE,
            "policy": m["model_index"][rows] == cands, "dropped": int((~reachable).sum())}


def auc(score, label):
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score))
    ranks[order] = np.arange(1, len(score) + 1)
    pos, neg = label.sum(), (~label).sum()
    return float((ranks[label].sum() - pos * (pos + 1) / 2) / max(pos * neg, 1))


def fit(x, y, seed, epochs, hidden=512, batch=512):
    torch.manual_seed(seed)
    critic = StopCritic(x.mean(0), x.std(0).clamp_min(1e-3), hidden)
    opt = torch.optim.AdamW(critic.parameters(), lr=1e-3, weight_decay=1e-2)
    for _ in range(epochs):
        critic.train()
        for idx in torch.randperm(len(x)).split(batch):
            opt.zero_grad()
            F.binary_cross_entropy_with_logits(critic(x[idx]), y[idx]).backward()
            opt.step()
    return critic.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", nargs="+", required=True, help="critic dataset directories (with cache/)")
    parser.add_argument("--layer", type=int, required=True, help="the policy layer z was read from (saved with the critic)")
    parser.add_argument("--out", required=True, help="output .pt file")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    data = [load_stop_samples(d) for d in args.data]
    for name, d in zip(args.data, data):
        print(f"{name}: {len(d['y'])} STOP candidates, {d['y'].mean():.3f} successful, {d['dropped']} unreachable episodes "
              f"dropped, {d['x'].shape[1]}-d", flush=True)
    x = torch.from_numpy(np.concatenate([d["x"] for d in data]))
    y = torch.from_numpy(np.concatenate([d["y"] for d in data]).astype(np.float32))
    critic = fit(x, y, args.seed, args.epochs, args.hidden)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save({"stop": {"layer": args.layer, "hidden": args.hidden,
                         "state_dict": {k: v.cpu() for k, v in critic.state_dict().items()}}}, args.out)
    reloaded, _ = load_stop_critic(args.out)
    with torch.no_grad():
        assert torch.allclose(reloaded(x[:256]), critic(x[:256]))
        for name, d in zip(args.data, data):
            s = np.concatenate([critic(c).numpy() for c in torch.from_numpy(d["x"]).split(8192)])
            print(f"{name}: training-set AUC {auc(s, d['y']):.4f} | at the policy's own STOP {auc(s[d['policy']], d['y'][d['policy']]):.4f}",
                  flush=True)
    print(f"{len(y)} candidates, {int(y.sum())} successful, {args.epochs} epochs; saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
