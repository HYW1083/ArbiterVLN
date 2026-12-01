"""Train the Move Critic on one or more critic datasets (arbitervln/data), with torchrun on one or more GPUs.

Losses: listwise cross entropy over the reachable move candidates of a call between softmax(-cost / tau) of the oracle
costs and of the predicted costs, plus smooth L1 on the costs (move_loss), plus --goal_weight x the cross entropy of the
auxiliary goal-bearing head. STOP candidates are not trained here; the Stop Critic judges them.

Scene folds: test = every 5th scene of the first dataset (offset --fold), dev = every 8th of the rest. The dev pairwise
ranking accuracy picks the checkpoint, and the test rows are scored at the end. --all_scenes trains on every scene,
without dev or test, and keeps the last epoch (the critics used in closed loop). Episodes whose goal is unreachable from
their first call do not train when several datasets are combined.

    torchrun --nproc_per_node 4 -m arbitervln.move_critic.train --out critics/streamvln/move_fold0 \
        --data runs/streamvln/critic_data/r2r runs/streamvln/critic_data/rxr --fold 0 --epochs 3
    torchrun --nproc_per_node 4 -m arbitervln.move_critic.train --out critics/streamvln/move \
        --data runs/streamvln/critic_data/r2r runs/streamvln/critic_data/rxr --all_scenes --epochs 3

--init continues from a trained critic (with --epochs 0 it only evaluates it on the test rows). --no_z feeds zeros in
place of the policy's hidden state z (the "without z" ablation). --save_every / --resume make long runs restartable:
the learning rate is a function of the step and each epoch's order a function of the epoch, so a resumed run continues
with the batches it had left.
"""
import argparse
import json
import math
import os
import time

os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

from arbitervln.move_critic.model import (UNREACHABLE, Calls, MoveCritic, collate, critic_state_dict, folds,  # noqa: E402
                                          goal_target, kinds, load_data, load_language_model, metrics, move_loss)

RESUME = "resume.pt"


class SkipSampler(torch.utils.data.Sampler):
    """A sampler whose epoch can start after its first `skip` positions (--resume inside an epoch). The order is the
    wrapped sampler's (seeded by the epoch); len() stays the full epoch so the step count does not change."""

    def __init__(self, base):
        self.base, self.skip = base, 0

    def set_epoch(self, epoch):
        self.base.set_epoch(epoch)

    def __len__(self):
        return len(self.base)

    def __iter__(self):
        it = iter(self.base)
        for _ in range(self.skip):
            next(it, None)
        return it


def save_resume(path, model, opt, step, epoch, done, best, history, args, world):
    """The whole training state after `done` batches of `epoch` (step `step`), written atomically."""
    state = {"model": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "opt": opt.state_dict(),
             "step": step, "epoch": epoch, "done": done, "best": best, "history": history, "args": vars(args), "world": world}
    torch.save(state, path + ".tmp")
    os.replace(path + ".tmp", path)
    with open(path[:-3] + ".json.tmp", "w") as f:  # resume.json: progress, readable without loading the weights
        json.dump({"step": step, "epoch": epoch, "done": done, "time": time.strftime("%F %T")}, f)
    os.replace(path[:-3] + ".json.tmp", path[:-3] + ".json")


def save_rng(path):
    torch.save({"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state(), "numpy": np.random.get_state()},
               path + ".tmp")
    os.replace(path + ".tmp", path)


def predict(model, data, tok, rows, args, device, rank, world):
    """Costs and goal probabilities on `rows`, the average of the stored candidate order and the reversed one; every
    rank does a slice, rank 0 gets all."""
    model.eval()
    mine = rows[rank::world]
    out = {}
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        for reverse in (False, True):
            loader = torch.utils.data.DataLoader(Calls(data, tok, mine, False, reverse, args.no_z),
                                                 batch_size=args.batch * 2, num_workers=args.workers, collate_fn=collate)
            for batch in loader:
                c, g, _ = model(batch, device)
                g = torch.softmax(g.float(), -1)
                for b, cc, gg in zip(batch, c.cpu().numpy(), g.cpu().numpy()):
                    prev = out.get(b["row"])
                    out[b["row"]] = (cc, gg) if prev is None else tuple((x + y) / 2 for x, y in zip(prev, (cc, gg)))
    gathered = [None] * world
    dist.all_gather_object(gathered, out)
    model.train()
    if rank != 0:
        return None
    merged = {}
    for g in gathered:
        merged.update(g)
    return [np.stack([merged[r][k] for r in rows]) for k in range(2)]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    parser.add_argument("--data", nargs="+", required=True, help="critic dataset directories; the first defines the folds")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--all_scenes", action="store_true", help="train on every scene, no dev or test; keeps the last epoch")
    parser.add_argument("--goal_weight", type=float, default=1.0, help="weight of the auxiliary goal-bearing loss")
    parser.add_argument("--tau", type=float, default=4.0, help="temperature of the listwise target softmax(-cost / tau), in actions")
    parser.add_argument("--no_z", action="store_true", help="zeros in place of the policy's hidden state z (ablation)")
    parser.add_argument("--init", default="", help="start from this critic; with --epochs 0 only evaluate it")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch", type=int, default=8, help="calls per GPU")
    parser.add_argument("--lr_lm", type=float, default=2e-5)
    parser.add_argument("--lr_new", type=float, default=3e-4)
    parser.add_argument("--freeze_steps", type=int, default=200, help="first steps with the language model's lr at 0")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--limit", type=int, default=0, help="smoke test: train / dev / test rows")
    parser.add_argument("--save_every", type=int, default=0, help="write <out>/resume.pt every n steps and at each epoch end")
    parser.add_argument("--resume", action="store_true", help="continue from <out>/resume.pt (same arguments)")
    parser.add_argument("--log_every", type=int, default=50)
    args = parser.parse_args()

    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    os.makedirs(args.out, exist_ok=True)
    start = time.time()

    def say(text):
        if rank == 0:
            line = f"[{(time.time() - start) / 60:6.1f} min] {text}"
            print(line, flush=True)
            with open(os.path.join(args.out, "train.log"), "a") as f:
                f.write(line + "\n")

    data = load_data(args.data)
    tr_m, dev_m, te_m, test_scenes = folds(data["scene"], args.fold)
    if args.all_scenes:
        tr_m, dev_m, te_m, test_scenes = np.ones_like(tr_m), np.zeros_like(dev_m), np.zeros_like(te_m), []
    tr, dev, te = (np.flatnonzero(m) for m in (tr_m, dev_m, te_m))
    if len(args.data) > 1:
        reachable = np.zeros(int(data["episode"].max()) + 1, bool)
        np.logical_or.at(reachable, data["episode"], np.isfinite(data["d_now"]))
        tr = tr[reachable[data["episode"][tr]]]
    if args.limit:
        def head(x, k):  # every dataset in a smoke test
            return np.r_[x[:k // 2], x[-(k - k // 2):]] if len(args.data) > 1 else x[:k]
        tr, dev, te = head(tr, args.limit), head(dev, args.limit // 4), head(te, args.limit // 4)
    tok, lm = load_language_model()
    lm.embed_tokens.weight.requires_grad_(False)
    cost = np.nan_to_num(data["cost"][tr], nan=np.inf)
    kind = kinds(data["actions"][tr])
    cost_mean = float(cost[(kind >= 2) & (cost < UNREACHABLE)].mean())
    shape = {"vis_dim": int(data["frames_small"][0].shape[-1]), "z_dim": int(data["z"][0].shape[-1]),
             "width": int(data["actions"].shape[1])}
    if rank == 0:
        json.dump(shape, open(os.path.join(args.out, "model_config.json"), "w"))
    say(f"model shape {shape}")
    model = MoveCritic(lm, cost_mean, **shape).to(device)
    if args.init:
        model.load_state_dict(critic_state_dict(args.init))
    rpath = os.path.join(args.out, RESUME)
    resumed = torch.load(rpath, map_location="cpu", weights_only=False) if args.resume and os.path.exists(rpath) else None
    if resumed is not None:
        fixed = ("batch", "epochs", "seed", "limit", "all_scenes", "fold", "data")
        diff = {k: (resumed["args"].get(k), getattr(args, k)) for k in fixed if resumed["args"].get(k) != getattr(args, k)}
        if diff or resumed["world"] != world:
            raise SystemExit(f"{rpath} was written by a run with other settings: {diff}, world {resumed['world']} vs {world}")
        model.load_state_dict(resumed["model"])
    ddp = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local], find_unused_parameters=False)
    lm_params = [p for n, p in model.named_parameters() if n.startswith("lm.") and p.requires_grad]
    new_params = [p for n, p in model.named_parameters() if not n.startswith("lm.")]
    opt = torch.optim.AdamW([{"params": lm_params, "lr": args.lr_lm}, {"params": new_params, "lr": args.lr_new}],
                            weight_decay=0.05, betas=(0.9, 0.95))
    sampler = SkipSampler(torch.utils.data.distributed.DistributedSampler(tr, num_replicas=world, rank=rank, shuffle=True, seed=0))
    loader = torch.utils.data.DataLoader(Calls(data, tok, tr, True, no_z=args.no_z), batch_size=args.batch, sampler=sampler,
                                         num_workers=args.workers, collate_fn=collate, persistent_workers=args.workers > 0,
                                         prefetch_factor=4 if args.workers > 0 else None)
    steps = args.epochs * len(loader)
    warm = max(1, min(200, steps // 20))

    def lr_scale(step, group):
        """Group 0 (language model): frozen for freeze_steps, then warm-up and cosine decay; group 1 (new layers):
        warm-up from step 0 and cosine decay."""
        if group == 0 and step < args.freeze_steps:
            return 0.0
        s0 = args.freeze_steps if group == 0 else 0
        if step < s0 + warm:
            return (step - s0 + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - s0 - warm) / max(1, steps - s0 - warm))))

    say(f"fold {args.fold}: train {len(tr)} / dev {len(dev)} / test {len(te)} calls, test scenes {[str(s) for s in test_scenes]} | "
        f"per dataset: train {np.bincount(data['source'][tr])} / dev {np.bincount(data['source'][dev])} / "
        f"test {np.bincount(data['source'][te])} | world {world} x batch {args.batch} | {steps} steps | "
        f"goal weight {args.goal_weight} | tau {args.tau} | no z {args.no_z} | "
        f"trainable LM {sum(p.numel() for p in lm_params) / 1e6:.0f}M, new {sum(p.numel() for p in new_params) / 1e6:.1f}M")
    act_t = torch.as_tensor(kinds(data["actions"]), device=device)
    cost_all = torch.as_tensor(np.nan_to_num(data["cost"], nan=0.0), dtype=torch.float32, device=device)
    finite_all = torch.as_tensor(np.isfinite(data["cost"]), device=device)
    best, history, step, tokens, t_last = -np.inf, [], 0, 0, time.time()
    start_epoch, start_done = 0, 0
    if resumed is not None:
        opt.load_state_dict(resumed["opt"])
        step, start_epoch, start_done = resumed["step"], resumed["epoch"], resumed["done"]
        best, history = resumed["best"], resumed["history"]
        rng = os.path.join(args.out, f"rng_rank{rank}.pt")
        if os.path.exists(rng):
            r = torch.load(rng, weights_only=False)
            torch.set_rng_state(r["torch"])
            torch.cuda.set_rng_state(r["cuda"])
            np.random.set_state(r["numpy"])
        say(f"resumed from {rpath}: step {step}/{steps}, epoch {start_epoch} after {start_done} of its {len(loader)} batches")
        del resumed

    def save_best():
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, os.path.join(args.out, "best.pt"))

    for epoch in range(start_epoch, args.epochs):
        sampler.set_epoch(epoch)
        done = start_done if epoch == start_epoch else 0
        sampler.skip = done * args.batch
        ddp.train()
        for batch in loader:
            for g, group in enumerate(opt.param_groups):
                group["lr"] = (args.lr_lm if g == 0 else args.lr_new) * lr_scale(step, g)
            rows = torch.as_tensor([b["row"] for b in batch], device=device)
            with torch.autocast("cuda", torch.bfloat16):
                c_hat, g_hat, ntok = ddp(batch, device)
            cost_b, kind_b, fin_b = cost_all[rows], act_t[rows], finite_all[rows]
            move = (kind_b >= 2) & (cost_b < UNREACHABLE) & fin_b
            loss_move = move_loss(torch.nan_to_num(c_hat, nan=0.0), cost_b, move, args.tau)
            r = [b["row"] for b in batch]
            tgt, valid = goal_target(data["goal_bin"][r], data["goal_rel"][r, 3], device)
            loss_goal = -(tgt * torch.log_softmax(g_hat.float(), -1)).sum(-1)[valid].mean() if valid.any() else c_hat.new_zeros(())
            loss = loss_move + args.goal_weight * loss_goal
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            done += 1
            tokens += ntok
            if step % args.log_every == 0 or step <= 3:
                el = time.time() - t_last
                say(f"epoch {epoch} step {step}/{steps} | loss move {loss_move.item():.3f} goal {loss_goal.item():.3f} | "
                    f"{tokens * world / max(el, 1e-6):.0f} tok/s | mem {torch.cuda.max_memory_allocated(device) / 1e9:.1f} GB")
                tokens, t_last = 0, time.time()
            if args.save_every and (step % args.save_every == 0 or done == len(loader)):
                save_rng(os.path.join(args.out, f"rng_rank{rank}.pt"))
                if rank == 0:
                    save_resume(rpath, model, opt, step, epoch, done, best, history, args, world)
                dist.barrier()
        if args.all_scenes:
            if rank == 0:
                save_best()
                say(f"epoch {epoch} done, no dev split: saved this epoch")
            dist.barrier()
            continue
        pred = predict(model, data, tok, dev, args, device, rank, world)
        if rank == 0:
            res = {}
            for source in np.unique(data["source"][dev]).tolist():
                m = data["source"][dev] == source
                res[source] = metrics(dev[m], pred[0][m], data, pred[1][m])
                say(f"epoch {epoch} dev, dataset {source}: " + " | ".join(f"{k} {v:.4f}" for k, v in res[source].items()))
            history.append(res)
            score = res[0]["pairwise all"]  # the first dataset picks the checkpoint
            if score > best:
                best = score
                save_best()
        dist.barrier()
    if args.all_scenes:
        if rank == 0:
            json.dump({"args": vars(args), "train_calls": int(len(tr)), "scenes": int(len(np.unique(data["scene"][tr])))},
                      open(os.path.join(args.out, "result.json"), "w"), indent=1)
        dist.barrier()
        dist.destroy_process_group()
        return
    if args.epochs:
        model.load_state_dict(torch.load(os.path.join(args.out, "best.pt"), map_location="cpu"))
    pred = predict(model, data, tok, te, args, device, rank, world)
    if rank == 0:
        c, g = pred
        np.savez(os.path.join(args.out, "predictions.npz"), rows=te, cost=c, goal=g)
        summary = {"args": vars(args), "dev_history": history, "test": {}}
        for source in np.unique(data["source"][te]).tolist():
            m = data["source"][te] == source
            summary["test"][source] = metrics(te[m], c[m], data, g[m])
            say(f"test, dataset {source}: " + " | ".join(f"{k} {v:.4f}" for k, v in summary["test"][source].items()))
        json.dump(summary, open(os.path.join(args.out, "result.json"), "w"), indent=1)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
