"""Move Critic: the language model of Qwen3.5-0.8B (its own vision tower is not used) reads, for one policy call,

  "Instruction: <text>"
  "Memory views:"     up to 8 earlier views the policy keeps as memory, small grid (7 x 7; Uni-NaVid 8 x 8)
  "Recent views:"     the views of the current window, one per call, small grid; the current view last, large grid
                      (14 x 14; Uni-NaVid 8 x 8). Views are the policy's own vision-tower tokens, pooled.
  "Previous actions: ..."  the last 8 executed actions as words
  <state>
and then, for every candidate chunk (the policy's chunk, the library chunks and STOP):
  "Candidate: <action words>" [z, the policy's hidden state at the candidate's last action token] <score>

At each <score> a linear head predicts the candidate's cost, the number of actions until success after executing it.
At <state> an auxiliary head predicts the goal bearing in the agent frame (24 bins; training only).
The candidates share one sequence, so a <score> also sees the candidates before it. Their order is random in
training; at inference the scores of the given order and of the reversed order are averaged.

Training data layout of a critic dataset directory (arbitervln/data):
  cache/meta.npz, cache/z.npy        per call: candidate actions, oracle costs, scene, step, ...; z [calls, K, D]
  index/index.npz, index/instructions.json   memory and window rows, recent actions, goal bearing per call
  views/frames7.npy + views/frames14.npy     (StreamVLN, CorrectNav) or views/frames8.npy (Uni-NaVid)
"""
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

STOP, FORWARD, LEFT, RIGHT = 0, 1, 2, 3
WORDS = {STOP: "stop", FORWARD: "forward", LEFT: "left", RIGHT: "right"}
HUBER_SCALE, UNREACHABLE, BINS = 10.0, 1000.0, 24
GAPS = [(1, 1), (2, 3), (4, 7), (8, np.inf)]
MEMORY, WINDOW_SLOTS, RECENT = 8, 8, 8
DEFAULT_QWEN = "Qwen/Qwen3.5-0.8B"


def qwen_path():
    """The base model: $ARBITERVLN_QWEN (a local snapshot) or the Hugging Face id."""
    return os.environ.get("ARBITERVLN_QWEN", DEFAULT_QWEN)


# ---------- labels and metrics ----------

def folds(scenes, k, n_folds=5, dev_every=8):
    """Scene split: test = every 5th scene (offset k), dev = every 8th of the rest, train = the others."""
    names = sorted(set(scenes))
    test = names[k::n_folds]
    rest = [s for s in names if s not in test]
    dev = rest[::dev_every]
    return np.isin(scenes, [s for s in rest if s not in dev]), np.isin(scenes, dev), np.isin(scenes, test), test


def kinds(actions):
    """Per candidate: 0 padding, 1 STOP, 2 pure turn, 3 contains a forward step."""
    valid = (actions >= 0).any(-1)
    stop = (actions == STOP).any(-1)
    fwd = (actions == FORWARD).any(-1)
    return np.where(~valid, 0, np.where(stop, 1, np.where(fwd, 3, 2)))


def move_loss(c_hat, cost, mask, tau=4.0):
    """Listwise cross entropy between softmax(-cost / tau) and softmax(-c_hat / tau) over the reachable moves of each
    call, plus a smooth L1 term on the costs themselves."""
    target = torch.softmax((-cost / tau).masked_fill(~mask, -1e9), -1)
    log_pred = torch.log_softmax((-c_hat / tau).masked_fill(~mask, -1e9), -1)
    rows = mask.any(-1)
    listwise = -(target * log_pred).sum(-1)[rows].mean()
    huber = F.smooth_l1_loss(((c_hat - cost) / HUBER_SCALE)[mask], torch.zeros_like(cost[mask]), beta=0.5)
    return listwise + huber


def goal_target(bins, dist, device):
    """Soft 24-bin target: 0.7 on the goal bin, 0.15 on each neighbour; calls within 0.5 m of the goal are masked."""
    t = torch.zeros(len(bins), BINS, device=device)
    b = torch.as_tensor(bins, device=device).long()
    ar = torch.arange(len(bins), device=device)
    t[ar, b] += 0.7
    t[ar, (b + 1) % BINS] += 0.15
    t[ar, (b - 1) % BINS] += 0.15
    return t, torch.as_tensor(dist, device=device) > 0.5


def pair_counts(score, cost, move, fwd):
    ds = score[:, :, None] - score[:, None, :]
    dc = cost[:, :, None] - cost[:, None, :]
    upper = np.triu(np.ones(score.shape[1], bool), 1)[None]
    base = move[:, :, None] & move[:, None, :] & (dc != 0) & upper
    ok = np.sign(ds) == np.sign(dc)
    out = {"all": base, "fwd-fwd": base & fwd[:, :, None] & fwd[:, None, :]}
    for lo, hi in GAPS:
        out[f"gap {lo}-{hi:g}"] = base & (np.abs(dc) >= lo) & (np.abs(dc) <= hi)
    return {k: (np.sum(m & ok), np.sum(m)) for k, m in out.items()}


def metrics(rows, c_hat, data, goal_prob=None):
    """Pairwise move ranking accuracy and regret on `rows` (c_hat: [len(rows), K]); goal bearing error if given."""
    a, cost = data["actions"][rows], np.nan_to_num(data["cost"][rows], nan=np.inf)
    kind = kinds(a)
    move = (kind >= 2) & (cost < UNREACHABLE)
    out = {f"pairwise {k}": float(c / max(t, 1))
           for k, (c, t) in pair_counts(c_hat, np.where(move, cost, 0.0), move, kind == 3).items()}
    s = np.where(move, c_hat, np.inf)
    has = move.any(1)
    best = np.where(move, cost, np.inf).min(1)
    out["move regret"] = float((cost[np.arange(len(rows)), s.argmin(1)] - best)[has].mean())
    if goal_prob is not None:
        centers = np.radians(np.arange(BINS) * 360.0 / BINS - 180.0)
        pred = np.degrees(np.arctan2(goal_prob @ np.sin(centers), goal_prob @ np.cos(centers)))
        err = np.abs((pred - data["bearing"][rows] + 180) % 360 - 180)
        far = data["goal_rel"][rows, 3] > 3.0
        out["goal bearing median err (>3 m)"] = float(np.median(err[far]))
    return out


# ---------- data ----------

class Calls(torch.utils.data.Dataset):
    """Policy calls as sequences of pieces: ("text", token ids), ("vis", grid, slot), ("state",), ("z", vector),
    ("score", candidate index)."""

    def __init__(self, data, tokenizer, rows, shuffle_candidates, reverse=False, no_z=False):
        self.d, self.tok, self.rows = data, tokenizer, rows
        self.shuffle, self.reverse, self.no_z = shuffle_candidates, reverse, no_z
        self.ids = {}

    def text(self, s):
        if s not in self.ids:
            self.ids[s] = np.asarray(self.tok(s, add_special_tokens=False).input_ids, np.int64)
        return self.ids[s]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        d, r = self.d, int(self.rows[i])
        pieces = [("text", self.text("Instruction: " + d["instructions"][int(d["episode"][r])].strip() + "\nMemory views:"))]
        for slot, m in enumerate(d["mem"][r]):
            if m >= 0:
                pieces.append(("vis", d["frames_small"][m], slot))
        pieces.append(("text", self.text("\nRecent views:")))
        win = [w for w in d["win"][r] if w >= 0]
        for slot, w in enumerate(win):
            current = slot == len(win) - 1
            pieces.append(("vis", d["frames_large"][w] if current else d["frames_small"][w], 16 if current else 8 + slot))
        recent = [WORDS[int(a)] for a in d["recent"][r] if a >= 0]
        pieces.append(("text", self.text("\nPrevious actions: " + (" ".join(recent) if recent else "none") + "\n")))
        pieces.append(("state",))
        acts = d["actions"][r]
        cands = [j for j in range(acts.shape[0]) if (acts[j] >= 0).any()]
        if self.shuffle:
            cands = list(np.random.permutation(cands))
        elif self.reverse:
            cands = cands[::-1]
        for j in cands:
            words = " ".join(WORDS[int(a)] for a in acts[j] if a >= 0)
            z = np.zeros_like(d["z"][r, j]) if self.no_z else d["z"][r, j]
            pieces += [("text", self.text("\nCandidate: " + words)), ("z", z), ("score", j)]
        return {"row": r, "pieces": pieces}


def collate(batch):
    return batch


class Stacked:
    """Two arrays as one along the first axis, for the row lookups of Calls: x[row] and x[row, j]."""

    def __init__(self, first, second):
        self.first, self.second, self.n = first, second, len(first)

    def __len__(self):
        return self.n + len(self.second)

    def __getitem__(self, key):
        row, *rest = key if isinstance(key, tuple) else (key,)
        array, row = (self.first, row) if row < self.n else (self.second, row - self.n)
        return array[(row, *rest)]


def load_source(directory):
    """One critic dataset directory (see the module docstring)."""
    cache, index, views = (os.path.join(directory, p) for p in ("cache", "index", "views"))
    meta = np.load(os.path.join(cache, "meta.npz"))
    idx = np.load(os.path.join(index, "index.npz"))
    data = {k: meta[k] for k in ("actions", "cost", "scene", "step", "d_now")}
    data.update({k: idx[k] for k in ("mem", "win", "recent", "goal_rel", "bearing", "goal_bin", "episode")})
    data["instructions"] = json.load(open(os.path.join(index, "instructions.json")))
    data["z"] = np.load(os.path.join(cache, "z.npy"), mmap_mode="r")
    f7, f8, f14 = (os.path.join(views, f"frames{g}.npy") for g in (7, 8, 14))
    if os.path.exists(f7):  # StreamVLN, CorrectNav: 7x7 views, the current one at 14x14
        data["frames_small"] = np.load(f7, mmap_mode="r")
        data["frames_large"] = np.load(f14, mmap_mode="r") if os.path.exists(f14) else data["frames_small"]
    else:  # Uni-NaVid: every view at 8x8
        data["frames_small"] = data["frames_large"] = np.load(f8, mmap_mode="r")
    data["source"] = np.zeros(len(data["step"]), np.int8)
    return data


def load_data(directories):
    """Several critic datasets as one. The scene folds are defined on the first one's scenes, so every other dataset
    must use a subset of them (RxR-CE scenes are R2R-CE scenes)."""
    data = load_source(directories[0])
    for s, directory in enumerate(directories[1:]):
        other = load_source(directory)
        assert set(other["scene"].tolist()) <= set(data["scene"].tolist()), "the folds are defined on the first dataset's scenes"
        n, episodes = len(data["step"]), len(data["instructions"])
        other["mem"] = np.where(other["mem"] >= 0, other["mem"] + n, -1)
        other["win"] = np.where(other["win"] >= 0, other["win"] + n, -1)
        other["episode"] = other["episode"] + episodes
        other["source"] = other["source"] + s + 1
        for key in list(data):
            if key in ("z", "frames_large", "frames_small"):
                data[key] = Stacked(data[key], other[key])
            elif key == "instructions":
                data[key] = data[key] + other[key]
            else:
                data[key] = np.concatenate([data[key], other[key]])
    return data


# ---------- model ----------

class MoveCritic(nn.Module):
    def __init__(self, lm, cost_mean, vis_dim=1152, z_dim=3584, width=11):
        super().__init__()
        self.lm, self.width = lm, width
        d = lm.config.hidden_size
        emb_rms = float(lm.embed_tokens.weight.detach().float().pow(2).mean().sqrt())
        self.vis = nn.Sequential(nn.LayerNorm(vis_dim), nn.Linear(vis_dim, d), nn.GELU(), nn.Linear(d, d))
        self.z = nn.Sequential(nn.LayerNorm(z_dim), nn.Linear(z_dim, d), nn.GELU(), nn.Linear(d, d))
        self.vis_gain = nn.Parameter(torch.tensor(emb_rms))
        self.z_gain = nn.Parameter(torch.tensor(emb_rms))
        self.slot = nn.Parameter(0.02 * emb_rms * torch.randn(17, d))  # memory 0-7, window 8-15, current view 16
        self.state_tok = nn.Parameter(emb_rms * torch.randn(d))
        self.score_tok = nn.Parameter(emb_rms * torch.randn(d))
        self.cost_head, self.goal_head = nn.Linear(d, 1), nn.Linear(d, BINS)
        self.register_buffer("cost_offset", torch.tensor(float(cost_mean)))

    @staticmethod
    def _rms(x, gain):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * gain

    def _embed(self, batch, device):
        """Every call's pieces, embedded and in order: [[(kind, tensor [n, d], last field of the piece), ...] per call]."""
        texts, vis, zs = [], [], []
        for b in batch:
            for p in b["pieces"]:
                if p[0] == "text":
                    texts.append(p[1])
                elif p[0] == "vis":
                    vis.append(p[1])
                elif p[0] == "z":
                    zs.append(p[1])
        t_emb = self.lm.embed_tokens(torch.from_numpy(np.concatenate(texts)).to(device))
        v_emb = self._rms(self.vis(torch.from_numpy(np.concatenate(vis).astype(np.float32)).to(device)), self.vis_gain)
        z_emb = self._rms(self.z(torch.from_numpy(np.stack(zs).astype(np.float32)).to(device)), self.z_gain)
        ti = vi = zi = 0
        calls = []
        for b in batch:
            row = []
            for p in b["pieces"]:
                if p[0] == "text":
                    e = t_emb[ti:ti + len(p[1])]
                    ti += len(p[1])
                elif p[0] == "vis":
                    e = v_emb[vi:vi + len(p[1])] + self.slot[p[2]]
                    vi += len(p[1])
                elif p[0] == "z":
                    e = z_emb[zi:zi + 1]
                    zi += 1
                elif p[0] == "state":
                    e = self.state_tok[None]
                else:
                    e = self.score_tok[None]
                row.append((p[0], e.to(t_emb.dtype), p[-1]))
            calls.append(row)
        return calls

    def forward(self, batch, device):
        """-> cost [B, width] (NaN where a candidate is absent), goal-bearing logits [B, BINS], token count."""
        seqs, state_pos, score_pos = [], [], []
        for bi, row in enumerate(self._embed(batch, device)):
            t = 0
            for kind, e, last in row:
                if kind == "state":
                    state_pos.append((bi, t))
                elif kind == "score":
                    score_pos.append((bi, t, last))
                t += len(e)
            seqs.append(torch.cat([e for _, e, _ in row]))
        T = max(len(s) for s in seqs)
        x = torch.zeros(len(seqs), T, seqs[0].shape[-1], device=device, dtype=seqs[0].dtype)
        for bi, s in enumerate(seqs):  # right padding: causal layers never let padding reach earlier positions
            x[bi, :len(s)] = s
        hidden = self.lm(inputs_embeds=x, use_cache=False).last_hidden_state.float()
        sb = torch.tensor([p[0] for p in state_pos], device=device)
        sp = torch.tensor([p[1] for p in state_pos], device=device)
        cb = torch.tensor([p[0] for p in score_pos], device=device)
        ct = torch.tensor([p[1] for p in score_pos], device=device)
        cj = torch.tensor([int(p[2]) for p in score_pos], device=device)
        cost = torch.full((len(batch), self.width), float("nan"), device=device)
        cost = cost.index_put((cb, cj), self.cost_offset + HUBER_SCALE * self.cost_head(hidden[cb, ct]).squeeze(-1))
        return cost, self.goal_head(hidden[sb, sp]), sum(len(s) for s in seqs)


def load_language_model(dtype=torch.float32):
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
    path = qwen_path()
    tok = AutoTokenizer.from_pretrained(path)
    lm = Qwen3_5ForConditionalGeneration.from_pretrained(path, dtype=dtype).model.language_model
    return tok, lm


def critic_state_dict(path):
    """A saved critic's weights; checkpoints of the original experiments are mapped to the names used here."""
    state = torch.load(path, map_location="cpu")
    out = {}
    for k, v in state.items():
        if k.startswith("stop_head."):  # an untrained output of the original code (STOP is judged by the Stop Critic)
            continue
        k = "z." + k[len("h24."):] if k.startswith("h24.") else "z_gain" if k == "h24_gain" else k
        out[k] = v
    return out


def load_critic(ckpt, device):
    """-> (tokenizer, MoveCritic in eval mode, model config) for inference. model_config.json next to the weights gives
    the view width, the width of z and the candidates per call; without it, StreamVLN's shape is assumed."""
    tok, lm = load_language_model()
    path = os.path.join(os.path.dirname(os.path.abspath(ckpt)), "model_config.json")
    config = json.load(open(path)) if os.path.exists(path) else {}
    shape = {"vis_dim": config.get("vis_dim", 1152), "z_dim": config.get("z_dim", config.get("h_dim", 3584)),
             "width": config.get("width", 11)}
    model = MoveCritic(lm, 0.0, **shape)
    model.load_state_dict(critic_state_dict(ckpt))
    return tok, model.to(device).eval(), shape
