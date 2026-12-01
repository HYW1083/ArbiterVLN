"""Serves a trained Move Critic to closed-loop evaluation processes over a Unix socket (protocol: arbitervln/client.py).

The critic needs transformers >= 5 (Qwen3.5), which the policies' environments do not have, so it runs in its own
environment; one server per GPU serves all evaluation processes on that GPU, one request at a time. Each request is
scored with the candidates in the given order and in reversed order, and the two costs are averaged, as in training
evaluation (arbitervln/move_critic/train.py, predict).

    CUDA_VISIBLE_DEVICES=0 python -m arbitervln.move_critic.server --ckpt critics/streamvln/move/best.pt \
        --socket /tmp/arbitervln_critic_gpu0.sock
"""
import argparse
import io
import os
import socket
import threading
import time

os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")
import numpy as np  # noqa: E402
import torch  # noqa: E402

from arbitervln.client import recv_msg, send_msg  # noqa: E402
from arbitervln.move_critic.model import MEMORY, RECENT, WINDOW_SLOTS, Calls, load_critic  # noqa: E402


def one_call(req, width):
    """The request as a one-row dataset in the layout Calls reads, so the input sequence is built by the training code."""
    memory, window, current = req["memory"], req["window"], req["current"]
    m, w = len(memory), len(window) + 1
    assert m <= MEMORY and w <= WINDOW_SLOTS, (m, w)
    k = len(req["actions"])
    assert k <= width, (k, width)
    actions = np.full((1, width, 4), -1, np.int8)
    actions[0, :k] = req["actions"]
    z = np.zeros((1, width, req["z"].shape[1]), np.float16)
    z[0, :k] = req["z"]
    recent = np.full((1, RECENT), -1, np.int8)
    if len(req["recent"]):
        recent[0, RECENT - len(req["recent"]):] = req["recent"][-RECENT:]
    return {
        "instructions": [bytes(req["instruction"]).decode("utf-8")], "episode": np.zeros(1, np.int64),
        "mem": np.asarray([list(range(m)) + [-1] * (MEMORY - m)]),
        "win": np.asarray([list(range(m, m + w)) + [-1] * (WINDOW_SLOTS - w)]),
        "recent": recent, "actions": actions, "z": z,
        "frames_small": list(memory) + list(window) + [None],  # the current view is only read at the large grid
        "frames_large": {m + w - 1: current},
    }, k


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt", required=True, help="best.pt; model_config.json must sit next to it")
    parser.add_argument("--socket", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--no_z", action="store_true", help="the critic was trained with --no_z")
    args = parser.parse_args()
    assert len(os.fsencode(args.socket)) < 108, f"socket path too long for AF_UNIX (max 107 bytes): {args.socket}"
    device = torch.device(args.device)
    tok, model, shape = load_critic(args.ckpt, device)
    lock = threading.Lock()
    stats = {"calls": 0, "seconds": 0.0}

    @torch.no_grad()
    def costs(req):
        data, k = one_call(req, shape["width"])
        rows = np.zeros(1, np.int64)
        batch = [Calls(data, tok, rows, False, reverse, args.no_z)[0] for reverse in (False, True)]
        with torch.autocast("cuda", torch.bfloat16):
            cost, _, _ = model(batch, device)
        return cost.mean(0)[:k].float().cpu().numpy()

    def handle(conn):
        with conn:
            while True:
                msg = recv_msg(conn)
                if msg is None:
                    return
                req = np.load(io.BytesIO(msg), allow_pickle=False)
                with lock:
                    start = time.time()
                    cost = costs(req)
                    torch.cuda.synchronize(device)
                    stats["calls"] += 1
                    stats["seconds"] += time.time() - start
                    if stats["calls"] % 500 == 0:
                        print(f"{time.strftime('%H:%M:%S')} {stats['calls']} calls, "
                              f"{1000 * stats['seconds'] / stats['calls']:.0f} ms per call", flush=True)
                out = io.BytesIO()
                np.savez(out, cost=cost.astype(np.float32))
                send_msg(conn, out.getvalue())

    if os.path.exists(args.socket):
        os.remove(args.socket)
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(args.socket)
    os.chmod(args.socket, 0o600)
    server.listen(16)
    print(f"Move Critic {args.ckpt} on {device}, shape {shape}, listening on {args.socket}", flush=True)
    while True:
        conn, _ = server.accept()
        threading.Thread(target=handle, args=(conn,), daemon=True).start()


if __name__ == "__main__":
    main()
