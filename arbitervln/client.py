"""Client side of the Move Critic server (arbitervln/move_critic/server.py).

The critic runs in its own environment (it needs a recent transformers for Qwen3.5) behind a Unix socket; every policy
process sends one request per model call. Each message, in both directions, is an 8-byte little-endian length followed
by an .npz without pickles, so numpy 1.x and 2.x read each other.

Request keys:
  instruction  utf-8 bytes as uint8
  memory       [M, g, V] float16  views of the memory calls (M <= 8)
  window       [W, g, V] float16  views of the window's earlier calls (W <= 7)
  current      [G, V]    float16  the current view (StreamVLN, CorrectNav: 14 x 14 grid; Uni-NaVid: 8 x 8)
  recent       [k]       int8     the last executed actions (k <= 8)
  actions      [K, 4]    int8     the candidate chunks, -1 padded
  z            [K, D]    float16  the policy's hidden state at each candidate's last action token
Reply keys: cost [K] float32, the predicted number of actions until success after each candidate.
Only numpy and the standard library are needed.
"""
import io
import socket
import struct
import time

import numpy as np


def encode_request(instruction, memory, window, current, recent, actions, z):
    """Arrays as described in the module docstring (memory / window may be empty lists) -> request bytes."""
    current = np.asarray(current, np.float16)
    empty = np.zeros((0, 1, current.shape[-1]), np.float16)  # only its length is read
    buf = io.BytesIO()
    np.savez(buf, instruction=np.frombuffer(instruction.encode("utf-8"), np.uint8),
             memory=np.stack(memory).astype(np.float16) if len(memory) else empty,
             window=np.stack(window).astype(np.float16) if len(window) else empty,
             current=current, recent=np.asarray(recent, np.int8), actions=np.asarray(actions, np.int8),
             z=np.asarray(z, np.float16))
    return buf.getvalue()


def pad_actions(candidates):
    """List of action lists -> [K, 4] int8, -1 padded."""
    actions = np.full((len(candidates), 4), -1, np.int8)
    for j, chunk in enumerate(candidates):
        actions[j, :len(chunk)] = chunk
    return actions


def send_msg(conn, payload):
    conn.sendall(struct.pack("<Q", len(payload)) + payload)


def recv_msg(conn):
    """One message, or None if the peer closed the connection."""
    def exactly(n):
        buf = bytearray()
        while len(buf) < n:
            part = conn.recv(min(n - len(buf), 1 << 20))
            if not part:
                return None
            buf += part
        return bytes(buf)
    head = exactly(8)
    return None if head is None else exactly(struct.unpack("<Q", head)[0])


class CriticConnection:
    """One connection to a Move Critic server; it waits for a server that is still loading."""

    def __init__(self, path, wait_s=900):
        self.path, self.wait_s, self.conn = path, wait_s, None

    def _connect(self):
        deadline = time.time() + self.wait_s
        while True:
            try:
                conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                conn.connect(self.path)
                self.conn = conn
                return
            except OSError:
                if time.time() > deadline:
                    raise RuntimeError(f"no Move Critic server on {self.path}")
                time.sleep(5)

    def costs(self, payload):
        """Request bytes -> predicted costs [K] (float64)."""
        if self.conn is None:
            self._connect()
        send_msg(self.conn, payload)
        reply = recv_msg(self.conn)
        if reply is None:
            raise RuntimeError("the Move Critic server closed the connection")
        return np.load(io.BytesIO(reply), allow_pickle=False)["cost"].astype(np.float64)
