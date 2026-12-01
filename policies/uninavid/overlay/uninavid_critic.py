"""Uni-NaVid inputs of the Move Critic, built at evaluation time exactly as build_critic_data.py indexes the training calls:
  window  the last 8 calls of the episode, the current one included (its view is sent as "current")
  memory  up to 8 calls spread evenly over the calls before the window (np.linspace(...).round(), np.unique)
  recent  the last 8 executed actions
  views   each call's RGB frame as a JPEG (quality 90, as the collect saved it), through Uni-NaVid's own image processor and
          vision tower (EVA-ViT-G), the 16 x 16 patch tokens 2 x 2 averaged to 8 x 8 -> [64, 1408] (encode_critic_views.py)
  z       layer 16 at each candidate's last action token, the 13 candidates in agent_uninavid_arbiter.CANDIDATES order.
The request itself is encoded by arbitervln.client.
"""
import io

import numpy as np

from arbitervln.client import encode_request, pad_actions

WINDOW, MEMORY, RECENT = 8, 8, 8


def jpeg_roundtrip(rgb, quality=90):
    """The frame as the collect stored it for the critic's training views (JPEG, quality 90)."""
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=quality)
    return np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))


def view_tokens(model, processor, rgb):
    """[H, W, 3] uint8 -> [64, 1408] fp16: Uni-NaVid's image processor and vision tower, the 16 x 16 patch tokens 2 x 2
    averaged to 8 x 8, as encode_critic_views.pooled computes the training views."""
    import torch
    import torch.nn.functional as F
    with torch.inference_mode():
        x = processor.preprocess(np.asarray(rgb)[None], return_tensors="pt")["pixel_values"].half().cuda()
        tokens = model.get_model().get_vision_tower()(x)
        assert tokens.shape[1] == 257, tokens.shape  # CLS + 16 x 16 patches
        grid = tokens[:, 1:].float().reshape(1, 16, 16, -1).permute(0, 3, 1, 2)
        return F.avg_pool2d(grid, 2).flatten(2).transpose(1, 2)[0].half().cpu().numpy()


def memory_window(i):
    """Call indices (within the episode) of the memory and of the window's earlier calls, for call i."""
    first = max(0, i - WINDOW + 1)
    window = list(range(first, i))
    memory = np.unique(np.linspace(0, first - 1, min(MEMORY, first)).round().astype(int)).tolist() if first > 0 else []
    return memory, window


def build_request(instruction, views, executed, candidates, z):
    """views: this episode's per-call views so far, the current call's last ([64, 1408] fp16 each); executed: the actions
    executed so far; candidates: list of action lists; z: [K, 4096] layer-16 states. -> request bytes."""
    memory, window = memory_window(len(views) - 1)
    return encode_request(instruction, [views[m] for m in memory], [views[w] for w in window], views[-1],
                          executed[-RECENT:], pad_actions(candidates), z)
