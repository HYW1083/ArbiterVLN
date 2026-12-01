"""CorrectNav as ArbiterVLN sees it: the official inference of eval_vln_r2r_6.py, plus what the arbitration needs.

The policy runs unchanged: its own process_images_as_video and correct_inference build every prompt from the frames seen
so far, and the first 4 of the 6 predicted actions are executed. This module adds:
  - the candidates: the policy's 4 actions and a fixed library of 9 move chunks and STOP;
  - their log-likelihoods: log P(the candidate's 4 actions | prompt, "Final Answer:"), by teacher forcing on the KV cache
    of the prompt (KeepPrefix). The policy always writes 6 actions, so a chunk that stops early is scored with the Stops the
    policy would write after it, and all candidates cover the same 4 actions;
  - z: the decoder's hidden state at each candidate's last action token (layer 24 for the critics);
  - the current view for the Move Critic: CorrectNav's own SigLIP tower, pooled like the critic's training views.

Switches (environment):
  FIX_RGB        1 (default): Habitat's RGB frame goes to the model as it is. The official loop applies
                 cv2.COLOR_BGR2RGB to a frame that is already RGB, so the model would see red and blue swapped, while its
                 training videos are true RGB; 0 restores the official input.
  AUTOCAST_FP16  0 (default): the model runs in its own bf16 weights. The official loop wraps generate in fp16 autocast,
                 which recasts every bf16 weight to fp16 on every forward; 1 restores that.
  STOP_AFTER     n > 0 stops generating once the reply holds n complete actions ("Final Answer: a1,a2,..."). Decoding is
                 greedy, so with n = 4 the executed actions are the same and the last two actions are not decoded.
"""
import math
import os
import re

import cv2
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import StoppingCriteria, StoppingCriteriaList

import eval_vln_r2r_6 as official

ACTIONS = {"forward": 1, "turn left": 2, "turn right": 3, "stop": 0}
STOP, FORWARD, LEFT, RIGHT = 0, 1, 2, 3
NAMES = {STOP: "Stop", FORWARD: "Move forward", LEFT: "Turn left", RIGHT: "Turn right"}
CHUNK_LIBRARY = [
    [FORWARD] * 4,
    [LEFT, FORWARD, FORWARD, FORWARD], [RIGHT, FORWARD, FORWARD, FORWARD],
    [LEFT, LEFT, FORWARD, FORWARD], [RIGHT, RIGHT, FORWARD, FORWARD],
    [LEFT, LEFT, LEFT, FORWARD], [RIGHT, RIGHT, RIGHT, FORWARD],
    [LEFT] * 4, [RIGHT] * 4,
    [STOP],
]
REPLY_PREFIX = "Final Answer:"
CONV_TEMPLATE = "qwen_1_5"
GT_STEP = 6  # actions the policy is asked for
VIEW_SIZE = 512  # the Move Critic's views: square, as rendered for its training data

FIX_RGB = os.environ.get("FIX_RGB", "1") == "1"
AUTOCAST_FP16 = os.environ.get("AUTOCAST_FP16", "0") == "1"
PIXEL_DTYPE = torch.float16 if AUTOCAST_FP16 else torch.bfloat16
STOP_AFTER = int(os.environ.get("STOP_AFTER", 0))


class StopAfterActions(StoppingCriteria):
    """Done once the generated text holds n commas, i.e. n complete actions. Generation runs on inputs_embeds, so input_ids
    holds only the generated tokens. Batch size is 1."""

    def __init__(self, tokenizer, n):
        self.tokenizer, self.n = tokenizer, n

    def __call__(self, input_ids, scores, **kwargs):
        done = self.tokenizer.decode(input_ids[0], skip_special_tokens=True).count(",") >= self.n
        return torch.full((input_ids.shape[0],), done, dtype=torch.bool, device=input_ids.device)


class NoAutocast:
    """Stands in for the model inside official.correct_inference and runs its generate with autocast off (bf16 weights as
    they are); with a stopping criterion (STOP_AFTER) it also ends generation there. Other attributes pass through."""

    def __init__(self, inner, stop=None):
        self.inner, self.stop = inner, stop

    def generate(self, *args, **kwargs):
        if self.stop is not None:
            kwargs["stopping_criteria"] = StoppingCriteriaList([self.stop])
        with torch.amp.autocast(device_type="cuda", enabled=False):
            return self.inner.generate(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self.inner, name)


class KeepPrefix:
    """Generates as LlavaQwenForCausalLM.generate does and keeps the KV cache of the prompt, for candidate scoring."""

    def __init__(self, model):
        self.model, self.kv = model, None

    @torch.no_grad()
    def generate(self, inputs, images, modalities, **kwargs):
        model = self.model
        _, position_ids, attention_mask, _, embeds, _ = model.prepare_inputs_labels_for_multimodal(
            inputs, None, None, None, None, images, modalities)
        out = super(type(model), model).generate(position_ids=position_ids, attention_mask=attention_mask, inputs_embeds=embeds,
                                                 return_dict_in_generate=True, use_cache=True, **kwargs)
        kv = out.past_key_values
        kv = kv.to_legacy_cache() if hasattr(kv, "to_legacy_cache") else kv
        self.kv = tuple((k[:, :, :embeds.shape[1]], v[:, :, :embeds.shape[1]]) for k, v in kv)
        return out.sequences


def install_policy(model, tokenizer, keep_prefix):
    """Sets the model the official inference calls: wrapped in KeepPrefix when the candidates are scored, and in
    NoAutocast unless AUTOCAST_FP16=1. Returns the KeepPrefix wrapper (or None)."""
    inner = KeepPrefix(model) if keep_prefix else model
    if AUTOCAST_FP16:
        assert not STOP_AFTER, "STOP_AFTER is wired for the bf16 path only"
        official.model = inner
    else:
        official.model = NoAutocast(inner, StopAfterActions(tokenizer, STOP_AFTER) if STOP_AFTER else None)
    official.device = "cuda"
    return inner if keep_prefix else None


def to_model_frame(obs):
    rgb = obs["rgb"] if FIX_RGB else cv2.cvtColor(obs["rgb"], cv2.COLOR_BGR2RGB)
    return cv2.resize(rgb, (384, 384))


def infer(frames, tokenizer, image_processor, instruction):
    """One policy call on the frames seen so far -> the reply text."""
    video, frame_time, video_time = official.process_images_as_video(frames, original_fps=1, max_frames_num=12, target_fps=1,
                                                                     force_sample=False)
    video = image_processor.preprocess(video, return_tensors="pt")["pixel_values"].cuda().to(PIXEL_DTYPE)
    return official.correct_inference(CONV_TEMPLATE, [video], frame_time, video_time, tokenizer, instruction, GT_STEP)


def parse_chunk(output, act):
    """The actions of a reply that are executed, as the official loop reads them: the first 4, ending at a STOP; a slot
    without an action repeats the previous action (`act`, carried over from earlier calls and episodes, as the official
    loop never resets it). Also returns how many slots had none."""
    parts = output.split(",")
    chunk, no_match = [], 0
    for i in range(4):
        match = re.search(r"\b(forward|turn left|turn right|stop)\b", parts[i], re.IGNORECASE) if i < len(parts) else None
        if match:
            act = ACTIONS[match.group(0).lower()]
        else:
            no_match += 1
        chunk.append(act)
        if act == STOP:
            break
    return chunk, no_match


def candidates_for(model_chunk):
    """The policy's chunk first, then the library chunks that differ from it."""
    return [model_chunk] + [c for c in CHUNK_LIBRARY if c != model_chunk]


def reply_ids(tokenizer, chunk):
    names = [NAMES[a] for a in chunk] + ["Stop"] * (4 - len(chunk))
    return tokenizer(f"{REPLY_PREFIX} " + ",".join(names), add_special_tokens=False).input_ids


@torch.no_grad()
def score_candidates(model, tokenizer, kv, candidates, layers=None):
    """log P(each candidate's 4 actions | prompt, "Final Answer:"). With layers, also each candidate's hidden states at its
    last action token: [candidates, hidden] for one layer, [candidates, layers, hidden] for several (hidden_states index:
    0 = embeddings, 28 = the last layer after the final norm)."""
    seqs = [reply_ids(tokenizer, c) for c in candidates]
    first = len(tokenizer(REPLY_PREFIX, add_special_tokens=False).input_ids)
    by_length = {}
    for i, seq in enumerate(seqs):
        by_length.setdefault(len(seq), []).append(i)
    scores, last_states = [0.0] * len(candidates), [None] * len(candidates)
    for indices in by_length.values():
        past = tuple((k.expand(len(indices), -1, -1, -1).contiguous(), v.expand(len(indices), -1, -1, -1).contiguous())
                     for k, v in kv)
        ids = torch.tensor([seqs[i] for i in indices], device=kv[0][0].device)
        with torch.amp.autocast(device_type="cuda", enabled=AUTOCAST_FP16):  # as the policy's generate
            out = super(type(model), model).forward(input_ids=ids, past_key_values=past, use_cache=True,
                                                    output_hidden_states=layers is not None)
        token_logp = torch.log_softmax(out.logits[:, :-1].float(), dim=-1).gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
        for row, i in enumerate(indices):
            scores[i] = float(token_logp[row, first - 1:].sum())
        if layers is not None:
            hidden = torch.stack([out.hidden_states[layer] for layer in layers], dim=2)  # batch x tokens x layers x hidden
            if len(layers) == 1:
                hidden = hidden[:, :, 0]
            for row, i in enumerate(indices):
                last_states[i] = hidden[row, -1]
    if layers is None:
        return scores, None
    return scores, torch.stack(last_states)


@torch.no_grad()
def critic_views(tower, rgb):
    """Habitat's RGB frame -> the Move Critic's views of it, as its training views were pooled: CorrectNav's SigLIP tokens
    (27 x 27) bilinearly resized to 14 x 14, and that grid 2 x 2-averaged to 7 x 7; [196 / 49, 1152] float16."""
    frame = cv2.resize(rgb, (VIEW_SIZE, VIEW_SIZE), interpolation=cv2.INTER_AREA)
    pixels = tower.image_processor.preprocess(Image.fromarray(frame), return_tensors="pt")["pixel_values"]
    tokens = tower(pixels.to(tower.device, tower.dtype)).float()
    side = math.isqrt(tokens.shape[1])
    g14 = F.interpolate(tokens.transpose(1, 2).reshape(1, -1, side, side), size=[math.ceil(side / 2)] * 2, mode="bilinear")
    g7 = F.avg_pool2d(g14, 2)
    return [g.flatten(2).transpose(1, 2)[0].half().cpu().numpy() for g in (g14, g7)]

