"""ArbiterVLN for StreamVLN on VLN-CE (R2R-CE, RxR-CE).

Runs StreamVLN's own evaluation (streamvln_eval.py, through sharded_eval.py) and intercepts every model call
(StreamVLNForCausalLM.generate):
  1. Candidates: the policy's own chunk, a fixed library of nine 4-action move chunks, and STOP.
  2. Prior: the policy's log-likelihood of each candidate, by teacher forcing the candidate's reply tokens on the KV cache
     of this call's prompt.
  3. Costs, by ARBITER_MODE:
       none     the policy's chunk is executed (baseline); costs are only logged
       critic   ArbiterVLN: the Move Critic (a server, arbitervln/move_critic/server.py, on MOVE_CRITIC_SOCKET) predicts
                the cost of every move candidate; the Stop Critic (STOP_CRITIC) gives P(success) of every STOP candidate
       oracle   the upper bound: the costs come from the simulator (privileged): each candidate is rolled out on the
                navigation mesh, cost = chunk length + heading-aware steps to the success radius; a STOP outside 3 m
                costs 1000
       collect  training data for the critics: the policy's chunk is executed, except that with probability
                ARBITER_EXPLORE a random library move chunk is (seeded by scene, episode and step), so off-path states are
                visited too; every call stores the policy states (layers ARBITER_LAYERS) at each candidate's last action
                token with the candidates' log-likelihoods and oracle costs in <output>/probe/<scene>_<episode>.npz
     The oracle costs are computed in every mode for the logs; outside oracle and collect mode they never reach the
     decision.
  4. Decision (critic, oracle): the bounded two-stage rule of arbitervln.rule with ARBITER_ALPHA, ARBITER_TAU. When the
     chosen candidate differs from the policy's chunk, the KV cache is rebuilt from the prompt so the policy's history
     holds the executed chunk, exactly as if it had generated it.

Options: ARBITER_STOP=initiation (default; the critics may start a STOP) or veto (they may only confirm or reject a STOP
the policy proposes); ARBITER_ONLY=move or stop (ablation: only one half of the rule; see arbitervln.rule.arbitrate);
ARBITER_FUSION=linear with ARBITER_LAMBDA (unbounded baseline: lambda * A instead of alpha * tanh(A / tau)).
Each episode's actions, poses and per-call decisions go to <output>/trajectories_shard<i>.jsonl.
"""
import math
import os
import zlib

import habitat_sim
import numpy as np
import quaternion
import torch
import torch.nn.functional as F
from PIL import Image

import sharded_eval
import streamvln_eval
from model.stream_video_vln import StreamVLNForCausalLM

from arbitervln.client import CriticConnection, encode_request, pad_actions
from arbitervln.rule import FAILURE_COST, arbitrate, stop_gated_costs
from arbitervln.stop_critic import load_stop_critic, stop_probabilities

MODE = os.environ.get("ARBITER_MODE", "none")
assert MODE in ("none", "critic", "oracle", "collect"), MODE
ALPHA = float(os.environ.get("ARBITER_ALPHA", "nan"))
TAU = float(os.environ.get("ARBITER_TAU", 4.0))  # actions; one 4-action chunk
STOP_MODE = os.environ.get("ARBITER_STOP", "initiation")
assert STOP_MODE in ("initiation", "veto"), STOP_MODE
ONLY = os.environ.get("ARBITER_ONLY", "")
assert ONLY in ("", "move", "stop"), ONLY
FUSION = os.environ.get("ARBITER_FUSION", "tanh")
assert FUSION in ("tanh", "linear"), FUSION
LAMBDA = float(os.environ.get("ARBITER_LAMBDA", "nan"))
assert MODE not in ("critic", "oracle") or (ALPHA == ALPHA if FUSION == "tanh" else LAMBDA == LAMBDA), \
    "set ARBITER_ALPHA (or ARBITER_LAMBDA with ARBITER_FUSION=linear)"
EXPLORE = float(os.environ.get("ARBITER_EXPLORE", 0.0))
# Decoder layers whose states are read (0 = token embeddings, 28 = last layer); z is layer 24.
LAYERS = [int(x) for x in os.environ.get("ARBITER_LAYERS", "24").split(",")]
Z_LAYER = 24
assert Z_LAYER in LAYERS, "ARBITER_LAYERS must include layer 24"
# one server per GPU: "{gpu}" is replaced by CUDA_VISIBLE_DEVICES
MOVE_CRITIC_SOCKET = os.environ.get("MOVE_CRITIC_SOCKET", "").replace("{gpu}", os.environ.get("CUDA_VISIBLE_DEVICES", ""))
STOP_CRITIC = os.environ.get("STOP_CRITIC", "")
assert MODE != "critic" or (MOVE_CRITIC_SOCKET and STOP_CRITIC), "critic mode needs MOVE_CRITIC_SOCKET and STOP_CRITIC"

STOP, FORWARD, LEFT, RIGHT = 0, 1, 2, 3
ACTION_TOKENS = {STOP: 50669, FORWARD: 76286, LEFT: 71858, RIGHT: 51018}  # STOP ↑ ← → in the Qwen2 vocabulary
TOKEN_ACTIONS = {token: action for action, token in ACTION_TOKENS.items()}
REPLY_PREFIX = [151644, 77091, 198]  # "<|im_start|>assistant\n", which StreamVLN generates before its actions
REPLY_END = 151645                   # "<|im_end|>"
CHUNK_LIBRARY = [
    [FORWARD] * 4,
    [LEFT, FORWARD, FORWARD, FORWARD], [RIGHT, FORWARD, FORWARD, FORWARD],
    [LEFT, LEFT, FORWARD, FORWARD], [RIGHT, RIGHT, FORWARD, FORWARD],
    [LEFT, LEFT, LEFT, FORWARD], [RIGHT, RIGHT, RIGHT, FORWARD],
    [LEFT] * 4, [RIGHT] * 4,
    [STOP],
]
FORWARD_STEP, TURN_DEG, SUCCESS_DISTANCE = 0.25, 15.0, 3.0
# The Move Critic's inputs: StreamVLN restarts its dialogue every 32 steps and keeps 8 memory frames.
CRITIC_WINDOW, CRITIC_MEMORY, CRITIC_RECENT = 32, 8, 8

_original_generate = StreamVLNForCausalLM.generate


# ---------- oracle costs (simulator, for the logs, the oracle mode and the collect labels) ----------

def _heading(rotation):
    forward = quaternion.rotate_vectors(rotation, np.array([0.0, 0.0, -1.0]))
    return math.atan2(-forward[0], -forward[2])


def _shortest_path(sim, start, goal):
    path = habitat_sim.ShortestPath()
    path.requested_start = np.asarray(start, dtype=np.float32)
    path.requested_end = np.asarray(goal, dtype=np.float32)
    found = sim.pathfinder.find_path(path)
    return (path.geodesic_distance, path.points) if found else (math.inf, [])


def _steps_to_success(sim, position, rotation, goal):
    """Forward steps to get 0.5 m inside the success radius, plus the turns to face the path, plus STOP."""
    distance, points = _shortest_path(sim, position, goal)
    if not math.isfinite(distance):
        return FAILURE_COST
    remaining = max(distance - (SUCCESS_DISTANCE - 0.5), 0.0)
    if remaining == 0.0:
        return 1.0
    waypoint = next((p for p in points if np.linalg.norm(np.asarray(p) - position) > 0.1), goal)
    direction = np.asarray(waypoint) - position
    target = math.atan2(-direction[0], -direction[2])
    turn = abs((target - _heading(rotation) + math.pi) % (2 * math.pi) - math.pi)
    return math.ceil(remaining / FORWARD_STEP) + round(math.degrees(turn) / TURN_DEG) + 1.0


def rollout(sim, chunk):
    """End pose of a chunk on the navigation mesh, as habitat's actions would give it (forward steps slide along walls)."""
    state = sim.get_agent_state()
    position, rotation = np.asarray(state.position, dtype=np.float32), state.rotation
    for action in chunk:
        if action == FORWARD:
            forward = quaternion.rotate_vectors(rotation, np.array([0.0, 0.0, -1.0]))
            position = np.asarray(sim.pathfinder.try_step(position, position + FORWARD_STEP * forward), dtype=np.float32)
        elif action in (LEFT, RIGHT):
            angle = math.radians(TURN_DEG) * (1 if action == LEFT else -1)
            rotation = rotation * quaternion.from_rotation_vector([0.0, angle, 0.0])
    return position, rotation


def oracle_cost(env, chunk):
    """Actions until the episode would succeed after executing chunk; STOP ends the episode where it is issued."""
    sim, goal = env.sim, np.asarray(env.current_episode.goals[0].position, dtype=np.float32)
    if STOP in chunk:
        moves = chunk[: chunk.index(STOP)]
        position, _ = rollout(sim, moves)
        distance, _ = _shortest_path(sim, position, goal)
        return (float(len(moves)) if distance < SUCCESS_DISTANCE else FAILURE_COST), position
    position, rotation = rollout(sim, chunk)
    return len(chunk) + _steps_to_success(sim, position, rotation, goal), position


# ---------- the policy's log-likelihoods and states ----------

def _to_legacy(kv):
    """Tuple of per-layer (key, value). generate sizes its cache from a 32-layer sub-config while the LLM has 28 layers,
    so the trailing entries are empty lists; drop them."""
    kv = kv.to_legacy_cache() if hasattr(kv, "to_legacy_cache") else kv
    return tuple((k, v) for k, v in kv if torch.is_tensor(k))


def _forward_tokens(model, prefix_kv, token_seqs, hidden=False):
    """Run token_seqs (same length) after the prompt KV; returns logits, the extended KV and, with hidden=True, the
    hidden states of every layer."""
    batch = len(token_seqs)
    kv = tuple((k.expand(batch, -1, -1, -1).contiguous(), v.expand(batch, -1, -1, -1).contiguous())
               for k, v in prefix_kv)
    ids = torch.tensor(token_seqs, device=prefix_kv[0][0].device)
    out = model(input_ids=ids, past_key_values=kv, use_cache=True, output_hidden_states=hidden)
    return out.logits, _to_legacy(out.past_key_values), out.hidden_states


def score_candidates(model, prefix_kv, candidates, features=False):
    """log P(reply tokens of each candidate | prompt), summed over its action tokens and <|im_end|>. With features=True
    also the LAYERS hidden states at the decision point (layers x hidden) and at each candidate's last action token
    (candidates x layers x hidden)."""
    scores = [0.0] * len(candidates)
    last_states = [None] * len(candidates)
    decision_state = None
    by_length = {}
    for i, chunk in enumerate(candidates):
        by_length.setdefault(len(chunk), []).append(i)
    for indices in by_length.values():
        seqs = [REPLY_PREFIX + [ACTION_TOKENS[a] for a in candidates[i]] + [REPLY_END] for i in indices]
        logits, _, hidden = _forward_tokens(model, prefix_kv, [s[:-1] for s in seqs], hidden=features)
        logp = torch.log_softmax(logits.float(), dim=-1)
        targets = torch.tensor([s[1:] for s in seqs], device=logp.device)
        token_logp = logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        for row, i in enumerate(indices):
            scores[i] = float(token_logp[row, len(REPLY_PREFIX) - 1:].sum())
        if features:
            layers = torch.stack([hidden[layer] for layer in LAYERS], dim=1)  # batch, layers, tokens, hidden
            decision_state = layers[0, :, len(REPLY_PREFIX) - 1]
            for row, i in enumerate(indices):
                last_states[i] = layers[row, :, -1]
    if not features:
        return scores
    return scores, decision_state, torch.stack(last_states)


# ---------- critics ----------

def render_at(sim, position, rotation):
    """RGB [480, 640, 3] at a pose; the agent is put back where it was, so the episode is untouched."""
    agent = sim.get_agent(0)
    saved = agent.get_state()
    state = habitat_sim.AgentState()
    state.position, state.rotation = np.asarray(position, dtype=np.float32), rotation
    agent.set_state(state, reset_sensors=False, infer_sensor_states=True)
    rgb = sim.get_sensor_observations()["rgb"][..., :3].copy()
    agent.set_state(saved, reset_sensors=False, infer_sensor_states=True)
    return rgb


def critic_views(tower, frame):
    """[480, 640, 3] uint8 -> the policy's SigLIP tokens bilinearly resized to 14 x 14 (StreamVLN's get_2dPool) and that
    grid 2 x 2-averaged to 7 x 7, [196 / 49, 1152] float16, as scripts/render_critic_views.py computes them for training."""
    pixels = tower.image_processor.preprocess(Image.fromarray(frame), return_tensors="pt")["pixel_values"]
    tokens = tower(pixels.to(tower.device, torch.bfloat16)).float()
    side = math.isqrt(tokens.shape[1])
    g14 = F.interpolate(tokens.transpose(1, 2).reshape(1, -1, side, side), size=[math.ceil(side / 2)] * 2, mode="bilinear")
    g7 = F.avg_pool2d(g14, 2)
    return [g.flatten(2).transpose(1, 2)[0].half().cpu().numpy() for g in (g14, g7)]


_critic = {"conn": None, "stop": None, "episode": None, "views": {}}  # this episode's 7 x 7 views by step


def critic_costs(model, env, log, candidates, last_states, step):
    """Costs from the two critics: the Move Critic reads the instruction, StreamVLN's memory and window views, the
    current view, the recent actions and each candidate's words and z; the Stop Critic reads z of each STOP candidate.
    Views are rendered at the agent's pose from the policy's camera; no privileged state is read."""
    c = _critic
    if c["conn"] is None:
        c["conn"] = CriticConnection(MOVE_CRITIC_SOCKET)
        c["stop"] = load_stop_critic(STOP_CRITIC, last_states.device)
    episode = (log["scene_id"], log["episode_id"])
    if c["episode"] != episode:
        c["episode"], c["views"] = episode, {}
    views = c["views"]
    sim = env.sim
    state = sim.get_agent_state()
    now14, now7 = critic_views(model.get_vision_tower(), render_at(sim, state.position, state.rotation))
    views[step] = now7
    start = CRITIC_WINDOW * (step // CRITIC_WINDOW)

    def at(t):  # calls are 4 steps apart; if a chunk was cut short, the latest call before t
        return views[t] if t in views else views[max(u for u in views if u <= t)]
    memory = [at(t) for t in range(0, start, start // CRITIC_MEMORY)] if start > 0 else []
    window = [views[u] for u in sorted(views) if start <= u < step][-(CRITIC_WINDOW // 4 - 1):]
    z = last_states[:, LAYERS.index(Z_LAYER)]
    request = encode_request(env.current_episode.instruction.instruction_text, memory, window, now14,
                             log["actions"][max(0, step - CRITIC_RECENT):step], pad_actions(candidates), z.half().cpu().numpy())
    move_costs = c["conn"].costs(request)
    stop_critic, layer = c["stop"]
    p_stop = stop_probabilities(stop_critic, last_states[:, LAYERS.index(layer)])
    return stop_gated_costs(candidates, move_costs.tolist(), p_stop), p_stop


# ---------- collect ----------

def explore_choice(env, candidates, policy_index, step):
    """collect mode: with probability EXPLORE a random library move chunk other than the policy's."""
    if policy_index is None:  # an empty reply is never overridden
        return None
    episode = env.current_episode
    rng = np.random.default_rng(zlib.crc32(f"explore|{episode.scene_id}|{episode.episode_id}|{step}".encode()))
    moves = [i for i, c in enumerate(candidates) if STOP not in c and i != policy_index]
    return int(rng.choice(moves)) if moves and rng.random() < EXPLORE else policy_index


_records = []  # collect mode: one entry per model call of the current episode
_original_flush = sharded_eval.TrajectoryRecordingEnv._flush


def collect_record(env, candidates, logp, costs, end_positions, chosen, policy_index, step, decision_state, last_states):
    sim, goal = env.sim, np.asarray(env.current_episode.goals[0].position, dtype=np.float32)
    return {
        "decision_state": decision_state.half().cpu().numpy(),
        "last_states": last_states.half().cpu().numpy(),
        "candidates": candidates, "logp": logp, "cost": costs,
        "d_now": _shortest_path(sim, sim.get_agent_state().position, goal)[0],
        "d_after": [_shortest_path(sim, p, goal)[0] for p in end_positions],
        "executed": -1 if chosen is None else chosen, "model_index": -1 if policy_index is None else policy_index,
        "explore": chosen != policy_index, "step": step,
    }


def write_collect_file(directory, log, records):
    """One .npz per episode, padded to len(CHUNK_LIBRARY) + 1 candidates per call: decision_state [calls, layers, hidden]
    and last_states [calls, candidates, layers, hidden] (float16), actions [calls, candidates, 4] (-1 padded),
    logp / cost / d_after [calls, candidates] (nan padded), d_now, executed, model_index, explore, step [calls],
    layers [layers]."""
    os.makedirs(directory, exist_ok=True)
    calls, width = len(records), len(CHUNK_LIBRARY) + 1
    arrays = {
        "decision_state": np.stack([r["decision_state"] for r in records]),
        "last_states": np.zeros((calls, width) + records[0]["last_states"].shape[1:], np.float16),
        "actions": np.full((calls, width, 4), -1, np.int8),
        "layers": np.asarray(LAYERS),
    }
    for key in ("logp", "cost", "d_after"):
        arrays[key] = np.full((calls, width), np.nan, np.float32)
    for i, r in enumerate(records):
        n = len(r["candidates"])
        arrays["last_states"][i, :n] = r["last_states"]
        for j, chunk in enumerate(r["candidates"]):
            arrays["actions"][i, j, :len(chunk)] = chunk
        for key in ("logp", "cost", "d_after"):
            arrays[key][i, :n] = r[key]
    for key, dtype in (("d_now", np.float32), ("executed", np.int16), ("model_index", np.int16),
                       ("explore", bool), ("step", np.int16)):
        arrays[key] = np.asarray([r[key] for r in records], dtype)
    np.savez(os.path.join(directory, f"{log['scene_id']}_{log['episode_id']}.npz"), **arrays)


def flush_with_collect_file(self):
    """Writes the finished episode's collect records next to its trajectory log."""
    if _records and self._episode is not None:
        write_collect_file(os.path.join(os.path.dirname(self._log_path), "probe"), self._log, _records)
    _records.clear()
    _original_flush(self)


# ---------- the intercepted model call ----------

@torch.no_grad()
def generate_with_arbiter(self, *args, **kwargs):
    env_id = kwargs.get("env_id")
    outputs = _original_generate(self, *args, **kwargs)
    recorder = sharded_eval.active_env
    log = recorder._log if recorder is not None else None
    if log is None:
        return outputs

    generated = outputs.sequences[0].tolist()
    policy_chunk = [TOKEN_ACTIONS[t] for t in generated if t in TOKEN_ACTIONS]
    prefix_len = self.cache[env_id]["inputs_embeds"].shape[1]
    kv = _to_legacy(outputs.past_key_values)
    prefix_kv = tuple((k[:, :, :prefix_len], v[:, :, :prefix_len]) for k, v in kv)

    candidates = [policy_chunk] if policy_chunk else []
    candidates += [c for c in CHUNK_LIBRARY if c != policy_chunk]
    if MODE in ("collect", "critic"):
        logp, decision_state, last_states = score_candidates(self, prefix_kv, candidates, features=True)
    else:
        logp = score_candidates(self, prefix_kv, candidates)
    costs, end_positions = zip(*(oracle_cost(recorder._env, c) for c in candidates))
    step = len(log["actions"])
    policy_index = 0 if policy_chunk else None
    is_stop = [STOP in c for c in candidates]
    p_stop = None
    if MODE == "critic":
        judged, p_stop = critic_costs(self, recorder._env, log, candidates, last_states, step)
    else:
        judged = costs
    if MODE in ("critic", "oracle"):
        chosen = arbitrate(logp, judged, is_stop, ALPHA, TAU, policy_index, veto_only=STOP_MODE == "veto", only=ONLY,
                           fusion=FUSION, lam=LAMBDA)
    elif MODE == "collect":
        chosen = explore_choice(recorder._env, candidates, policy_index, step)
    else:
        chosen = policy_index
    override = policy_index is not None and chosen is not None and chosen != policy_index

    decision = {
        "step": step,
        "model_tokens": generated,
        "candidates": candidates,
        "logp": [round(x, 3) for x in logp],
        "cost": [round(float(x), 1) for x in costs],
        "chosen": chosen,
        "override": override,
        "predicted_end": [None if p is None else [round(float(v), 3) for v in p] for p in end_positions],
    }
    if MODE == "critic":
        decision["critic_cost"] = [round(float(x), 1) for x in judged]
        decision["p_stop"] = [round(p, 3) for p in p_stop]
    log.setdefault("decisions", []).append(decision)
    if MODE == "collect":
        _records.append(collect_record(recorder._env, candidates, logp, costs, end_positions, chosen, policy_index, step,
                                       decision_state, last_states))

    if override:
        tokens = REPLY_PREFIX + [ACTION_TOKENS[a] for a in candidates[chosen]] + [REPLY_END]
        # Same convention as generate: the KV holds every reply token except the last one.
        _, new_kv, _ = _forward_tokens(self, prefix_kv, [tokens[:-1]])
        outputs.past_key_values = new_kv
        outputs.sequences = torch.tensor([tokens], device=outputs.sequences.device)
    return outputs


StreamVLNForCausalLM.generate = generate_with_arbiter
sharded_eval.TrajectoryRecordingEnv._flush = flush_with_collect_file

if __name__ == "__main__":
    print(f"ArbiterVLN: mode {MODE}, alpha {ALPHA}, tau {TAU}, STOP {STOP_MODE}, only {ONLY or 'both critics'}, "
          f"fusion {FUSION} (lambda {LAMBDA}), explore {EXPLORE}, layers {LAYERS}, Move Critic {MOVE_CRITIC_SOCKET or '-'}, "
          f"Stop Critic {STOP_CRITIC or '-'}", flush=True)
    streamvln_eval.eval()
