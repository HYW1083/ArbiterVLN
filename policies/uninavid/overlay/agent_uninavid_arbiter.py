"""ArbiterVLN for Uni-NaVid on VLN-CE (run.py --model-name uni-navid-arbiter).

The official agent (agent_uninavid.py) asks the model for four actions every second step and executes the first two. This
agent keeps that agent and loop (run.py, including its early stops) and replaces only the model's generate:
  1. Candidates: every reply prefix the agent can execute, i.e. STOP, and a first move (forward, left, right) followed by
     STOP, forward, left or right: 13 candidates.
  2. Prior: the log-probability of each candidate, from one prefill of the official prompt (which also updates Uni-NaVid's
     online visual memory exactly once, as generate does) and one batched step for the second action.
  3. The policy's own choice is sampled as the official agent samples (temperature 0.2, the checkpoint's top-p 0.6, top-k 50),
     seeded by scene, episode and step, so runs are repeatable.
  4. ARBITER_MODE
       none     executes the policy's own choice (the policy alone)
       critic   ArbiterVLN: the bounded two-stage rule (arbitervln.rule) with the costs of the two critics. The Move Critic
                runs behind arbitervln.move_critic.server on MOVE_CRITIC_SOCKET ("{gpu}" is replaced by CUDA_VISIBLE_DEVICES,
                one server per GPU) and reads the instruction, the memory and window views, the recent actions and each
                candidate's words and layer-16 state z (uninavid_critic.py). The Stop Critic (STOP_CRITIC) gives the success
                probability of the candidates with STOP from their layer-16 states. No privileged state is read for the
                decision.
       oracle   the same rule with the oracle costs below (privileged: an upper bound, not a method)
       collect  training data for the critics: the policy's own choice, except that with probability ARBITER_EXPLORE a
                random move candidate is executed instead, so off-path states are visited too; it stores the hidden
                states of ARBITER_LAYERS (default 16) at the decision point and at each candidate's last action token in
                <result_path>/features/<episode>.npz, and the RGB frame of each call as a JPEG (quality 90) in
                <result_path>/frames/<episode>.npz
     ARBITER_ALPHA, ARBITER_TAU (default 4): the bound and the temperature of the rule. ARBITER_STOP: "initiation" (default)
     lets the critics start a STOP; "veto" lets them only confirm or reject a STOP the policy proposes. ARBITER_FUSION=linear
     with ARBITER_LAMBDA replaces the bounded term by LAMBDA * advantage (ablation).
  5. Oracle cost, logged in every mode: each candidate is rolled out on the navmesh (pathfinder.try_step, 30 degree turns)
     without env.step; cost = candidate length + heading-aware steps to get 0.5 m inside the 3 m success radius; a candidate
     with STOP costs its moves if it stops inside the radius, else 1000.
Uni-NaVid's prompt carries no previous replies, only frames, so executing another candidate needs no cache rewrite.
Per call, <result_path>/decisions/<episode>.jsonl holds step, distance to goal, the agent's position and rotation (w, x, y, z),
logp, cost, policy and chosen index (critic mode: also judged_cost and p_stop); it is written after the episode's features
and frames, so its presence marks a complete episode (run.py SKIP_DONE).
"""
import io
import json
import math
import os
import zlib

import habitat_sim
import numpy as np
import quaternion
import torch
from PIL import Image

from agent_uninavid import UniNaVid_Agent
from arbitervln.rule import FAILURE_COST, arbitrate, stop_gated_costs

MODE = os.environ.get("ARBITER_MODE", "critic")
assert MODE in ("none", "critic", "oracle", "collect"), MODE
ALPHA = float(os.environ.get("ARBITER_ALPHA", 0.836))
TAU = float(os.environ.get("ARBITER_TAU", 4.0))
STOP_RULE = os.environ.get("ARBITER_STOP", "initiation")
assert STOP_RULE in ("initiation", "veto"), STOP_RULE
FUSION = os.environ.get("ARBITER_FUSION", "tanh")
assert FUSION in ("tanh", "linear"), FUSION
LAMBDA = float(os.environ.get("ARBITER_LAMBDA", "nan"))
assert FUSION == "tanh" or LAMBDA == LAMBDA, "ARBITER_FUSION=linear needs ARBITER_LAMBDA"
EXPLORE = float(os.environ.get("ARBITER_EXPLORE", 0.0))
assert not (EXPLORE and MODE != "collect"), "ARBITER_EXPLORE is for ARBITER_MODE=collect"
MOVE_CRITIC_SOCKET = os.environ.get("MOVE_CRITIC_SOCKET", "").replace("{gpu}", os.environ.get("CUDA_VISIBLE_DEVICES", ""))
STOP_CRITIC = os.environ.get("STOP_CRITIC", "")
CRITIC_LAYER = 16  # the layer z is read from, for both critics
FEATURE_LAYERS = [int(x) for x in os.environ.get("ARBITER_LAYERS", "16").split(",") if x] if MODE == "collect" else []
# layers whose candidate states are computed: the stored ones (collect), or the critics' layer (critic)
STATE_LAYERS = sorted(set(FEATURE_LAYERS) | ({CRITIC_LAYER} if MODE == "critic" else set()))

STOP, FORWARD, LEFT, RIGHT = 0, 1, 2, 3
ACTION_TOKENS = {STOP: 5040, FORWARD: 6375, LEFT: 2175, RIGHT: 1492}  # "▁stop" "▁forward" "▁left" "▁right" (LLaMA)
EOS = 2
CANDIDATES = [[STOP]] + [[a, b] for a in (FORWARD, LEFT, RIGHT) for b in (STOP, FORWARD, LEFT, RIGHT)]
FORWARD_STEP, TURN_DEG, SUCCESS_DISTANCE = 0.25, 30.0, 3.0
SAMPLE_TEMPERATURE, SAMPLE_TOP_P, SAMPLE_TOP_K = 0.2, 0.6, 50  # agent_uninavid.py + the checkpoint's generation_config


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
    """End pose of a chunk on the navmesh, as habitat's move_forward/turn actions (sliding allowed) would give."""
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
    """Steps until the episode would succeed after executing chunk; STOP ends the episode where it is issued."""
    sim, goal = env.sim, np.asarray(env.current_episode.goals[0].position, dtype=np.float32)
    if STOP in chunk:
        moves = chunk[: chunk.index(STOP)]
        position, _ = rollout(sim, moves)
        distance, _ = _shortest_path(sim, position, goal)
        return float(len(moves)) if distance < SUCCESS_DISTANCE else FAILURE_COST
    position, rotation = rollout(sim, chunk)
    return len(chunk) + _steps_to_success(sim, position, rotation, goal)


def _sample(logits, generator):
    """One token as generate samples it here: temperature, then top-k, then top-p (transformers 4.31 warpers)."""
    scores = logits.float() / SAMPLE_TEMPERATURE
    kth = torch.topk(scores, SAMPLE_TOP_K).values[-1]
    scores = scores.masked_fill(scores < kth, -math.inf)
    sorted_scores, order = torch.sort(scores, descending=False)
    cumulative = sorted_scores.softmax(-1).cumsum(-1)
    remove = cumulative <= (1 - SAMPLE_TOP_P)
    remove[-1] = False
    scores = scores.masked_fill(remove.scatter(0, order, remove), -math.inf)
    return int(torch.multinomial(scores.softmax(-1).cpu(), 1, generator=generator))


class UniNaVidArbiter_Agent(UniNaVid_Agent):
    def __init__(self, model_path, result_path, exp_save, env):
        super().__init__(model_path, result_path, exp_save)
        self.env = env
        self.model.generate = self._arbiter_generate  # called by UniNaVid_Agent.predict_inference
        os.makedirs(os.path.join(result_path, "decisions"), exist_ok=True)
        if MODE == "collect":
            os.makedirs(os.path.join(result_path, "features"), exist_ok=True)
            os.makedirs(os.path.join(result_path, "frames"), exist_ok=True)
        self.decisions, self.features, self.frames, self.t, self.episode_id = [], [], [], 0, None
        self.critic_views, self.executed = [], []  # critic mode: this episode's per-call views and executed actions
        if MODE == "critic":
            import uninavid_critic
            from arbitervln.client import CriticConnection
            from arbitervln.stop_critic import load_stop_critic
            assert MOVE_CRITIC_SOCKET and STOP_CRITIC, "critic mode needs MOVE_CRITIC_SOCKET and STOP_CRITIC"
            self.critic_inputs = uninavid_critic
            self.move_critic = CriticConnection(MOVE_CRITIC_SOCKET)
            self.stop_critic, layer = load_stop_critic(STOP_CRITIC, "cuda")
            assert layer == CRITIC_LAYER, (layer, CRITIC_LAYER)
        print(f"Uni-NaVid ArbiterVLN: mode {MODE}, alpha {ALPHA}, tau {TAU}, stop {STOP_RULE}, fusion {FUSION}"
              + (f", explore {EXPLORE}, layers {FEATURE_LAYERS}" if MODE == "collect" else "")
              + (f", Move Critic {MOVE_CRITIC_SOCKET}, Stop Critic {STOP_CRITIC}" if MODE == "critic" else ""), flush=True)

    def flush(self):
        """Write the finished episode's logs (called at the next reset and once after the last episode)."""
        if self.episode_id is None or not self.decisions:
            return
        if MODE == "collect":
            np.savez(os.path.join(self.result_path, "features", f"{self.episode_id}.npz"),
                     decision=np.stack([x[0] for x in self.features]), candidates=np.stack([x[1] for x in self.features]),
                     layers=np.array(FEATURE_LAYERS), candidate_actions=np.array([c + [-1] * (2 - len(c)) for c in CANDIDATES]))
            np.savez(os.path.join(self.result_path, "frames", f"{self.episode_id}.npz"),
                     jpeg=np.frombuffer(b"".join(self.frames), np.uint8), offsets=np.cumsum([0] + [len(b) for b in self.frames]))
        with open(os.path.join(self.result_path, "decisions", f"{self.episode_id}.jsonl"), "w") as f:
            for d in self.decisions:
                f.write(json.dumps(d) + "\n")
        self.decisions, self.features, self.frames = [], [], []

    def reset(self):
        if hasattr(self, "decisions"):
            self.flush()
            self.t = 0
            self.critic_views, self.executed = [], []
        super().reset()

    def act(self, observations, info, episode_id):
        self.episode_id, self.info = episode_id, info
        self.current_rgb = observations["rgb"]  # predict_inference empties rgb_list before it calls generate
        action = super().act(observations, info, episode_id)
        self.t += 1
        return action

    def _critic_costs(self, z):
        """Costs from the Move Critic (moves) and the Stop Critic (candidates with STOP); z: [13, 4096] layer-16 states."""
        inputs = self.critic_inputs
        self.critic_views.append(inputs.view_tokens(self.model, self.image_processor, inputs.jpeg_roundtrip(self.current_rgb)))
        payload = inputs.build_request(self.env.current_episode.instruction.instruction_text, self.critic_views,
                                       self.executed, CANDIDATES, z.cpu().numpy())
        move_costs = self.move_critic.costs(payload)
        p_stop = torch.sigmoid(self.stop_critic(z)).float().tolist()
        return stop_gated_costs(CANDIDATES, move_costs.tolist(), p_stop), p_stop

    @torch.inference_mode()
    def _arbiter_generate(self, input_ids, images=None, **kwargs):
        llm, features, need_states = self.model.model, bool(FEATURE_LAYERS), bool(STATE_LAYERS)
        out = self.model(input_ids=input_ids, images=images, use_cache=True, output_hidden_states=features, return_dict=True)
        logits1 = out.logits[0, -1]
        logp1 = torch.log_softmax(logits1.float(), -1)
        # one step after each possible first action: P(second | first), and the STOP candidate's state
        firsts = (STOP, FORWARD, LEFT, RIGHT)
        kv = tuple((k.expand(len(firsts), -1, -1, -1), v.expand(len(firsts), -1, -1, -1)) for k, v in out.past_key_values)
        ids = torch.tensor([[ACTION_TOKENS[a]] for a in firsts], device=input_ids.device)
        out2 = llm(input_ids=ids, past_key_values=kv, use_cache=need_states, output_hidden_states=need_states, return_dict=True)
        logits2 = self.model.lm_head(out2.last_hidden_state[:, -1])
        logp2 = torch.log_softmax(logits2.float(), -1)
        logp = [float(logp1[ACTION_TOKENS[c[0]]]) if len(c) == 1 else
                float(logp1[ACTION_TOKENS[c[0]]] + logp2[firsts.index(c[0]), ACTION_TOKENS[c[1]]]) for c in CANDIDATES]

        episode = self.env.current_episode
        generator = torch.Generator().manual_seed(zlib.crc32(f"{episode.scene_id}|{episode.episode_id}|{self.t}".encode()))
        first = _sample(logits1, generator)
        first = next((a for a, tok in ACTION_TOKENS.items() if tok == first), None)
        if first is None:  # a non-action token: the official agent would raise; take the most likely action
            first = max(ACTION_TOKENS, key=lambda a: float(logp1[ACTION_TOKENS[a]]))
        if first == STOP:
            policy = 0
        else:
            second = _sample(logits2[firsts.index(first)], generator)
            second = next((a for a, tok in ACTION_TOKENS.items() if tok == second), None)
            if second is None:
                second = max(ACTION_TOKENS, key=lambda a: float(logp2[firsts.index(first), ACTION_TOKENS[a]]))
            policy = CANDIDATES.index([first, second])

        states = None
        if need_states:
            # each candidate's state at its last action token: STOP from out2, two-action candidates one step further
            kv2 = tuple((k[1:].repeat_interleave(4, 0), v[1:].repeat_interleave(4, 0)) for k, v in out2.past_key_values)
            ids3 = torch.tensor([[ACTION_TOKENS[c[1]]] for c in CANDIDATES[1:]], device=input_ids.device)
            out3 = llm(input_ids=ids3, past_key_values=kv2, use_cache=False, output_hidden_states=True, return_dict=True)
            pick = lambda hidden, rows: torch.stack([hidden[layer][rows, -1] for layer in STATE_LAYERS], 1)  # noqa: E731
            states = torch.cat([pick(out2.hidden_states, slice(0, 1)), pick(out3.hidden_states, slice(None))])
            if features:
                decision_state = torch.stack([out.hidden_states[layer][0, -1] for layer in FEATURE_LAYERS])
                keep = [STATE_LAYERS.index(layer) for layer in FEATURE_LAYERS]
                self.features.append((decision_state.half().cpu().numpy(), states[:, keep].half().cpu().numpy()))

        costs = [oracle_cost(self.env, c) for c in CANDIDATES]  # privileged: decides only in oracle mode
        is_stop = [STOP in c for c in CANDIDATES]
        rule = dict(alpha=ALPHA, tau=TAU, policy_index=policy, veto_only=STOP_RULE == "veto", fusion=FUSION, lam=LAMBDA)
        judged = p_stop = None
        if MODE == "critic":
            judged, p_stop = self._critic_costs(states[:, STATE_LAYERS.index(CRITIC_LAYER)].half())
            chosen = arbitrate(logp, judged, is_stop, **rule)
        elif MODE == "oracle":
            chosen = arbitrate(logp, costs, is_stop, **rule)
        else:
            chosen = policy
        explored = EXPLORE > 0 and float(torch.rand(1, generator=generator)) < EXPLORE
        if explored:
            moves = [i for i, c in enumerate(CANDIDATES) if STOP not in c and i != policy]
            chosen = moves[int(torch.randint(len(moves), (1,), generator=generator))]
        state = self.env.sim.get_agent_state()
        decision = {"step": self.t, "dtg": float(self.info["distance_to_goal"]),
                    "pos": [round(float(x), 4) for x in state.position],
                    "rot": [round(float(x), 6) for x in quaternion.as_float_array(state.rotation)],
                    "logp": [round(x, 4) for x in logp],
                    "cost": costs, "policy": policy, "chosen": chosen, "explored": explored}
        if judged is not None:
            decision["judged_cost"] = [round(float(x), 2) for x in judged]
            decision["p_stop"] = [round(float(p), 4) if s else None for p, s in zip(p_stop, is_stop)]
        if STOP_RULE == "veto":
            decision["stop_offered"] = bool(is_stop[policy])
        self.executed += CANDIDATES[chosen]  # what the agent executes next: the critic's "recent" actions

        if MODE == "collect":
            buf = io.BytesIO()
            Image.fromarray(self.current_rgb).save(buf, format="JPEG", quality=90)
            self.frames.append(buf.getvalue())
        self.decisions.append(decision)

        reply = [ACTION_TOKENS[a] for a in CANDIDATES[chosen]] + [EOS]
        return torch.cat([input_ids, torch.tensor([reply], device=input_ids.device)], dim=1)
