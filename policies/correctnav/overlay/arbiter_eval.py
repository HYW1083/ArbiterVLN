"""Closed-loop evaluation of CorrectNav with ArbiterVLN on VLN-CE (R2R-CE, RxR-CE), sharded over processes.

At every policy call (arbiter_policy.py) the candidates are the policy's 4 actions, 9 library move chunks and STOP, each
with its log-likelihood under the policy. What happens next depends on ARBITER_MODE:
  none     the policy's actions are executed (the baseline); nothing else is computed
  critic   ArbiterVLN: the Move Critic (a server, arbitervln/move_critic/server.py) predicts each move candidate's cost
           from the instruction, the views, the recent actions and each candidate's words and policy state z (layer 24);
           the Stop Critic (arbitervln/stop_critic.py) gives each STOP candidate's success probability; the bounded
           two-stage rule (arbitervln/rule.py) picks the chunk. The oracle costs are computed for the logs only.
  oracle   the same rule with oracle costs from the simulator (geodesic distance to the goal and the turn to face the path;
           privileged information: an upper bound, not a method)
  collect  training data for the critics: the policy drives, except that with probability ARBITER_EXPLORE a call executes a
           random library move chunk instead; every call stores the candidates, their log-likelihoods, oracle costs and the
           policy states of ARBITER_LAYERS, in <output_dir>/shard<i>/probe/<scene>_<episode>.npz and
           trajectories_shard<i>.jsonl (the layout arbitervln.data.build_cache / build_index read)

Environment:
  ARBITER_MODE        none | critic | oracle | collect (default none)
  ARBITER_ALPHA       the bound alpha (CorrectNav, calibrated at rho* = 0.8: 4.173)
  ARBITER_TAU         tau in actions (default 4)
  ARBITER_STOP        initiation (default): the critics may start a STOP; veto: they only confirm or reject a STOP the
                      policy proposes (CorrectNav's setting in the paper)
  ARBITER_FUSION      tanh (default) | linear (the unbounded baseline, with ARBITER_LAMBDA)
  ARBITER_EXPLORE     collect: chance of a random move chunk per call (the paper's collects: 0.2)
  ARBITER_LAYERS      collect: decoder layers stored, comma-separated (default 24)
  MOVE_CRITIC_SOCKET  critic: the server's socket; "{gpu}" is replaced by CUDA_VISIBLE_DEVICES
  STOP_CRITIC         critic: the Stop Critic checkpoint
  VLN_DATA            directory with datasets/ and scene_datasets/ (default ./data)
  DATA_PATH           episodes file, "{split}" filled in (default VLN_DATA/datasets/R2R_VLNCE_v1-3/{split}/{split}.json.gz;
                      RxR-CE English: VLN_DATA/datasets/RxR_VLNCE_v0/{split}/{split}_guide_en.json.gz)
  MAX_STEPS           step limit (default 162, the official one; the paper uses 400 on RxR-CE)
  EPISODE_IDS         file with one episode id per line: only those episodes (the collects' training subsets)
  EPISODE_STRIDE      keep every k-th episode (default 1)
  FIX_RGB, AUTOCAST_FP16, STOP_AFTER   see arbiter_policy.py

Each process evaluates the episodes with index % num_shards == shard_id and appends one JSON line per finished episode to
<output_dir>/shard<shard_id>.jsonl; episodes already in any shard file of the output directory are skipped.

    ARBITER_MODE=critic ARBITER_ALPHA=4.173 ARBITER_STOP=veto STOP_AFTER=4 MOVE_CRITIC_SOCKET=/tmp/critic_gpu0.sock \
    STOP_CRITIC=critics/correctnav/stop_critic.pt CUDA_VISIBLE_DEVICES=0 python arbiter_eval.py \
        --pretrained checkpoints/checkpoint-1400 --output_dir results/arbiter --shard_id 0 --num_shards 1
"""
import argparse
import glob
import json
import logging
import math
import os
import time
import zlib

import habitat
import habitat_sim
import numpy as np
import quaternion
import torch
from habitat.config.read_write import read_write

import arbiter_policy as policy
from arbitervln.client import CriticConnection, encode_request, pad_actions
from arbitervln.rule import FAILURE_COST, arbitrate, stop_gated_costs
from arbitervln.stop_critic import load_stop_critic, stop_probabilities
from config_utils import r2r_w_config
from CorrectNav.model.builder import load_pretrained_model

MODE = os.environ.get("ARBITER_MODE", "none")
assert MODE in ("none", "critic", "oracle", "collect"), MODE
ALPHA = float(os.environ.get("ARBITER_ALPHA", "nan"))
TAU = float(os.environ.get("ARBITER_TAU", 4.0))
STOP_RULE = os.environ.get("ARBITER_STOP", "initiation")
assert STOP_RULE in ("initiation", "veto"), STOP_RULE
FUSION = os.environ.get("ARBITER_FUSION", "tanh")
assert FUSION in ("tanh", "linear"), FUSION
LAMBDA = float(os.environ.get("ARBITER_LAMBDA", "nan"))
assert MODE not in ("critic", "oracle") or (ALPHA == ALPHA if FUSION == "tanh" else LAMBDA == LAMBDA), \
    "set ARBITER_ALPHA (or ARBITER_LAMBDA with ARBITER_FUSION=linear)"
EXPLORE = float(os.environ.get("ARBITER_EXPLORE", 0.0))
LAYERS = [int(x) for x in os.environ.get("ARBITER_LAYERS", "24").split(",")]
Z_LAYER = 24  # the policy layer the critics read
SOCKET = os.environ.get("MOVE_CRITIC_SOCKET", "").replace("{gpu}", os.environ.get("CUDA_VISIBLE_DEVICES", ""))
STOP_CRITIC = os.environ.get("STOP_CRITIC", "")
VLN_DATA = os.environ.get("VLN_DATA", "data")
DATA_PATH = os.environ.get("DATA_PATH", os.path.join(VLN_DATA, "datasets", "R2R_VLNCE_v1-3", "{split}", "{split}.json.gz"))
MAX_STEPS = int(os.environ.get("MAX_STEPS", 162))
EPISODE_IDS = os.environ.get("EPISODE_IDS", "")
EPISODE_STRIDE = int(os.environ.get("EPISODE_STRIDE", 1))

STOP, FORWARD, LEFT, RIGHT = policy.STOP, policy.FORWARD, policy.LEFT, policy.RIGHT
FORWARD_STEP, TURN_DEG, SUCCESS_DISTANCE = 0.25, 30.0, 3.0
CRITIC_WINDOW, CRITIC_MEMORY, CRITIC_RECENT = 32, 8, 8  # the Move Critic's inputs, as arbitervln.data.build_index


# ---------- simulator: oracle costs ----------

def heading(rotation):
    forward = quaternion.rotate_vectors(rotation, np.array([0.0, 0.0, -1.0]))
    return math.atan2(-forward[0], -forward[2])


def shortest_path(sim, start, goal):
    path = habitat_sim.ShortestPath()
    path.requested_start = np.asarray(start, dtype=np.float32)
    path.requested_end = np.asarray(goal, dtype=np.float32)
    found = sim.pathfinder.find_path(path)
    return (path.geodesic_distance, path.points) if found else (math.inf, [])


def steps_to_success(sim, position, rotation, goal):
    """Forward steps to get 0.5 m inside the success radius, plus the turns to face the path, plus STOP."""
    distance, points = shortest_path(sim, position, goal)
    if not math.isfinite(distance):
        return FAILURE_COST
    remaining = max(distance - (SUCCESS_DISTANCE - 0.5), 0.0)
    if remaining == 0.0:
        return 1.0
    waypoint = next((p for p in points if np.linalg.norm(np.asarray(p) - position) > 0.1), goal)
    direction = np.asarray(waypoint) - position
    target = math.atan2(-direction[0], -direction[2])
    turn = abs((target - heading(rotation) + math.pi) % (2 * math.pi) - math.pi)
    return math.ceil(remaining / FORWARD_STEP) + round(math.degrees(turn) / TURN_DEG) + 1.0


def rollout(sim, chunk):
    """End pose of a chunk on the navmesh, as Habitat's move_forward / turn actions would give (sliding along walls)."""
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
    """Actions until the episode would end successfully after the chunk; a STOP ends it where it is issued, costing its
    moves inside the success radius and FAILURE_COST outside. Also returns the chunk's end position."""
    sim, goal = env.sim, np.asarray(env.current_episode.goals[0].position, dtype=np.float32)
    if STOP in chunk:
        moves = chunk[:chunk.index(STOP)]
        position, _ = rollout(sim, moves)
        distance, _ = shortest_path(sim, position, goal)
        return (float(len(moves)) if distance < SUCCESS_DISTANCE else FAILURE_COST), position
    position, rotation = rollout(sim, chunk)
    return len(chunk) + steps_to_success(sim, position, rotation, goal), position


# ---------- critics ----------

class Critics:
    def __init__(self, socket_path, stop_critic_path):
        self.move = CriticConnection(socket_path)
        self.stop, layer = load_stop_critic(stop_critic_path, "cuda")
        assert layer == Z_LAYER, f"the Stop Critic reads layer {layer}, this evaluation sends layer {Z_LAYER}"

    def costs(self, tower, instruction, rgb, views, executed, candidates, z, step):
        """Stop-gated critic costs of the candidates, and the Stop Critic's probabilities. `views` holds this episode's
        7 x 7 views by step; memory and window views are chosen as arbitervln.data.build_index indexes them."""
        now14, now7 = policy.critic_views(tower, rgb)
        views[step] = now7
        start = CRITIC_WINDOW * (step // CRITIC_WINDOW)
        memory = [views[max(u for u in views if u <= t)] for t in range(0, start, start // CRITIC_MEMORY)] if start > 0 else []
        window = [views[u] for u in sorted(views) if start <= u < step][-(CRITIC_WINDOW // 4 - 1):]
        payload = encode_request(instruction, memory, window, now14, executed[max(0, step - CRITIC_RECENT):step],
                                 pad_actions(candidates), z.half().cpu().numpy())
        move_costs = self.move.costs(payload).tolist()
        p_stop = stop_probabilities(self.stop, z)
        return stop_gated_costs(candidates, move_costs, p_stop), p_stop


# ---------- collect ----------

def explore_choice(episode, candidates, step):
    """collect: with probability ARBITER_EXPLORE a random library move chunk other than the policy's (index 0), drawn from
    a generator seeded by the scene name, episode id and step, so a rerun explores the same way."""
    scene = os.path.basename(episode.scene_id).split(".")[0]
    rng = np.random.default_rng(zlib.crc32(f"explore|{scene}|{episode.episode_id}|{step}".encode()))
    moves = [i for i, c in enumerate(candidates) if STOP not in c and i != 0]
    return int(rng.choice(moves)) if moves and rng.random() < EXPLORE else 0


def write_collect(output_dir, shard_id, episode, record, records):
    """The files of one finished collect episode: probe/<scene>_<episode>.npz, padded to len(CHUNK_LIBRARY) + 1
    candidates per call (last_states [calls, candidates, layers, hidden] float16; actions [calls, candidates, 4], -1 padded;
    logp / cost / d_after [calls, candidates], NaN padded; d_now, executed, model_index, explore, step [calls]; layers),
    and a line of trajectories_shard<i>.jsonl."""
    directory = os.path.join(output_dir, f"shard{shard_id}")
    os.makedirs(os.path.join(directory, "probe"), exist_ok=True)
    scene = os.path.basename(episode.scene_id).split(".")[0]
    calls, width, hidden = len(records), len(policy.CHUNK_LIBRARY) + 1, records[0]["last_states"].shape[-1]
    arrays = {"last_states": np.zeros((calls, width, len(LAYERS), hidden), np.float16),
              "actions": np.full((calls, width, 4), -1, np.int8), "layers": np.asarray(LAYERS)}
    for key in ("logp", "cost", "d_after"):
        arrays[key] = np.full((calls, width), np.nan, np.float32)
    for i, r in enumerate(records):
        n = len(r["candidates"])
        arrays["last_states"][i, :n] = r["last_states"].reshape(n, len(LAYERS), hidden)
        arrays["actions"][i, :n] = pad_actions(r["candidates"])
        for key in ("logp", "cost", "d_after"):
            arrays[key][i, :n] = r[key]
    for key, dtype in (("d_now", np.float32), ("executed", np.int16), ("model_index", np.int16), ("explore", bool),
                       ("step", np.int16)):
        arrays[key] = np.asarray([r[key] for r in records], dtype)
    np.savez(os.path.join(directory, "probe", f"{scene}_{episode.episode_id}.npz"), **arrays)
    log = {"scene_id": scene, "episode_id": episode.episode_id,
           **{k: record[k] for k in ("instruction", "actions", "positions", "headings", "decisions")},
           "distance_to_goal": record["distance_to_goal_steps"]}
    with open(os.path.join(directory, f"trajectories_shard{shard_id}.jsonl"), "a") as f:
        f.write(json.dumps(log) + "\n")


# ---------- episode loop ----------

def decide(env, candidates, logp, z, critics, tower, rgb, views, actions, step):
    """-> (chosen index, decision log entry, oracle costs, end positions)."""
    is_stop = [STOP in c for c in candidates]
    costs, ends = zip(*(oracle_cost(env, c) for c in candidates))
    entry = {"step": step, "candidates": candidates, "logp": [round(x, 3) for x in logp]}
    veto = STOP_RULE == "veto" and not is_stop[0]
    if MODE == "collect":
        chosen = explore_choice(env.current_episode, candidates, step)
    elif MODE == "oracle":
        chosen = arbitrate(logp, costs, is_stop, ALPHA, TAU, policy_index=0, veto_only=STOP_RULE == "veto",
                           fusion=FUSION, lam=LAMBDA)
    else:
        judged, p_stop = critics.costs(tower, env.current_episode.instruction.instruction_text, rgb, views, actions,
                                       candidates, z, step)
        if veto:  # the policy's chunk does not stop: STOP is not available at this call
            judged = [FAILURE_COST if s else j for j, s in zip(judged, is_stop)]
        chosen = arbitrate(logp, judged, is_stop, ALPHA, TAU, policy_index=0, veto_only=STOP_RULE == "veto",
                           fusion=FUSION, lam=LAMBDA)
        entry.update(judged_cost=[round(float(x), 1) for x in judged], p_stop=[round(p, 3) for p in p_stop])
    entry.update(cost=[round(float(x), 1) for x in costs], chosen=chosen, override=chosen != 0)
    return chosen, entry, costs, ends


def run_episode(env, obs, model, keep, tokenizer, image_processor, act, critics):
    instruction = obs["instruction"]["text"]
    frames, rgb = [policy.to_model_frame(obs)], obs["rgb"]
    actions, outputs, decisions, records, views = [], [], [], [], {}
    state = env.sim.get_agent_state()
    positions, headings = [state.position.tolist()], [math.degrees(heading(state.rotation))]
    distances = [float(env.get_metrics()["distance_to_goal"])]
    step = no_match = oracle_success = 0
    tower = model.get_vision_tower() if MODE == "critic" else None
    while True:
        output = policy.infer(frames, tokenizer, image_processor, instruction)
        outputs.append(output)
        model_chunk, missing = policy.parse_chunk(output, act)
        no_match += missing
        if MODE == "none":
            chunk = model_chunk
        else:
            candidates = policy.candidates_for(model_chunk)
            layers = LAYERS if MODE == "collect" else [Z_LAYER] if MODE == "critic" else None
            logp, z = policy.score_candidates(model, tokenizer, keep.kv, candidates, layers)
            chosen, entry, costs, ends = decide(env, candidates, logp, z, critics, tower, rgb, views, actions, step)
            decisions.append(entry)
            if MODE == "collect":
                goal = np.asarray(env.current_episode.goals[0].position, dtype=np.float32)
                records.append({
                    "last_states": z.half().cpu().numpy(), "candidates": candidates, "logp": logp, "cost": costs,
                    "d_now": shortest_path(env.sim, env.sim.get_agent_state().position, goal)[0],
                    "d_after": [shortest_path(env.sim, p, goal)[0] for p in ends],
                    "executed": chosen, "model_index": 0, "explore": chosen != 0, "step": step})
            chunk = candidates[chosen]
        for act in chunk:
            step += 1
            if step == MAX_STEPS:
                act = STOP
            obs = env.step(int(act))
            actions.append(int(act))
            state = env.sim.get_agent_state()
            positions.append(state.position.tolist())
            headings.append(round(math.degrees(heading(state.rotation)), 2))
            metrics = env.get_metrics()
            distances.append(round(float(metrics["distance_to_goal"]), 3))
            if metrics["distance_to_goal"] < SUCCESS_DISTANCE:
                oracle_success = 1
            if env.episode_over:
                break
            frames.append(policy.to_model_frame(obs))
            rgb = obs["rgb"]
        if env.episode_over:
            break
    metrics = env.get_metrics()
    record = {
        "instruction": instruction, "success": float(metrics["success"]), "spl": float(metrics["spl"]),
        "distance_to_goal": float(metrics["distance_to_goal"]), "oracle_success": oracle_success, "steps": step,
        "calls": len(outputs), "collisions": int(metrics["collisions"]["count"]), "no_match": no_match, "actions": actions,
        "positions": [[round(x, 4) for x in p] for p in positions], "headings": headings,
        "distance_to_goal_steps": distances, "outputs": outputs, "decisions": decisions,
    }
    return record, act, records


def build_config(args):
    habitat_config = r2r_w_config(path=args.habitat_yaml, stage=args.split, img_size=1024)
    with read_write(habitat_config):
        habitat_config.habitat.dataset.scenes_dir = args.scenes_dir
        habitat_config.habitat.dataset.data_path = args.data_path
        # VLN episodes carry scene_dataset_config="default" and habitat.Env copies it over this value
        habitat_config.habitat.simulator.scene_dataset = "default"
        habitat_config.habitat.simulator.agents.main_agent.sim_sensors.rgb_sensor.hfov = 120
        habitat_config.habitat.environment.iterator_options.shuffle = False
        habitat_config.habitat.environment.iterator_options.cycle = False
        habitat_config.habitat.environment.iterator_options.max_scene_repeat_steps = -1
    return habitat_config


def load_done(output_dir):
    done = set()
    for path in glob.glob(os.path.join(output_dir, "shard*.jsonl")):
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    done.add(json.loads(line)["episode_id"])
                except json.JSONDecodeError:
                    logging.warning("skipping a truncated line in %s", path)
    return done


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pretrained", required=True, help="CorrectNav checkpoint directory")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--shard_id", type=int, default=0)
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--max_episodes", type=int, default=0, help="stop after this many episodes (0 = all)")
    parser.add_argument("--split", default="val_unseen")
    parser.add_argument("--data_path", default=DATA_PATH)
    parser.add_argument("--scenes_dir", default=os.path.join(VLN_DATA, "scene_datasets"))
    parser.add_argument("--habitat_yaml", default=os.path.join(os.path.dirname(habitat.__file__), "config", "benchmark", "nav",
                                                               "vln_r2r.yaml"))
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    result_path = os.path.join(args.output_dir, f"shard{args.shard_id}.jsonl")
    done = load_done(args.output_dir)
    logging.info("mode %s, alpha %s, tau %s, stop %s, fusion %s (lambda %s), explore %s, layers %s | data %s split %s, max steps %d, "
                 "fix_rgb %s, autocast_fp16 %s, stop after %s | critic %s, stop critic %s", MODE, ALPHA, TAU, STOP_RULE, FUSION,
                 LAMBDA, EXPLORE, LAYERS, args.data_path, args.split, MAX_STEPS, policy.FIX_RGB, policy.AUTOCAST_FP16,
                 policy.STOP_AFTER or "off", SOCKET or "-", STOP_CRITIC or "-")

    tokenizer, model, image_processor, _ = load_pretrained_model(args.pretrained, None, "correctnav", torch_dtype="bfloat16",
                                                                 device_map="auto")
    model.eval()
    keep = policy.install_policy(model, tokenizer, keep_prefix=MODE != "none")
    critics = Critics(SOCKET, STOP_CRITIC) if MODE == "critic" else None

    env = habitat.Env(build_config(args))
    episodes = env.episodes
    if EPISODE_IDS:
        with open(EPISODE_IDS) as f:
            wanted = {line.strip() for line in f if line.strip()}
        episodes = [ep for ep in episodes if str(ep.episode_id) in wanted]
        if len(episodes) != len(wanted):
            raise SystemExit(f"{len(wanted) - len(episodes)} ids of {EPISODE_IDS} are not in the split")
    episodes = episodes[::EPISODE_STRIDE]
    todo = [ep for i, ep in enumerate(episodes) if i % args.num_shards == args.shard_id and ep.episode_id not in done]
    if args.max_episodes > 0:
        todo = todo[:args.max_episodes]
    logging.info("shard %d/%d: %d done, %d to run", args.shard_id, args.num_shards, len(done), len(todo))
    if not todo:
        return
    env.episodes = todo

    act = STOP  # as the official loop, which never resets it between episodes (see arbiter_policy.parse_chunk)
    successes = []
    for count in range(1, len(todo) + 1):
        start = time.time()
        obs = env.reset()
        episode = env.current_episode
        record, act, records = run_episode(env, obs, model, keep, tokenizer, image_processor, act, critics)
        if MODE == "collect":
            write_collect(args.output_dir, args.shard_id, episode, record, records)
        record.update(episode_id=episode.episode_id, trajectory_id=episode.trajectory_id,
                      scene=os.path.basename(episode.scene_id).split(".")[0], seconds=round(time.time() - start, 1))
        with open(result_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
            f.flush()
            os.fsync(f.fileno())
        successes.append(record["success"])
        logging.info("shard %d: %d/%d ep %s %s success=%.0f steps=%d calls=%d ne=%.2f %.1fs | shard SR %.3f", args.shard_id, count,
                     len(todo), record["episode_id"], record["scene"], record["success"], record["steps"], record["calls"],
                     record["distance_to_goal"], record["seconds"], sum(successes) / len(successes))
    env.close()


if __name__ == "__main__":
    main()
