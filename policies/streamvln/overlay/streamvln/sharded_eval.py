"""StreamVLN's evaluation (streamvln_eval.py, unchanged) with two additions made from outside:

  1. Sharding and episode selection: with NUM_SHARDS / SHARD_ID set, this process evaluates only the episodes whose index
     % NUM_SHARDS == SHARD_ID, so several single-GPU processes share a split. EPISODE_LIST=file keeps only the episodes
     whose id (or "<scene>_<episode id>") is listed; EPISODE_STRIDE=k then keeps every k-th episode.
  2. Trajectory logging: every episode's actions, positions, headings, distance to goal, collisions and the action chunk
     of each model call go to <output_path>/trajectories_shard<SHARD_ID>.jsonl (arbiter_eval.py adds the per-call
     decisions). Simulator metrics are only logged; the policy never sees them.
"""
import json
import math
import os

import numpy as np
import quaternion

import streamvln_eval
from streamvln_eval import VLNEvaluator

NUM_SHARDS = int(os.environ.get("NUM_SHARDS", 1))
SHARD_ID = int(os.environ.get("SHARD_ID", 0))
EPISODE_STRIDE = int(os.environ.get("EPISODE_STRIDE", 1))
EPISODE_LIST = os.environ.get("EPISODE_LIST")

_original_config_env = VLNEvaluator.config_env
_original_parse_actions = VLNEvaluator.parse_actions
active_env = None  # the recorder of this process


class TrajectoryRecordingEnv:
    """Delegates to a habitat Env and logs the agent state after reset and after every step."""

    def __init__(self, env, log_path):
        object.__setattr__(self, "_env", env)
        object.__setattr__(self, "_log_path", log_path)
        object.__setattr__(self, "_episode", None)
        object.__setattr__(self, "_log", None)

    def __getattr__(self, name):
        return getattr(self._env, name)

    def __setattr__(self, name, value):
        setattr(self._env, name, value)

    def _record_state(self):
        state = self._env.sim.get_agent_state()
        forward = quaternion.rotate_vectors(state.rotation, np.array([0.0, 0.0, -1.0]))
        metrics = self._env.get_metrics()
        collisions = metrics.get("collisions") or {}
        self._log["positions"].append([round(float(v), 4) for v in state.position])
        self._log["headings"].append(round(math.degrees(math.atan2(-forward[0], -forward[2])), 2))
        self._log["distance_to_goal"].append(round(float(metrics["distance_to_goal"]), 3))
        self._log["collided"].append(bool(collisions.get("is_collision", False)))

    def _flush(self):
        if self._episode is None:
            return
        with open(self._log_path, "a") as f:
            f.write(json.dumps(self._log) + "\n")
        object.__setattr__(self, "_episode", None)

    def reset(self):
        self._flush()
        observations = self._env.reset()
        episode = self._env.current_episode
        object.__setattr__(self, "_episode", episode)
        object.__setattr__(self, "_log", {
            "scene_id": episode.scene_id.split("/")[-2],
            "episode_id": episode.episode_id,
            "instruction": " ".join(episode.instruction.instruction_text.split()),
            "actions": [], "positions": [], "headings": [], "distance_to_goal": [], "collided": [],
            "chunks": [],  # one entry per model call: the step it was made at, the parsed actions, the raw output
        })
        self._record_state()
        return observations

    def step(self, action):
        observations = self._env.step(action)
        self._log["actions"].append(int(action))
        self._record_state()
        return observations

    def close(self):
        self._flush()
        return self._env.close()


def config_env_with_trajectories(self):
    global active_env
    env = _original_config_env(self)
    if EPISODE_LIST:
        keep = set(open(EPISODE_LIST).read().split())
        env.episodes = [ep for ep in env.episodes
                        if str(ep.episode_id) in keep or f"{ep.scene_id.split('/')[-2]}_{ep.episode_id}" in keep]
    env.episodes = env.episodes[::EPISODE_STRIDE]
    if NUM_SHARDS > 1:
        env.episodes = [ep for i, ep in enumerate(env.episodes) if i % NUM_SHARDS == SHARD_ID]
    os.makedirs(self.output_path, exist_ok=True)
    active_env = TrajectoryRecordingEnv(env, os.path.join(self.output_path, f"trajectories_shard{SHARD_ID}.jsonl"))
    return active_env


def parse_actions_with_logging(self, output):
    actions = _original_parse_actions(self, output)
    log = active_env._log if active_env is not None else None
    if log is not None:
        log["chunks"].append({"step": len(log["actions"]), "actions": [int(a) for a in actions], "output": output.strip()})
    return actions


VLNEvaluator.config_env = config_env_with_trajectories
VLNEvaluator.parse_actions = parse_actions_with_logging

if __name__ == "__main__":
    streamvln_eval.eval()
