"""Bounded two-stage arbitration.

Every candidate c gets the score

    S(c) = log p(c) + alpha * tanh(A(c) / tau),    A(c) = -cost(c) + sum_j p(j) cost(j),

where p is the policy's distribution over the candidates (softmax of their log-likelihoods) and cost(c) is the number of
actions the critics predict until the episode would end successfully after executing c. Since |tanh| < 1, the critics
can move a candidate's score by less than alpha, so a candidate whose log-likelihood leads every other one by more than
2 * alpha is never overturned.

The rule runs in two stages:
  1. over all candidates, STOP chunks included: if a STOP chunk wins, the agent stops;
  2. otherwise over the move chunks alone, with the costs of unreachable end poses clipped to the highest reachable
     move cost + 2 * tau. A failing STOP costs FAILURE_COST, which would otherwise dominate the expected cost and push
     tanh(A / tau) to its bound for every move whenever the policy gives STOP any probability.

Only numpy is needed, so every policy environment can import this module.
"""
import numpy as np

FAILURE_COST = 1000.0  # cost of a STOP outside the success radius, or of an unreachable end pose


def bounded_choice(logp, costs, alpha, tau=4.0, fusion="tanh", lam=None):
    """Index of the candidate with the highest score. fusion="linear" replaces alpha * tanh(A / tau) by lam * A
    (the unbounded baseline of the paper's ablation)."""
    logp, costs = np.asarray(logp, dtype=np.float64), np.asarray(costs, dtype=np.float64)
    prior = np.exp(logp - np.max(logp))
    prior /= prior.sum()
    advantage = -costs - np.sum(prior * -costs)
    if fusion == "linear":
        return int(np.argmax(logp + lam * advantage))
    return int(np.argmax(logp + alpha * np.tanh(advantage / tau)))


def best_move(logp, costs, moves, alpha, tau=4.0, fusion="tanh", lam=None):
    """Second stage: the rule among the move candidates (indices `moves`), unreachable end poses clipped."""
    logp, costs = np.asarray(logp, dtype=np.float64), np.asarray(costs, dtype=np.float64)
    moves = np.asarray(moves)
    move_costs = costs[moves]
    feasible = move_costs[move_costs < FAILURE_COST]
    if len(feasible):
        move_costs = np.minimum(move_costs, feasible.max() + 2 * tau)
    return int(moves[bounded_choice(logp[moves], move_costs, alpha, tau, fusion, lam)])


def arbitrate(logp, costs, is_stop, alpha, tau=4.0, policy_index=None, veto_only=False, only="", fusion="tanh",
              lam=None):
    """Index of the candidate to execute.

    logp          the policy's log-likelihood of every candidate
    costs         the critics' cost of every candidate (or the oracle's, for the upper bound)
    is_stop       whether each candidate contains STOP
    policy_index  index of the policy's own chunk (None if it produced none); needed by veto_only and only
    veto_only     STOP termination "veto only": when the policy's own chunk does not stop, the STOP candidates are left
                  out, so the critics can confirm or reject a STOP the policy proposes but never start one
                  ("initiation", the default, lets them start one)
    only          ablations that keep one half of the rule and leave the other to the policy:
                  "move": the policy's STOP chunks are executed as proposed and STOP is never started; moves are chosen
                          by the second stage
                  "stop": the first stage decides STOP versus move; when a move wins, the policy's chunk is executed,
                          or its most likely move if its chunk was the STOP that lost
    """
    logp, costs = np.asarray(logp, dtype=np.float64), np.asarray(costs, dtype=np.float64)
    is_stop = np.asarray(is_stop, dtype=bool)
    moves = np.flatnonzero(~is_stop)
    policy_stops = policy_index is not None and bool(is_stop[policy_index])
    kw = dict(alpha=alpha, tau=tau, fusion=fusion, lam=lam)
    if only == "move":
        if policy_index is None or policy_stops or len(moves) < 2:
            return policy_index
        return best_move(logp, costs, moves, **kw)
    if only == "stop":
        if veto_only and not policy_stops:
            return policy_index
        pick = bounded_choice(logp, costs, **kw)
        if is_stop[pick]:
            return pick
        return int(moves[np.argmax(logp[moves])]) if policy_stops else policy_index
    assert only == "", only
    if veto_only and not policy_stops:
        return best_move(logp, costs, moves, **kw)
    pick = bounded_choice(logp, costs, **kw)
    if is_stop[pick] or len(moves) < 2:
        return pick
    return best_move(logp, costs, moves, **kw)


def stop_gated_costs(candidates, move_costs, p_stop, stop=0, threshold=0.5):
    """Costs from the two critics: a candidate without STOP costs what the Move Critic predicts; a candidate with STOP
    costs its moves if the Stop Critic gives P(success) >= threshold, else FAILURE_COST."""
    return [(float(list(c).index(stop)) if p >= threshold else FAILURE_COST) if stop in c else float(s)
            for c, s, p in zip(candidates, move_costs, p_stop)]
