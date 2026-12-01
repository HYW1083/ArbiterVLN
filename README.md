<div align="center">

# ArbiterVLN: Bounded Test-Time Arbitration for Vision-and-Language Navigation

**Haoyu Wang**<sup>1</sup> &nbsp;&nbsp; **Haitao He**<sup>2</sup> &nbsp;&nbsp; **Qinggang Meng**<sup>1</sup>

<sup>1</sup>Department of Computer Science, Loughborough University, United Kingdom<br>
<sup>2</sup>School of Architecture, Building, and Civil Engineering, Loughborough University, United Kingdom

[Paper (arXiv, coming soon)](#) &nbsp;|&nbsp; [Code](#code)

</div>

<p align="center">
  <img src="assets/teaser.png" width="80%" alt="A frozen VLN policy versus the same policy with critics">
</p>

A frozen VLN policy can stop too early or take a wrong turn when it follows its own top choice.
ArbiterVLN adds critics that check the policy's candidate actions: they reject premature stops and correct wrong moves,
overriding the policy only when its preference is weak.

## Overview

<p align="center">
  <img src="assets/framework.png" width="100%" alt="Overview of ArbiterVLN">
</p>

At each decision step, the action chunk proposed by a **frozen** VLN policy competes against a small library of alternative chunks.
Two trained critics evaluate the candidates:

- **Move Critic**: a small language model that receives the same instruction and observations as the policy, together with the policy's hidden states, and estimates how many actions would remain to the goal after each candidate move.
- **Stop Critic**: predicts the probability that stopping at the current position would succeed.

ArbiterVLN uses the policy's likelihoods as a prior. The critics may raise or lower each candidate's likelihood only within a **bounded range**, so a choice that clearly leads the others is never overturned.
Both critics are trained on the policy's own trajectories from only 7,705 episodes, a quarter of the R2R-CE and RxR-CE training sets.
The bound for each policy is set from the same percentile of its score gaps, without additional labels.

## Results

Val-unseen splits of R2R-CE and RxR-CE (English). All base policies stay frozen.

| Method | R2R-CE SR↑ | R2R-CE SPL↑ | RxR-CE SR↑ | RxR-CE SPL↑ |
|---|---|---|---|---|
| Uni-NaVid | 52.8 | 48.6 | 56.1 | 44.5 |
| **Uni-NaVid + ArbiterVLN** | **55.2** | **50.4** | **58.0** | **46.9** |
| StreamVLN | 56.8 | 50.6 | 54.6 | 45.8 |
| **StreamVLN + ArbiterVLN** | **61.2** | **53.8** | **58.1** | **47.7** |
| CorrectNav | 65.4 | 62.3 | 69.8 | 62.3 |
| **CorrectNav + ArbiterVLN** | **68.0** | **63.8** | **72.9** | **64.1** |

<p align="center">
  <img src="assets/rho_alpha.png" width="45%" alt="Arbitration bound versus quantile">
  &nbsp;
  <img src="assets/rho_sr.png" width="45%" alt="Success rate versus quantile">
</p>

Calibrating the arbitration bound: all three policies improve over their baselines at the shared quantile ρ* = 0.8,
and fall below them when the bound is removed.

## Qualitative results

<p align="center">
  <img src="assets/sim_results.jpg" width="100%" alt="Qualitative results on R2R-CE val-unseen">
</p>

Orange frames mark steps at which ArbiterVLN executed a chunk other than the policy's proposal.
In each of these episodes, it replaces only one to three of the policy's proposals.

### Real-robot deployment

An ArbiterVLN run on a Jackal robot, seen from an external camera; *t* is the action index.

<p align="center">
  <img src="assets/supp_real_robot.png" width="100%" alt="Real-robot deployment with StreamVLN + ArbiterVLN">
</p>

<details>
<summary>More examples on RxR-CE</summary>

**Uni-NaVid + ArbiterVLN**
<img src="assets/supp_rxr_uninavid.jpg" width="100%" alt="RxR-CE examples with Uni-NaVid">

**StreamVLN + ArbiterVLN**
<img src="assets/supp_rxr_streamvln.jpg" width="100%" alt="RxR-CE examples with StreamVLN">

**CorrectNav + ArbiterVLN**
<img src="assets/supp_rxr_correctnav.jpg" width="100%" alt="RxR-CE examples with CorrectNav">

**Failure cases**: the policy alone succeeds, and ArbiterVLN fails after replacing a correct move proposal.
<img src="assets/supp_rxr_failure_cases.png" width="100%" alt="RxR-CE failure cases">

**Success rate by instruction length** (RxR-CE val-unseen, English)
<img src="assets/instr_length.png" width="100%" alt="Success rate by instruction length">

</details>

## Code

ArbiterVLN runs on top of each policy's own repository, which stays unchanged apart from a small patch. This repository
holds the policy-agnostic part and, for each policy, a setup script that clones the policy at the commit we used,
applies the patch and adds our files.

```
arbitervln/              policy-agnostic part
  rule.py                bounded two-stage arbitration
  move_critic/           Move Critic: model, training, inference server
  stop_critic.py         Stop Critic: MLP on the policy's hidden state
  train_stop_critic.py
  client.py              client of the Move Critic server (numpy only, runs in every policy environment)
  data/                  critic datasets from the policy's rollouts
  calibrate_alpha.py     the arbitration bound from the policy's own likelihood gaps
policies/
  streamvln/  correctnav/  uninavid/      setup script, patch, added files, pipeline scripts, README
episodes/                training episodes of the critics: R2R-CE 2,705, RxR-CE English 5,000 (the same for all policies)
tools/                   paired McNemar test and bootstrap confidence interval between two runs
```

Each policy runs in its own environment (see its repository); the Move Critic runs in a separate one
(`requirements-critic.txt`, transformers 5) and serves the policy processes over a Unix socket.
The pipeline is the same for every policy:

1. **Collect**: the policy runs on the training episodes and logs, at every call, its hidden states and the oracle costs
   of all candidates (20% of the calls execute a random library move, to visit off-path states).
2. **Critic datasets**: the policy's hidden states, its own view encodings and the labels.
3. **Train** the Move Critic (multi-GPU) and the Stop Critic (CPU).
4. **Calibrate** alpha at the shared quantile rho* = 0.8 (`python -m arbitervln.calibrate_alpha`).
5. **Evaluate** on val-unseen with one Move Critic server per GPU.

| Policy | Instructions | z (layer) | alpha | STOP | Move Critic training |
|---|---|---|---|---|---|
| StreamVLN | [policies/streamvln](policies/streamvln/README.md) | 24 | 1.733 | initiation | 3 epochs (fold 0 held out) + 1 epoch on all scenes |
| CorrectNav | [policies/correctnav](policies/correctnav/README.md) | 24 | 4.173 | veto | 3 epochs on all scenes |
| Uni-NaVid | [policies/uninavid](policies/uninavid/README.md) | 16 | 0.836 | initiation | 3 epochs on all scenes |

With *initiation*, the critics may start a STOP; with *veto*, they only confirm or reject a STOP the policy proposes.

The trained critics will be released on Hugging Face.

## Citation

```bibtex
@article{wang2026arbitervln,
  title   = {ArbiterVLN: Bounded Test-Time Arbitration for Vision-and-Language Navigation},
  author  = {Wang, Haoyu and He, Haitao and Meng, Qinggang},
  journal = {arXiv preprint arXiv:XXXX.XXXXX},
  year    = {2026}
}
```
