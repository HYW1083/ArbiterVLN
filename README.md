<div align="center">

# ArbiterVLN: Bounded Test-Time Arbitration for Vision-and-Language Navigation

**Haoyu Wang**<sup>1</sup> &nbsp;&nbsp; **Haitao He**<sup>2</sup> &nbsp;&nbsp; **Qinggang Meng**<sup>1</sup>

<sup>1</sup>Department of Computer Science, Loughborough University, United Kingdom<br>
<sup>2</sup>School of Architecture, Building, and Civil Engineering, Loughborough University, United Kingdom

[Paper (arXiv, coming soon)](#) &nbsp;|&nbsp; Code (coming soon)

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

The code and trained critics will be released here.

## Citation

```bibtex
@article{wang2026arbitervln,
  title   = {ArbiterVLN: Bounded Test-Time Arbitration for Vision-and-Language Navigation},
  author  = {Wang, Haoyu and He, Haitao and Meng, Qinggang},
  journal = {arXiv preprint arXiv:XXXX.XXXXX},
  year    = {2026}
}
```
