<br>
<p align="center">
<h1 align="center"><strong>ArbiterVLN: Bounded Test-Time Arbitration for Vision-and-Language Navigation</strong></h1>
  <p align="center">
    <strong>Haoyu Wang</strong><sup>1</sup>&emsp;
    <strong>Haitao He</strong><sup>2</sup>&emsp;
    <strong>Qinggang Meng</strong><sup>1</sup>
    <br>
    <sup>1</sup>Department of Computer Science, Loughborough University, United Kingdom
    <br>
    <sup>2</sup>School of Architecture, Building, and Civil Engineering, Loughborough University, United Kingdom
  </p>
</p>

<div id="top" align="center">

[![arxiv](https://img.shields.io/badge/arXiv-2612.01567-red?logo=arxiv)](https://arxiv.org/abs/2612.01567)
![hf](https://img.shields.io/badge/Critics-coming_soon-FF9D00?logo=huggingface&logoColor=white)

</div>

## 🏠 About

A frozen VLN policy can stop too early or take a wrong turn when it follows its own top choice.
ArbiterVLN adds critics that check the policy's candidate actions: they reject premature stops and correct wrong moves,
overriding the policy only when its preference is weak.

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

## 📊 Results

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

## 📂 Code Structure

ArbiterVLN runs on top of each policy's own repository. This repository holds the policy-agnostic part and, for each
policy, a setup script that clones the policy at the commit we used, applies a small patch and adds our files.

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
  lib.sh                 shared by the pipeline scripts of all policies
  streamvln/  correctnav/  uninavid/      setup script, patch, added files, pipeline scripts, README
episodes/                training episodes of the critics: R2R-CE 2,705, RxR-CE English 5,000 (the same for all policies)
tools/                   RxR-CE English episodes; paired McNemar test and bootstrap confidence interval between two runs
```

Each policy keeps its own environment. The Move Critic runs in a separate one and serves the policy processes over a
Unix socket.

## 🛠 Getting Started

We test under the following environments:

| Environment | Python | Main packages |
|---|---|---|
| Critics (`arbitervln`) | 3.11 | PyTorch 2.9.1, transformers 5.22.0, flash-linear-attention 0.6.0 |
| StreamVLN | 3.9 | PyTorch 2.1.2, habitat-sim 0.2.4, habitat-lab 0.2.4 |
| CorrectNav | 3.10 | PyTorch 2.1.2, habitat-sim 0.3.3, habitat-lab 0.3.1 |
| Uni-NaVid | 3.8 | PyTorch 2.0.1, habitat-sim 0.1.7, habitat-lab 0.1.7 |

1. **Clone this repository**
    ```bash
    git clone https://github.com/HYW1083/ArbiterVLN.git
    cd ArbiterVLN
    ```

2. **Create the critic environment**
    ```bash
    conda create -n arbitervln python=3.11 -y
    conda activate arbitervln
    pip install -r requirements-critic.txt
    ```
    The Move Critic starts from [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B). Set `ARBITERVLN_QWEN` to a
    local copy if the machine has no access to Hugging Face.

3. **Set up the policies**

    Each setup script clones the official repository at the commit used in the paper, applies our patch, copies our
    files into it and links its `data/` to the `data/` of this repository:
    ```bash
    bash policies/streamvln/setup.sh     # third_party/StreamVLN (e188b08)
    bash policies/correctnav/setup.sh    # third_party/CorrectNav (f719e7f)
    bash policies/uninavid/setup.sh      # third_party/NaVid-VLN-CE (ce2f804) + third_party/Uni-NaVid (79ef5ea)
    ```
    Then build each policy's environment as its own README describes:
    [StreamVLN](https://github.com/OpenRobotLab/StreamVLN),
    [CorrectNav](https://github.com/owlet914/CorrectNav),
    [NaVid-VLN-CE](https://github.com/jzhzhang/NaVid-VLN-CE).
    ArbiterVLN adds no package to them; the scripts put this repository on `PYTHONPATH`.

4. **Point the scripts at the environments**
    ```bash
    export CRITIC_PY=/path/to/envs/arbitervln/bin/python
    export POLICY_PY=/path/to/envs/<policy>/bin/python    # the environment of the policy you run
    ```

## 📁 Data Preparation

1. **Scene Datasets**: download the MP3D scenes from the [official project page](https://niessner.github.io/Matterport/)
   and place them under `data/scene_datasets/mp3d/`.

2. **VLN-CE Episodes**: download the [VLN-CE](https://github.com/jacobkrantz/VLN-CE) episodes
   [R2R_VLNCE_v1-3](https://drive.google.com/file/d/1T9SjqZWyR2PCLSXYkFckfDeIs6Un0Rjm/view) and
   [RxR_VLNCE_v0](https://drive.google.com/file/d/145xzLjxBaNTbVgBfQ8e9EsBAV8W-SM0t/view), and extract them into
   `data/datasets/`.

3. **RxR-CE English**: StreamVLN and CorrectNav read the English guide episodes from one file per split:
    ```bash
    python tools/prepare_rxr_en.py --split train
    python tools/prepare_rxr_en.py --split val_unseen
    ```

Your final folder structure should look like this:

```bash
data/
├── datasets/
│   ├── R2R_VLNCE_v1-3/
│   │   ├── train/
│   │   │   └── train.json.gz
│   │   └── val_unseen/
│   │       └── val_unseen.json.gz
│   └── RxR_VLNCE_v0/
│       ├── train/
│       │   ├── train_guide.json.gz
│       │   ├── train_guide_en.json.gz        # prepare_rxr_en.py
│       │   └── ...
│       └── val_unseen/
│           ├── val_unseen_guide.json.gz
│           ├── val_unseen_guide_gt.json.gz
│           ├── val_unseen_guide_en.json.gz   # prepare_rxr_en.py
│           └── ...
└── scene_datasets/
    └── mp3d/
        ├── 17DRP5sb8fy/
        ├── 1LXtFkjw3qL/
        └── ...
```

## 🏆 Model Zoo

ArbiterVLN keeps the official checkpoint of each policy frozen:

| Policy | Checkpoint | Location (or set `CHECKPOINT`) |
|---|---|---|
| StreamVLN | [StreamVLN_Video_qwen_1_5_r2r_rxr_envdrop_scalevln_v1_3](https://huggingface.co/mengwei0427/StreamVLN_Video_qwen_1_5_r2r_rxr_envdrop_scalevln_v1_3) | `third_party/StreamVLN/checkpoints/` |
| CorrectNav | `checkpoint-1400` (download link in the [CorrectNav README](https://github.com/owlet914/CorrectNav)) | `third_party/CorrectNav/checkpoints/` |
| Uni-NaVid | [uninavid-7b-full-224-video-fps-1-grid-2](https://huggingface.co/Jzzhang/Uni-NaVid) and `eva_vit_g.pth` (link in the [Uni-NaVid README](https://github.com/jzhzhang/Uni-NaVid)) | `third_party/NaVid-VLN-CE/model_zoo/` |

The trained critics will be released on Hugging Face. The scripts read them from `critics/<policy>/move/best.pt` (with
its `model_config.json`) and `critics/<policy>/stop_critic.pt`, or from `MOVE_CRITIC` and `STOP_CRITIC`.

| Policy | Policy state z | α | Move Critic training |
|---|---|---|---|
| StreamVLN | layer 24 | 1.733 | 3 epochs (fold 0 held out) + 1 epoch on all scenes |
| CorrectNav | layer 24 | 4.173 | 3 epochs on all scenes |
| Uni-NaVid | layer 16 | 0.836 | 3 epochs on all scenes |

## 🤖 Evaluation

The three policies share the same scripts and options. Replace `r2r` by `rxr` for RxR-CE.

```bash
GPUS="0 1 2 3" PROCS_PER_GPU=3 bash policies/streamvln/scripts/eval.sh r2r
GPUS="0 1 2 3" PROCS_PER_GPU=3 bash policies/correctnav/scripts/eval.sh r2r
GPUS="0 1 2 3" PROCS_PER_GPU=2 bash policies/uninavid/scripts/eval.sh r2r
```

In the default `critic` mode, the script first starts the Move Critic server and then the policy processes. Each run
writes `summary.txt` (SR, SPL, OS, NE) and logs every decision: the candidates, their log-likelihoods, the critics'
costs and STOP probabilities, and the chosen candidate. A policy process takes about 22 GB (StreamVLN, CorrectNav) or
24–30 GB (Uni-NaVid), and a Move Critic server about 6 GB.

A server answers one request at a time, in 60–90 ms. With 12 processes, StreamVLN and CorrectNav call the critic about
5–7 times per second, so a single server is busy 40% of the time and costs about 1% in speed. Uni-NaVid calls it about 16
times per second, more than one server can answer, so it runs one server per GPU.

| Variable | Default | Meaning |
|---|---|---|
| `GPUS` | `0` | GPU ids, e.g. `"0 1 2 3"` |
| `PROCS_PER_GPU` | `1` | policy processes per GPU (evaluation and collect) |
| `CRITIC_SERVERS` | `one` (Uni-NaVid: `per_gpu`) | `one` Move Critic server on the first GPU for all processes, or one server `per_gpu` |
| `MODE` | `critic` | `critic` (ArbiterVLN), `none` (the policy alone) or `oracle` (privileged oracle costs, an upper bound) |
| `ALPHA` | the paper's | the arbitration bound |
| `EPISODES` | | a file of episode ids: evaluate (or collect) only these episodes |
| `OUT` | `runs/<policy>/<dataset>_val_unseen_<mode>` | output directory |
| `BASELINE` | | a run directory of the same split: adds the paired McNemar test (`tools/paired_test.py`) |
| `MOVE_CRITIC`, `STOP_CRITIC` | `critics/<policy>/…` | the trained critics |
| `POLICY_DIR`, `CHECKPOINT` | `third_party/…` | the policy checkout and checkpoint |
| `VLN_DATA`, `RUNS`, `CRITICS` | `data`, `runs/<policy>`, `critics/<policy>` | data, outputs and trained critics |

For the ablation of the bound, `ARBITER_FUSION=linear ARBITER_LAMBDA=<λ>` replaces the bounded rule by the unbounded
`log p + λ·A`.

## 🚀 Training

The critics are trained on the policy's own rollouts. The commands are the same for every policy:

```bash
POLICY=streamvln     # or correctnav, uninavid
GPUS="0 1 2 3" PROCS_PER_GPU=2 bash policies/$POLICY/scripts/collect.sh
GPUS="0 1 2 3" bash policies/$POLICY/scripts/build_critic_data.sh
GPUS="0 1 2 3" bash policies/$POLICY/scripts/train_critics.sh
```

1. **Collect** (`runs/<policy>/collect/{r2r,rxr}`): the policy runs on the training episodes in `episodes/` and logs, at
   every call, its hidden states and the oracle costs of all candidates. At 20% of the calls a random library move is
   executed instead of the policy's chunk, so that off-path states are visited.
2. **Critic datasets** (`runs/<policy>/critic_data/{r2r,rxr}`): the policy's hidden states, its own encodings of the
   views and the labels. One worker per GPU encodes the views.
3. **Train** (`critics/<policy>`): the Move Critic on every GPU of `GPUS` and the Stop Critic on the CPU. The script
   then calibrates α: half the 0.8-quantile of the policy's top-1 minus top-2 log-likelihood over the collects.

`collect.sh` and `build_critic_data.sh` take `r2r` or `rxr` to process one dataset only. `TRAIN_ARGS` passes extra
arguments to `arbitervln.move_critic.train`, e.g. `"--save_every 2000 --resume"` for a restartable run. Policy-specific
notes are in each policy's README: [StreamVLN](policies/streamvln/README.md), [CorrectNav](policies/correctnav/README.md),
[Uni-NaVid](policies/uninavid/README.md).

## 📝 TODO List

- ✅ Release the [arXiv paper](https://arxiv.org/abs/2612.01567) (Dec. 1, 2026)
- ✅ Release the code: critics, bounded arbitration, StreamVLN / CorrectNav / Uni-NaVid integration
- ⬜ Release the trained critics on Hugging Face

## 🔗 Citation

If you find our work helpful, please consider citing:

```bibtex
@article{wang2026arbitervln,
  title   = {ArbiterVLN: Bounded Test-Time Arbitration for Vision-and-Language Navigation},
  author  = {Wang, Haoyu and He, Haitao and Meng, Qinggang},
  journal = {arXiv preprint arXiv:2612.01567},
  year    = {2026}
}
```

## 👏 Acknowledgements

ArbiterVLN builds on [StreamVLN](https://github.com/OpenRobotLab/StreamVLN),
[CorrectNav](https://github.com/owlet914/CorrectNav), [Uni-NaVid](https://github.com/jzhzhang/Uni-NaVid),
[NaVid-VLN-CE](https://github.com/jzhzhang/NaVid-VLN-CE), [VLN-CE](https://github.com/jacobkrantz/VLN-CE),
[Habitat](https://github.com/facebookresearch/habitat-lab) and [Qwen3.5](https://huggingface.co/Qwen/Qwen3.5-0.8B).
