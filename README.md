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
[![hf](https://img.shields.io/badge/Critics-Hugging_Face-FF9D00?logo=huggingface&logoColor=white)](https://huggingface.co/HYWWWWWWW/ArbiterVLN)

</div>

## 🧭 About

ArbiterVLN improves a frozen VLN policy at test time through bounded arbitration.

<p align="center">
  <img src="assets/framework.png" width="100%" alt="Overview of ArbiterVLN">
</p>

At each decision step, the action chunk proposed by the **frozen** policy competes against a small library of alternative chunks.
Two trained critics evaluate the candidates:

- **Move Critic**: a small language model that receives the same instruction and observations as the policy, together with the policy's hidden states, and estimates how many actions would remain to the goal after each candidate move.
- **Stop Critic**: predicts the probability that stopping at the current position would succeed.

ArbiterVLN uses the policy's likelihoods as a prior. The critics may raise or lower each candidate's likelihood only within a **bounded range**, so a choice that clearly leads the others is never overturned.
Both critics are trained on the policy's own trajectories from only 7,705 episodes, a quarter of the R2R-CE and RxR-CE training sets.
The bound for each policy is set from the same percentile of its own score gaps.

## 📈 Results

Val-unseen splits of R2R-CE and RxR-CE (English).

| Method | R2R-CE SR↑ | R2R-CE SPL↑ | RxR-CE SR↑ | RxR-CE SPL↑ |
|---|---|---|---|---|
| Uni-NaVid | 52.8 | 48.6 | 56.1 | 44.5 |
| **Uni-NaVid + ArbiterVLN** | **55.2** | **50.4** | **58.0** | **46.9** |
| StreamVLN | 56.8 | 50.6 | 54.6 | 45.8 |
| **StreamVLN + ArbiterVLN** | **61.2** | **53.8** | **58.1** | **47.7** |
| CorrectNav | 65.4 | 62.3 | 69.8 | 62.3 |
| **CorrectNav + ArbiterVLN** | **68.0** | **63.8** | **72.9** | **64.1** |

## 🗂️ Code Structure

```
arbitervln/            bounded arbitration rule, Move Critic, Stop Critic, critic datasets, alpha calibration
policies/              one directory per policy: setup script, our files, pipeline scripts
episodes/              training episodes of the critics
tools/                 data preparation and significance tests
```

## ⚙️ Getting Started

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
    Without access to Hugging Face, set `ARBITERVLN_QWEN` to a local copy of
    [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B).

3. **Set up the policies**

    Each setup script downloads the policy's official code and adds our files to it:
    ```bash
    bash policies/streamvln/setup.sh     # -> third_party/StreamVLN
    bash policies/correctnav/setup.sh    # -> third_party/CorrectNav
    bash policies/uninavid/setup.sh      # -> third_party/NaVid-VLN-CE, third_party/Uni-NaVid
    ```
    Then build each policy's environment as its own README describes:
    [StreamVLN](https://github.com/OpenRobotLab/StreamVLN),
    [CorrectNav](https://github.com/owlet914/CorrectNav),
    [NaVid-VLN-CE](https://github.com/jzhzhang/NaVid-VLN-CE). Run each policy's scripts in its own environment.

## 💾 Data Preparation

1. **Scene Datasets**: download the MP3D scenes from the [official project page](https://niessner.github.io/Matterport/)
   and place them under `data/scene_datasets/mp3d/`.

2. **VLN-CE Episodes**: download the [VLN-CE](https://github.com/jacobkrantz/VLN-CE) episodes
   [R2R_VLNCE_v1-3](https://drive.google.com/file/d/1T9SjqZWyR2PCLSXYkFckfDeIs6Un0Rjm/view) and
   [RxR_VLNCE_v0](https://drive.google.com/file/d/145xzLjxBaNTbVgBfQ8e9EsBAV8W-SM0t/view), and extract them into
   `data/datasets/`.

3. **RxR-CE English**: write the English guide episodes of each split:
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

## 📦 Model Zoo

The policies use their official checkpoints:

| Policy | Checkpoint | Location (or set `CHECKPOINT`) |
|---|---|---|
| StreamVLN | [StreamVLN_Video_qwen_1_5_r2r_rxr_envdrop_scalevln_v1_3](https://huggingface.co/mengwei0427/StreamVLN_Video_qwen_1_5_r2r_rxr_envdrop_scalevln_v1_3) | `third_party/StreamVLN/checkpoints/` |
| CorrectNav | `checkpoint-1400` (download link in the [CorrectNav README](https://github.com/owlet914/CorrectNav)) | `third_party/CorrectNav/checkpoints/` |
| Uni-NaVid | [uninavid-7b-full-224-video-fps-1-grid-2](https://huggingface.co/Jzzhang/Uni-NaVid) and `eva_vit_g.pth` (link in the [Uni-NaVid README](https://github.com/jzhzhang/Uni-NaVid)) | `third_party/NaVid-VLN-CE/model_zoo/` |

The trained critics are on [Hugging Face](https://huggingface.co/HYWWWWWWW/ArbiterVLN). Download them into `critics/`,
where the scripts read them:

```bash
hf download HYWWWWWWW/ArbiterVLN --local-dir critics
```

## 🧪 Evaluation

```bash
bash policies/streamvln/scripts/eval.sh r2r              # StreamVLN + ArbiterVLN on R2R-CE (or rxr)
MODE=none bash policies/streamvln/scripts/eval.sh r2r    # StreamVLN alone
```

Replace `streamvln` by `correctnav` or `uninavid` for the other policies. Each run uses every visible GPU and writes
`summary.txt` (SR, SPL, OS, NE) and a log of every decision to `runs/<policy>/`. The other settings are listed at the
top of `policies/lib.sh`.

## 🏋️ Training

The critics are trained on the policy's own rollouts. For StreamVLN (likewise `correctnav`, `uninavid`):

```bash
bash policies/streamvln/scripts/collect.sh
bash policies/streamvln/scripts/build_critic_data.sh
bash policies/streamvln/scripts/train_critics.sh
```

1. **Collect**: the policy runs on the training episodes in `episodes/`. At 20% of the calls a random library move is
   executed instead of the policy's chunk, so that off-path states are visited.
2. **Critic datasets**: the policy's hidden states, its own encodings of the views, and the labels.
3. **Train**: the Move Critic from Qwen3.5-0.8B for 3 epochs on 4 GPUs, the Stop Critic on the CPU, and α from the
   policy's likelihood gaps.

Policy-specific notes are in each policy's README: [StreamVLN](policies/streamvln/README.md),
[CorrectNav](policies/correctnav/README.md), [Uni-NaVid](policies/uninavid/README.md).

## 📜 Citation

If you find our work helpful, please consider citing:

```bibtex
@article{wang2026arbitervln,
  title   = {ArbiterVLN: Bounded Test-Time Arbitration for Vision-and-Language Navigation},
  author  = {Wang, Haoyu and He, Haitao and Meng, Qinggang},
  journal = {arXiv preprint arXiv:2612.01567},
  year    = {2026}
}
```

## ⚖️ License

The code is released under the [MIT License](LICENSE). The files in `policies/streamvln/` modify StreamVLN and follow its
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) license. The critics are released under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).

## 🙏 Acknowledgements

ArbiterVLN builds on [StreamVLN](https://github.com/OpenRobotLab/StreamVLN),
[CorrectNav](https://github.com/owlet914/CorrectNav), [Uni-NaVid](https://github.com/jzhzhang/Uni-NaVid),
[NaVid-VLN-CE](https://github.com/jzhzhang/NaVid-VLN-CE), [VLN-CE](https://github.com/jacobkrantz/VLN-CE),
[Habitat](https://github.com/facebookresearch/habitat-lab) and [Qwen3.5](https://huggingface.co/Qwen/Qwen3.5-0.8B).
