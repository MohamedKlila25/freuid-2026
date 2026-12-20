<div align="center">

# 🪪 FREUID 2026 · Identity Document Fraud Detection

**A frozen DINOv3-Large with LoRA adapters that flags forged identity documents, including document types it has never seen**

🏅 **14th / 269 teams** &nbsp;·&nbsp; 🎯 **final FREUID score 0.287** (lower is better) &nbsp;·&nbsp; IJCAI-ECAI 2026 &nbsp;·&nbsp; [Kaggle competition ↗](https://www.kaggle.com/competitions/the-freuid-challenge-2026-ijcai-ecai)

![Rank](https://img.shields.io/badge/rank-14%20%2F%20269-e03131?style=flat-square)
![DINOv3](https://img.shields.io/badge/DINOv3-Large%20%C2%B7%20ViT--L%2F16-6c8ef5?style=flat-square)
![LoRA](https://img.shields.io/badge/LoRA-r16%20%C2%B7%206.3M%20params-2d333b?style=flat-square)
![Focal](https://img.shields.io/badge/loss-Focal%20%2B%20MixUp-2d333b?style=flat-square)
![LOTO](https://img.shields.io/badge/validation-leave--one--type--out-2d333b?style=flat-square)
![Ensemble](https://img.shields.io/badge/inference-5%20folds%20%C3%97%203%20TTA-2d333b?style=flat-square)
![Docker](https://img.shields.io/badge/Docker-offline%20sandbox-2d333b?style=flat-square)

<br>

<img src="assets/loto_scores.png" width="78%" alt="FREUID score of each fold model on the document type it never saw">
<br><em>each fold model scored on the document type it never saw during training</em>

</div>

---

## TL;DR

> One recipe, five models, each trained with **one document type held out**:
>
> - **Backbone:** DINOv3-Large (ViT-L/16), **frozen**. Its self-supervised features already capture print patterns, compression artefacts and document layout.
> - **Adaptation:** **LoRA** (r = 16) on every attention and MLP layer: **6.29M trainable parameters**, about 2% of the model, plus a single linear head on the CLS token.
> - **Training:** **focal loss** for the hard, subtle frauds, label smoothing and MixUp, and augmentations that **simulate printing and re-photographing** a document.
> - **Validation:** **leave-one-type-out (LOTO)**, because the private test set contains document types absent from training.
>
> At inference the **5 fold models × 3 test-time augmentations** are averaged into one fraud probability. Everything also runs in an **offline Docker container** that follows the organizers' sandbox contract.

## Results

| | FREUID score (lower is better) |
|---|:---:|
| 🏅 **Final private leaderboard, August 2026** | **0.287**, ranked **14th of 269 teams** |
| Public leaderboard | 0.04087 |
| Leave-one-type-out validation (mean of 5 folds) | 0.0069 |

The score combines **AuDET** and **APCER @ 1% BPCER** (see [the metric](#the-freuid-metric)). The final ranking uses the private test set, and the gap between the public score (0.04087) and the private score (0.287) shows how much harder it is.

## Contents

1. [The task](#1--the-task)
2. [Solution at a glance](#2--solution-at-a-glance)
3. [Validation · leave-one-type-out](#3--validation--leave-one-type-out)
4. [Backbone · frozen DINOv3 + LoRA](#4--backbone--frozen-dinov3--lora)
5. [Training recipe](#5--training-recipe)
6. [Inference ensemble](#6--inference-ensemble)
7. [Hyper-parameters](#7--hyper-parameters)
8. [Repository & how to run](#8--repository--how-to-run)
9. [Design notes & lessons](#9--design-notes--lessons)
10. [References](#10--references)

---

## 1 · The task

Each sample is an **image of an identity document**: a photo, a scan, or a printed copy photographed again. The model outputs the probability that the document is **fraudulent** (1) rather than genuine (0).

The training set covers **five document types**:

| country | document |
|---|---|
| Benin | driving licence |
| Egypt | driving licence |
| Guinea | driving licence |
| Mauritius | ID card |
| Mozambique | driving licence |

The hard part is **generalization**: the private test set contains **document types that never appear in training**, and many images went through a **print-and-capture** chain that adds blur, moiré, compression and lighting changes. A model that memorises what one country's licence looks like will fail.

### The FREUID metric

The score (implemented in `compute_freuid`, `train.py`) combines two error rates, where an *attack* is a fraudulent document and a *bona fide* is a genuine one:

- **AuDET**: area under the DET curve (missed frauds vs. false alarms over all thresholds), which measures ranking quality.
- **APCER @ 1% BPCER**: the share of frauds missed when at most **1% of genuine documents** may be flagged, which is the operating point a real system would use.

$$
\text{FREUID} = 1 - \frac{2\,(1-\text{AuDET})\,(1-\text{APCER}_{@1\%})}{(1-\text{AuDET}) + (1-\text{APCER}_{@1\%})}
$$

It is one minus the harmonic mean of the two "goodness" terms: **lower is better**, and a perfect model scores 0.

## 2 · Solution at a glance

<p align="center"><img src="assets/pipeline.png" width="100%" alt="FREUID pipeline: augmentation, frozen DINOv3-L with LoRA, linear head, 5-fold x 3-TTA ensemble"></p>

| stage | what it does |
|---|---|
| **Augment** (train only) | JPEG compression, blur, noise, colour jitter, perspective: the print-and-capture chain |
| **Backbone** | DINOv3-Large, frozen, 448 × 448 input, LoRA on `qkv · proj · fc1 · fc2` in all 24 blocks |
| **Head** | CLS token (1024-d) → `Linear(1024 → 1)` → fraud logit |
| **Loss** | focal loss (α 0.2, γ 2) with label smoothing 0.05 and MixUp |
| **Ensemble** | 5 LOTO fold models × 3 TTA views = 15 probabilities, averaged |

## 3 · Validation · leave-one-type-out

<p align="center"><img src="assets/loto.png" width="92%" alt="Leave-one-type-out cross-validation: each fold holds out one document type"></p>

A random train/validation split would put images of the **same document type** on both sides and report an optimistic score. Instead, scikit-learn's `LeaveOneGroupOut` uses the document type as the group: **each fold trains on four types and validates on the fifth**, which reproduces the real test condition.

Each fold keeps its **best epoch by validation FREUID score** and stops after 4 epochs without improvement. All five fold models are kept for the ensemble.

| held-out type | fold | best epoch | AuDET | APCER @ 1% | **FREUID** |
|---|:---:|:---:|:---:|:---:|:---:|
| Benin driving licence | 0 | 12 | 0.0021 | 0.0132 | **0.0077** |
| Egypt driving licence | 1 | 3 | 0.0019 | 0.0225 | **0.0123** |
| Guinea driving licence | 2 | 12 | 0.0001 | 0.0011 | **0.0006** |
| Mauritius ID card | 3 | 11 | 0.0000 | 0.0002 | **0.0001** |
| Mozambique driving licence | 4 | 4 | 0.0016 | 0.0259 | **0.0139** |
| **mean** | | | | | **0.0069** |

*Values are read from the saved fold checkpoints.* The public leaderboard score (**0.04087**) is about 6× the LOTO mean, and the final private score (**0.287**, 14th of 269) is much higher again: new document types **combined with** print-and-capture are far harder than a held-out type from the training distribution.

## 4 · Backbone · frozen DINOv3 + LoRA

<p align="center"><img src="assets/lora.png" width="88%" alt="LoRA: frozen weight W plus a trainable low-rank update B·A"></p>

**Why DINOv3.** It is a self-supervised Vision Transformer. Its patch features encode **local forensic traces** (halftone patterns, JPEG blocking, moiré) as well as the **global structure** of a document, which makes it a strong starting point for documents it was never trained on.

**Why LoRA instead of full fine-tuning.** Fine-tuning all ~300M weights on a small dataset tends to overwrite exactly the general features that make the backbone transfer. LoRA keeps every pretrained weight frozen and learns a **low-rank update** next to it:

$$
h = W x + \frac{\alpha}{r}\, B A x, \qquad r = 16,\ \alpha = 32
$$

- `A` (r × d) is randomly initialised and `B` (d′ × r) starts at **zero**, so training starts exactly from the pretrained model.
- Adapters sit on `qkv`, `proj`, `fc1` and `fc2` in **all 24 blocks**: 96 adapted layers, **6.29M trainable parameters (≈ 2%)**.
- Each checkpoint stores **only the LoRA matrices and the head** (~25 MB), not the frozen backbone.

### Architecture

```
image 448×448 ──► DINOv3-Large (frozen + LoRA) ──► CLS token (1024) ──► Linear(1024 → 1) ──► sigmoid ──► P(fraud)
```

The head is deliberately a **single linear layer**, with no MLP and no dropout, so that almost all the capacity sits in the adapted backbone.

## 5 · Training recipe

### Loss

- **Focal loss** ([Lin et al., 2017](https://arxiv.org/abs/1708.02002)), α = 0.2, γ = 2.0: easy, confidently classified images contribute little, so learning concentrates on the **subtle forgeries**.
- **Label smoothing** 0.05, so targets are 0.05 / 0.95 rather than 0 / 1.
- **MixUp** (α = 0.4) on 30% of the batches: two images and their labels are blended.

$$
\mathcal{L}_{\text{focal}} = -\,\alpha_t\,(1 - p_t)^{\gamma}\,\log p_t
$$

### Augmentations: simulate print and capture

| augmentation | setting | probability | simulates |
|---|---|:---:|---|
| JPEG compression | quality 40–90 | 0.5 | codec artefacts after re-capture |
| motion or Gaussian blur | kernel ≤ 5 | 0.3 | camera shake, scanner blur |
| Gaussian noise | std 0.01–0.06 | 0.3 | sensor noise |
| brightness / contrast | ± 25% | 0.4 | lighting |
| colour jitter | b 0.15 · c 0.15 · s 0.1 · h 0.02 | 0.3 | white balance, printer colours |
| affine | rotate ± 6°, scale 0.94–1.06, shear ± 2° | 0.4 | document placement |
| perspective | scale 0.02–0.05 | 0.3 | off-angle photos |
| horizontal flip | | 0.5 | orientation invariance |

Validation images are only resized and normalised.

### Optimisation

- AdamW (lr 2e-5, weight decay 0.01) on the LoRA and head parameters only
- OneCycleLR with cosine annealing and one warm-up epoch
- gradient clipping at 1.0, **bfloat16** autocast, batch size 16
- up to 20 epochs per fold, early stopping (patience 4), seed 342

## 6 · Inference ensemble

Each test image is scored **15 times**: by each of the **5 fold models**, on **3 views**:

| view | transform |
|---|---|
| original | resize 448 × 448 |
| flip | horizontal flip |
| brightness | random brightness / contrast ± 15% |

The 15 sigmoid probabilities are **averaged**. Each fold model has seen a different set of four document types, so their errors on a new type are partly independent, and averaging them is more robust than any single fold.

## 7 · Hyper-parameters

| | value |
|---|---|
| backbone | DINOv3-Large (ViT-L/16), frozen, CLS token 1024-d |
| input size | 448 × 448 |
| LoRA | r 16 · α 32 · dropout 0.05 · `qkv, proj, fc1, fc2` × 24 blocks |
| trainable parameters | 6.29M (LoRA) + 1,025 (head) |
| loss | focal α 0.2 · γ 2.0, label smoothing 0.05 |
| MixUp | α 0.4, on 30% of batches |
| optimizer | AdamW, lr 2e-5, weight decay 0.01 |
| schedule | OneCycleLR, cosine, 1 warm-up epoch |
| batch size | 16 (train) · 128 (inference) |
| epochs / patience | 20 / 4 |
| precision | bfloat16 autocast |
| validation | leave-one-type-out, 5 folds |
| ensemble | 5 folds × 3 TTA |
| seed | 342 |
| hardware | 1 × NVIDIA RTX PRO 6000 Blackwell (96 GB), about 8–10 h for the 5 folds |

## 8 · Repository & how to run

```
.
├── train.py                      LOTO training: one LoRA model per held-out document type
├── inference.py                  Kaggle inference on public + private test images
├── requirements.txt
├── FREUID_Technical_Report.pdf   4-page technical report
├── checkpoints/
│   └── best_fold{0..4}.pt        LoRA + head weights for each fold (~25 MB each)
├── docker/
│   ├── Dockerfile                offline inference container (--network none)
│   ├── prepare_submission.py     entrypoint: /data → /submissions/submission.csv
│   └── requirements.txt
└── assets/                       figures used in this README
```

### Train and predict on Kaggle

```bash
pip install -r requirements.txt

# 1 · train the 5 LOTO folds        → best_fold{0..4}.pt
python train.py

# 2 · score public + private test   → submission_full.csv
python inference.py
```

The backbone is loaded offline from the Kaggle dataset [`lizhiyaya/dinov3-large`](https://www.kaggle.com/datasets/lizhiyaya/dinov3-large) through `transformers.AutoModel` (a `TimmWrapperModel`), so you need `transformers` and `timm` versions that support DINOv3.

> The scripts use Kaggle `/kaggle/input/...` paths. Change the `Config` class at the top of each file to run elsewhere.

### Docker · organizer sandbox

The container runs **fully offline** and reads a flat folder of images (no CSV).

```
docker/
├── backbone/   ← DINOv3-Large files (Kaggle: lizhiyaya/dinov3-large)
└── weights/    ← best_fold0.pt … best_fold4.pt
```

```bash
cd docker
docker build -t freuid-repro:local .

docker run --rm --network none --gpus all \
  -v /path/to/test/images:/data:ro \
  -v "$(pwd)/out:/submissions" \
  freuid-repro:local
```

`out/submission.csv` has one row per image: `id` is the file name without its extension, `label` is the fraud probability.

```
id,label
3f49e6921f3f4b10910738f7e9b476f3,0.8712
c39d1c24d46a44a088991ddc7a072b7c,0.0234
```

Supported formats: `.jpg .jpeg .png .webp .bmp .tif .tiff`.

## 9 · Design notes & lessons

- **Validate the way you will be tested.** The test set has unseen document types, so the only honest validation holds out whole types. A random split would have hidden the real difficulty.
- **Freeze the backbone, adapt cheaply.** With few training documents, LoRA keeps DINOv3's general forensic features intact while still specialising it. Only 2% of the weights move.
- **Each fold needs its own early stopping.** The best epochs range from **3 to 12** across folds: one global epoch count would over-train some folds and under-train others.
- **Augment the capture chain, not just the image.** Compression, blur, noise and perspective reproduce what happens when a document is printed and photographed again, which is where most test images come from.
- **The remaining gap is the distribution shift.** The LOTO mean (0.0069), the public score (0.04087) and the final private score (0.287) get worse at each step. Held-out types from the training distribution are much easier than new types *combined with* print-and-capture, so that combination is where further gains would come from.
- **An auxiliary document-type head is implemented but switched off** (`USE_DUAL = False`). Predicting the document type risks teaching the model the very type-specific cues that LOTO is meant to discourage.

## 10 · References

- O. Siméoni et al., *DINOv3*, Meta AI, 2025: [arXiv:2508.10104](https://arxiv.org/abs/2508.10104)
- *DINOv3 for Forensics: DINOv3 Beats Specialized Detectors*, 2026: [arXiv:2604.16083](https://arxiv.org/abs/2604.16083)
- *DFF-Adapter: Fine-Grained DINO Tuning with Dual Supervision for Face Forgery Detection*, AAAI 2025: [arXiv:2511.12107](https://arxiv.org/abs/2511.12107)
- *Can Foundation Models Generalise the PAD Capabilities on ID Cards?*, 2025: [arXiv:2506.05263](https://arxiv.org/abs/2506.05263)
- *PAD-IDCard 2024: First Competition on Presentation Attack Detection on ID Cards*, IJCB 2024: [arXiv:2409.00372](https://arxiv.org/abs/2409.00372)
- E. Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, ICLR 2022: [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
- T.-Y. Lin et al., *Focal Loss for Dense Object Detection*, ICCV 2017: [arXiv:1708.02002](https://arxiv.org/abs/1708.02002)

---

<div align="center">
<sub>Code under the MIT license (see <code>LICENSE</code>). DINOv3 weights are distributed by Meta AI under their own license. No external identity-document data, synthetic data or pseudo-labels were used.</sub>
</div>
