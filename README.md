# LOOM-HAZ

Code for the paper **"LOOM-HAZ: Time-to-Collision-Guided Discrete-Time Survival Modeling for Calibrated Collision Anticipation in Autonomous Vehicles"** by Rashedul Arefin Ifty and Nasif Shahriar Ifaz (submitted to IEEE Access).

LOOM-HAZ predicts the cumulative distribution of the time until a collision over a horizon of three seconds from dashcam video. It combines:
- time-to-collision (TTC) features of tracked traffic participants;
- a TTC-guided crop that directs a second pass of the video backbone to the agent with the highest collision-course indicator;
- a discrete-time survival model with right-censoring and a temporal-difference consistency loss.

## Repository structure

| Path | Content |
|---|---|
| `kaggle/bundle/preprocess.py` | Video decoding at 10 frames per second, YOLO11s detection, ByteTrack tracking, ego-motion features, TTC features, pooled V-JEPA 2 features, RoI-pooled features and crop features |
| `kaggle/bundle/loomhaz/looming.py` | TTC features and the collision-course indicator |
| `kaggle/bundle/loomhaz/model.py` | Fusion transformer and agent-wise discrete-time hazard head |
| `kaggle/bundle/loomhaz/survival.py` | Censored negative log-likelihood, TD consistency loss, survival and incidence functions |
| `kaggle/bundle/train_head.py` | Training and evaluation of LOOM-HAZ and the baseline heads B1 to B7 on frozen backbone features |
| `kaggle/bundle/finetune.py` | Partial and full fine-tuning of the backbone (including the BADAS-Open training protocol) |
| `kaggle/bundle/evaluate.py`, `evalproto.py` | Official Nexar metric, UString AP and mTTA, metrics at a bounded false-positive rate, C-index, ECE |
| `kaggle/bundle/bench_latency.py` | Latency, parameter and FLOP measurements on a single GPU |
| `kaggle/bundle/splits/ccd_split.json` | Random 80/20 split of CCD used in the paper |
| `src/score_nexar_test.py` | Scoring of stored predictions with the official Nexar metric |
| `src/paper_numbers.py`, `src/paper_figures.py` | Regeneration of all tables, statistics and figures of the paper from stored predictions |
| `src/collect.py`, `src/stats.py` | Aggregation over seeds and paired statistical tests |
| `src/make_*.py`, `jobs/` | Experiment configurations and job lists |
| `tests/` | Unit tests for the survival losses, the evaluation code and utilities |
| `results/nexar_test/` | Per-video scores of every run on the Nexar test set (`id,score`) and `scores_by_run.csv` |
| `results/paper_numbers.json` | All numbers reported in the paper, including bootstrap confidence intervals |

## Data

The datasets are not redistributed. Obtain them from their authors:
- **Nexar collision dataset:** Moura and Zvitia, Hugging Face, 2025, https://huggingface.co/datasets/nexar-ai/nexar_collision_prediction (use under its license, with attribution). The test labels are released by the dataset authors and were used only for evaluation.
- **DAD:** Chan et al., "Anticipating Accidents in Dashcam Videos," ACCV 2016.
- **CCD:** Bao et al., "Uncertainty-based Traffic Accident Anticipation with Spatio-Temporal Relational Learning," ACM MM 2020.

## Requirements

Python 3.10 or later; see `requirements.txt`. The experiments were run on NVIDIA T4 GPUs with mixed precision.

## Reproducing the paper

1. **Preprocessing:** run `kaggle/bundle/preprocess.py` for each dataset (`--dataset nexar_train | nexar_test | dad | ccd`; add `--extras` for the RoI-pooled and crop features).
2. **Frozen backbone:** train the heads with `kaggle/bundle/train_head.py` (`--protocol nexar_cv | nexar_full | dad | ccd | cross`, `--method loomhaz | b1_probe | ... | b7_dsta`).
3. **Fine-tuning:** use `kaggle/bundle/finetune.py`; the configurations of the paper are listed in `src/make_tre_jobs.py`.
4. **Scoring:** score the Nexar runs with `python src/score_nexar_test.py <solution.csv> <run directories>`.
5. **Tables and figures:** regenerate them with `python src/paper_numbers.py` and `python src/paper_figures.py`.

## Citation

```
@article{ifty2026loomhaz,
  author  = {Ifty, Rashedul Arefin and Ifaz, Nasif Shahriar},
  title   = {{LOOM-HAZ}: Time-to-Collision-Guided Discrete-Time Survival Modeling for Calibrated Collision Anticipation in Autonomous Vehicles},
  journal = {IEEE Access},
  note    = {Submitted},
  year    = {2026}
}
```
