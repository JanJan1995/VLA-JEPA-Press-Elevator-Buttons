# EE-space / V-JEPA 2.1 training template

This branch preserves the historical EE-space implementation from local commit `ac0d75b`. It is V-JEPA **2.1**, not 2.0, and does not include the later joint-space / trained RTC changes from main.

Only `workspace/template/` is published. Copy it to `workspace/my_ee_experiment/` before editing; other local workspace directories, weights, generated data and logs remain ignored.

## Model and example settings

- Absolute end-effector pose: 3 position values plus a 6D rotation representation (`observation.ee_state`, 9D state/action).
- H7, future offsets 1,4,7,10,13,16,19 at the dataset frame rate; two camera views (up/wrist), 384 letterboxing.
- V-JEPA 2.1 encoder and Qwen3-VL-2B; corrected predictor RoPE.
- Example: two GPUs 0/1, batch16 × GA4 × 2 = 128, two epochs, 10% episode-level evaluation split.
- Three-class state-aware stage head. No trained RTC or later stage-to-action conditioning changes.
- Historical RA-BC: numeric `kappa: 0.08` is an example to recompute for your data. This branch does not support main's `kappa: auto` or virtual 46-frame progress extension.
- Historical `final_pose_hold` extends eligible successful terminal samples by at most 14 frames. Review success annotations and phase conventions before enabling it for another task.

## Local preparation

Replace all `/path/to/` and `EDIT_ME` entries in `train.yaml`: data/model/output directories, progress file, success labels and keep-range annotations. Match camera names, units and feature schema. Choose an unused output run_id. Provide original SARM sidecars separately; this template does not infer or fabricate annotations.

```bash
cp -r workspace/template workspace/my_ee_experiment
conda activate vla-jepa
bash workspace/my_ee_experiment/train.sh
```

The default command only validates data and creates ignored `preparation/` configs/statistics. It computes the step budget from the loaded train split. Exact epoch budgeting rejects incompatible batch/GA/epoch combinations; review settings rather than silently truncating samples. Historical private recipes referenced by tests/docs are intentionally not published.

GPU training on this cluster requires `ssh H200`. After inspecting the plan and confirming GPU availability, use tmux and run `bash workspace/my_ee_experiment/train.sh --execute` there. H200 is offline; W&B is disabled by default. This publication has not started training or moved a robot.

To enable the publication history guard in another clone, run `git config core.hooksPath .githooks`. Do not push old local history that includes excluded workspace files.
