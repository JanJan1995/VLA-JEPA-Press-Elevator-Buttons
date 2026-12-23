# Joint-space trained RTC training template

Only this directory is published from `workspace/`. Copy it to a new local experiment directory; other workspace contents and generated artifacts are ignored by Git.

```bash
cp -r workspace/template workspace/my_experiment
```

This example uses V-JEPA 2.1, Qwen3-VL-2B, five active joints (J1–J4/J6; J5 fixed to zero), H16, stride 3, offset 1, RTC prefix K=0..5, and RA-BC with virtual terminal padding. It is a configuration template, not a trained model.

## Configure local inputs

Edit the copied `train.yaml`:

- Replace every `/path/to/` path and `template.dataset_name: EDIT_ME`.
- Supply a LeRobot v3 dataset, pretrained model directories, and an output directory outside the repository. Use a unique `run_id` for each run.
- Provide `stage_labels.parquet`: contiguous `index`, `episode_index`, `frame_index`, and zero-based `stage_dense` (0/1/2).
- Provide original boundary-derived progress with the same identities and `progress_dense`. For each episode of L frames, interpolate knots `[0,b1,b2,L-1]` to `[0,c1,c2,1]`, where c1/c2 are cumulative `phase_proportions`. Do not pre-extend this input: the loader applies the virtual tail once.
- Supply a boundary CSV with `episode,length,b1,b2`; the example proportions are inherited from the Borong three-phase recipe and must be reviewed for a new task.
- Confirm feature order, units, camera names, phase count, GPU index, and model provenance. The example assumes source degrees converted to radians and absolute joint-position targets.

The tail length is `offset + (H-1)*stride = 46`. Repeat-last targets participate in action loss; the final phase's progress endpoint moves to `L-1+46`. Virtual frames do not add training anchors. RTC prefixes remain excluded from prediction loss. `kappa: auto` uses retained training anchors only.

## Prepare and review

```bash
conda activate vla-jepa
bash workspace/my_experiment/train.sh
```

This CPU preparation checks the dataset and progress, computes RA-BC statistics and the step budget, and writes generated configs to ignored `preparation/`. It does not start training. Default batch is 32 × GA 8 = 256, five epochs, all episodes with no validation split. These are examples to review for your hardware and dataset.

The template does not generate phase annotations, acquire GPUs, check GPU ownership, or upload W&B logs. Local historical recipes are deliberately not part of this repository. Tests and audit documents that refer to those private experiments need local fixtures.

## Start only after reviewing the generated plan

On this project's shared cluster, GPU execution must occur after `ssh H200`:

```bash
conda activate vla-jepa
# Choose an unused GPU in train.yaml and confirm the training plan first.
tmux new -s vla_training
bash workspace/my_experiment/train.sh --execute
```

H200 has no external network access. The example disables online W&B; metrics can be uploaded separately from the connected host. Weights, optimizer state, logs and generated arrays must remain outside version control.
