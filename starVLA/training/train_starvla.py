# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License"); 
# Implemented by [Jinhui YE / HKUST University] in [2025].


"""
StarVLA’s trainer is built directly on native PyTorch + Accelerate + DeepSpeed, keeping the loop explicit and easy to hack.
Conventions:
1. Store runtime state in dicts where possible (simplifies data info, procesing info, config, etc).  
2. Use multiple dataloaders to adapt heterogeneous data types / task mixtures.  
3. Put each training strategy in its own `trainer_*.py` file (avoid large if‑else chains).  
"""
import warnings

# 全局忽略所有警告
warnings.filterwarnings("ignore")

# Standard Library
import argparse
import json
import math
import os
from pathlib import Path
from typing import Tuple
from torch.utils.data import Dataset, DataLoader
import numpy as np
import time

# Third-Party Libraries
import torch
import torch.distributed as dist
import wandb
import yaml
from accelerate import Accelerator, DeepSpeedPlugin
from accelerate.logging import get_logger
from accelerate.utils import set_seed, GradientAccumulationPlugin
from omegaconf import OmegaConf
from tqdm import tqdm
from transformers import AutoProcessor, get_scheduler

# Local Modules
from starVLA.training.trainer_utils.trainer_tools import normalize_dotlist_args
from starVLA.training.trainer_utils.loss_aggregation import action_sample_validity, valid_sample_mean, wm_valid_pair_count
from starVLA.model.framework import build_framework
from starVLA.training.trainer_utils.trainer_tools import TrainerUtils
from starVLA.training.trainer_utils.trainer_tools import build_param_lr_groups, prune_old_checkpoints
from starVLA.training.trainer_utils.subtask_metrics import compute_subtask_metrics
from starVLA.training.trainer_utils.wandb_metrics import PRIMARY_METRICS, select_wandb_metrics
from starVLA.training.trainer_utils.window_normalization import WindowNormalization
from starVLA.training.trainer_utils.resumable_data import ResumableDataIterator
from starVLA.training.trainer_utils.evaluation_rng import isolated_evaluation
from starVLA.training.trainer_utils.optimizer_contract import optimizer_contract
from starVLA.training.trainer_utils.distributed_runtime import distributed_layout
from starVLA.training.trainer_utils.provenance import verify_encoder_provenance, assert_resume_identity

deepspeed_plugin = DeepSpeedPlugin()
accelerator = Accelerator(
    deepspeed_plugin=deepspeed_plugin,
    gradient_accumulation_plugin=GradientAccumulationPlugin(sync_with_dataloader=False),
)
accelerator.print(accelerator.state)

# Sane Defaults
os.environ["TOKENIZERS_PARALLELISM"] = "false"


# Initialize Overwatch =>> Wraps `logging.Logger`
from accelerate.logging import get_logger

logger = get_logger(__name__)


def load_fast_tokenizer():
    fast_tokenizer = AutoProcessor.from_pretrained("physical-intelligence/fast", trust_remote_code=True)
    return fast_tokenizer


def setup_directories(cfg) -> Path:
    """create output directory and save config"""
    cfg.output_dir = os.path.join(cfg.run_root_dir, cfg.run_id)
    output_dir = Path(cfg.output_dir)

    if not dist.is_initialized() or dist.get_rank() == 0:
        # create output directory and checkpoint directory
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(output_dir / "checkpoints", exist_ok=True)

        # save config
        OmegaConf.save(cfg, output_dir / "config.yaml")
        with open(output_dir / "config.yaml", "r") as f_yaml, open(output_dir / "config.json", "w") as f_json:
            yaml_cfg = yaml.safe_load(f_yaml)
            json.dump(yaml_cfg, f_json, indent=2)

    return output_dir


def build_model(cfg) -> torch.nn.Module:
    """build model framework"""
    logger.info(f"Loading Base VLM `{cfg.framework.qwenvl.base_vlm}` from ID/Path")
    model = build_framework(cfg)

    return model


# here changes need to 📦 encapsulate Dataloader
from starVLA.dataloader import build_dataloader, build_train_eval_dataloaders


def prepare_data(cfg, accelerator, output_dir) -> Tuple[DataLoader, DataLoader]:
    """prepare training data"""
    # VLA data loader
    logger.info(f"Creating VLA Dataset with Mixture `{cfg.datasets.vla_data.data_mix}`")
    eval_ratio = float(cfg.datasets.vla_data.get("eval_ratio", 0.0))
    if eval_ratio > 0:
        vla_train_dataloader, vla_eval_dataloader = build_train_eval_dataloaders(cfg)
    else:
        vla_train_dataloader = build_dataloader(cfg=cfg, dataset_py=cfg.datasets.vla_data.dataset_py)
        vla_eval_dataloader = None

    accelerator.dataloader_config.dispatch_batches = False
    accelerator.dataloader_config.split_batches = False
    accelerator.dataloader_config.even_batches = True
    if cfg.datasets.vla_data.dataset_py == "lerobot_v3_datasets":
        # Training RNG is rank-specific; sampling must instead start from the
        # same permutation on every rank before Accelerate shards the batches.
        accelerator.dataloader_config.use_seedable_sampler = True
        accelerator.dataloader_config.data_seed = int(cfg.get("seed", 42))
    dist.barrier()

    return vla_train_dataloader, vla_eval_dataloader


def configure_action_geometry_loss(model: torch.nn.Module, train_dataloader: DataLoader) -> None:
    """Provide train-split normalization stats to optional physical action losses."""

    configure = getattr(model, "configure_action_normalization_stats", None)
    if configure is None:
        return
    dataset_statistics = getattr(train_dataloader.dataset, "dataset_statistics", None)
    if not dataset_statistics:
        raise ValueError("Action geometry loss requires dataset_statistics from the train loader")
    action_stats_blocks = [stats["action"] for stats in dataset_statistics.values()]
    reference = action_stats_blocks[0]
    for candidate in action_stats_blocks[1:]:
        if not (
            np.allclose(reference["min"], candidate["min"])
            and np.allclose(reference["max"], candidate["max"])
        ):
            raise ValueError(
                "A shared SO(3) action loss currently requires identical normalization "
                "statistics across every dataset in the mixture"
            )
    configure(reference)


def setup_optimizer_and_scheduler(model, cfg) -> Tuple[torch.optim.Optimizer, torch.optim.lr_scheduler._LRScheduler]:
    """set optimizer and scheduler"""
    # initialize optimizer
    param_groups = build_param_lr_groups(model=model, cfg=cfg)
    optimizer = torch.optim.AdamW(
        param_groups,
        lr=cfg.trainer.learning_rate.base,
        betas=tuple(cfg.trainer.optimizer.betas),
        weight_decay=cfg.trainer.optimizer.weight_decay,
        eps=cfg.trainer.optimizer.eps,
    )

    # print optimizer group info
    if dist.is_initialized() and dist.get_rank() == 0:
        for i, group in enumerate(optimizer.param_groups):
            logger.info(f"LR Group {group['name']}: lr={group['lr']}, num_params={len(group['params'])}")

    # initialize learning rate scheduler
    lr_scheduler = get_scheduler(
        name=cfg.trainer.lr_scheduler_type,
        optimizer=optimizer,
        num_warmup_steps=cfg.trainer.num_warmup_steps,
        num_training_steps=cfg.trainer.max_train_steps,
        scheduler_specific_kwargs=cfg.trainer.scheduler_specific_kwargs,  # minimum learning rate
    )

    return optimizer, lr_scheduler


class VLATrainer(TrainerUtils):
    def __init__(self, cfg, model, vla_train_dataloader, vla_eval_dataloader, optimizer, lr_scheduler, accelerator):
        self.config = cfg
        self.model = model
        self.vla_train_dataloader = vla_train_dataloader
        self.vla_eval_dataloader = vla_eval_dataloader
        self.optimizer = optimizer
        self.optimizer_contract = optimizer_contract(model, optimizer)
        self.lr_scheduler = lr_scheduler
        self.accelerator = accelerator
        self.wandb_enabled = False
        weighting_cfg = self.config.trainer.get("sample_weighting", None)
        self.sample_weighting_enabled = bool(
            weighting_cfg is not None and weighting_cfg.get("enabled", True)
        )

        # training status tracking
        self.completed_steps = 0
        self.total_batch_size = self._calculate_total_batch_size()

    def prepare_training(self):
        rank = dist.get_rank() if dist.is_initialized() else 0
        seed = self.config.seed + rank if hasattr(self.config, "seed") else rank + 3047
        set_seed(seed)

        # load pretrained weights
        if hasattr(self.config.trainer, "pretrained_checkpoint") and self.config.trainer.pretrained_checkpoint:
            pretrained_checkpoint = self.config.trainer.pretrained_checkpoint
            reload_modules = (
                self.config.trainer.reload_modules if hasattr(self.config.trainer, "reload_modules") else None
            )
            paths = [part.strip() for part in (reload_modules or "").split(",") if part.strip()]
            reloads_encoder = not paths or any(path == "vj_encoder" or path.startswith("vj_encoder.") for path in paths)
            if self.config.framework.vj2_model.get("provenance_lock") and reloads_encoder and not self.config.trainer.get("allow_encoder_reload", False):
                raise ValueError("Locked encoder cannot be overwritten by a warm-start checkpoint; use reload_modules=vj_predictor or explicitly allow_encoder_reload=true")
            self.model = self.load_pretrained_backbones(self.model, pretrained_checkpoint, reload_modules=reload_modules)

        # freeze parameters
        freeze_modules = (
            self.config.trainer.freeze_modules
            if (self.config and hasattr(self.config.trainer, "freeze_modules"))
            else None
        )
        self.model = self.freeze_backbones(self.model, freeze_modules=freeze_modules)

        #  print model trainable parameters:
        self.print_trainable_parameters(self.model)

        # initialize distributed training components
        components = [self.model, self.optimizer, self.vla_train_dataloader]
        if self.vla_eval_dataloader is not None:
            components.append(self.vla_eval_dataloader)
        prepared = self.setup_distributed_training(self.accelerator, *components)
        self.model, self.optimizer, self.vla_train_dataloader = prepared[:3]
        if self.vla_eval_dataloader is not None:
            self.vla_eval_dataloader = prepared[3]

        # The scheduler is intentionally stepped once per optimizer update below.
        # Register it explicitly so Accelerate checkpoints can restore its state.
        self.accelerator.register_for_checkpointing(self.lr_scheduler)

        expected_accumulation = int(self.config.trainer.gradient_accumulation_steps)
        engine_accumulation = getattr(self.model, "gradient_accumulation_steps", None)
        if callable(engine_accumulation):
            actual_accumulation = int(engine_accumulation())
            if actual_accumulation != expected_accumulation:
                raise ValueError(
                    f"DeepSpeed gradient accumulation is {actual_accumulation}, "
                    f"but train config requests {expected_accumulation}"
                )

        self.total_batch_size = self._calculate_total_batch_size()
        self.steps_per_epoch = max(
            1,
            math.ceil(len(self.vla_train_dataloader.dataset) / self.total_batch_size),
        )

        if self.config.datasets.vla_data.dataset_py != "lerobot_v3_datasets":
            raise ValueError("Exact accumulation-window training currently requires the deterministic LeRobot v3 loader")
        self.data_stream = ResumableDataIterator(
            self.vla_train_dataloader,
            world_size=self.accelerator.num_processes,
            gradient_accumulation_steps=expected_accumulation,
            per_device_batch_size=int(self.config.datasets.vla_data.per_device_batch_size),
            data_seed=int(self.config.get("seed", 42)),
        )
        expected_train = self.config.trainer.get("expected_train_anchors")
        expected_eval = self.config.trainer.get("expected_eval_anchors")
        if expected_train is not None and len(self.vla_train_dataloader.dataset) != int(expected_train):
            raise ValueError("Training dataset size differs from the reviewed preparation")
        if expected_eval is not None and (self.vla_eval_dataloader is None or len(self.vla_eval_dataloader.dataset) != int(expected_eval)):
            raise ValueError("Evaluation dataset size differs from the reviewed preparation")
        if self.config.trainer.get("enforce_epoch_budget", False):
            expected_batches = int(self.config.trainer.epochs) * len(self.vla_train_dataloader)
            if int(self.config.trainer.max_train_steps) * expected_accumulation != expected_batches:
                raise ValueError("Configured optimizer steps do not equal the requested complete epochs")
        self._init_wandb()
        self._init_checkpointing()
        if self.config.trainer.get("record_cuda_memory", False) and self.accelerator.device.type == "cuda":
            torch.cuda.synchronize(self.accelerator.device)
            torch.cuda.reset_peak_memory_stats(self.accelerator.device)

    def _calculate_total_batch_size(self):
        """calculate global batch size"""
        return (
            self.config.datasets.vla_data.per_device_batch_size
            * self.accelerator.num_processes
            * self.config.trainer.gradient_accumulation_steps
        )

    def _init_wandb(self):
        """initialize Weights & Biases"""
        if self.accelerator.is_main_process:
            mode = str(
                self.config.get(
                    "wandb_mode",
                    os.environ.get("WANDB_MODE", "online"),
                )
            )
            os.environ["WANDB_MODE"] = mode
            if mode == "disabled":
                logger.info("Weights & Biases logging is disabled")
                return

            wandb_dir = os.path.join(self.config.output_dir, "wandb")
            os.makedirs(wandb_dir, exist_ok=True)
            project = self.config.get(
                "wandb_project",
                os.environ.get("WANDB_PROJECT", "VLA-JEPA-Piper-EEPose"),
            )
            entity = self.config.get("wandb_entity", None)
            if entity in ("", "null", "your_wandb_entity"):
                entity = None

            wandb.init(
                project=project,
                entity=entity,
                name=self.config.run_id,
                group=self.config.get("wandb_group", "piper-ee-pose"),
                config=OmegaConf.to_container(self.config, resolve=True),
                dir=wandb_dir,
                resume="allow",
                settings=wandb.Settings(x_disable_stats=True),
            )
            wandb.define_metric("trainer_step", hidden=True)
            for metric in PRIMARY_METRICS:
                wandb.define_metric(metric, step_metric="trainer_step")
            self.wandb_enabled = True

    def _init_checkpointing(self):
        """initialize checkpoint directory"""
        self.checkpoint_dir = os.path.join(self.config.output_dir, "checkpoints")
        os.makedirs(self.checkpoint_dir, exist_ok=True)

        pretrained_checkpoint = getattr(self.config.trainer, "pretrained_checkpoint", None)
        is_resume = getattr(self.config.trainer, "is_resume", False)

        # resume training state
        if is_resume:
            resume_path = getattr(self.config.trainer, "resume_from_checkpoint", None)
            if not resume_path:
                raise ValueError("trainer.resume_from_checkpoint is required when is_resume=true")
            self._load_checkpoint(resume_path)

    def _load_checkpoint(self, checkpoint_path):
        """load checkpoint"""
        assert_resume_identity(checkpoint_path, getattr(self, "encoder_provenance", None))
        metadata_path = Path(checkpoint_path) / "trainer_state.json"
        if not metadata_path.is_file():
            raise ValueError("Strict resume requires trainer_state.json with a data cursor; use warm-start for legacy checkpoints")
        metadata = json.loads(metadata_path.read_text())
        if metadata.get("training_semantics") != "global_window_v1_cross_epoch":
            raise ValueError("Checkpoint uses legacy or unknown loss/accumulation semantics; use an explicit warm-start")
        if metadata.get("optimizer_contract") != self.optimizer_contract:
            raise ValueError("Checkpoint optimizer groups or hyperparameters differ; refusing partitioned state load")
        self.data_stream.load_state_dict(metadata.get("data_cursor"))
        self.completed_steps = int(metadata["steps"])
        expected_batches = self.completed_steps * int(self.config.trainer.gradient_accumulation_steps)
        if self.data_stream.state_dict()["total_batches_consumed"] != expected_batches:
            raise ValueError("Checkpoint cursor is not at the recorded complete optimizer boundary")
        self.accelerator.load_state(checkpoint_path)
        self.accelerator.print(f"Resumed from checkpoint: {checkpoint_path}")

    def _save_checkpoint(self):
        """Save a resumable Accelerate/DeepSpeed state and a deployment model file."""
        if not self.config.trainer.get("save_checkpoints", True):
            return
        checkpoint_path = os.path.join(self.checkpoint_dir, f"steps_{self.completed_steps}")
        cursor = self.data_stream.state_dict()
        if cursor["total_batches_consumed"] != self.completed_steps * int(self.config.trainer.gradient_accumulation_steps):
            raise RuntimeError("Checkpoint attempted with prefetched but untrained data")
        self.accelerator.save_state(checkpoint_path, safe_serialization=False)

        if self.accelerator.is_main_process:
            with open(os.path.join(checkpoint_path, "trainer_state.json"), "w", encoding="utf-8") as handle:
                json.dump({"steps": self.completed_steps, "training_semantics": "global_window_v1_cross_epoch", "data_cursor": cursor, "optimizer_contract": self.optimizer_contract}, handle, indent=2)
                handle.write("\n")

            if self.config.trainer.get("export_deployment_checkpoints", True):
                state_dict = self.accelerator.get_state_dict(self.model)
                torch.save(state_dict, checkpoint_path + "_pytorch_model.pt")
            if getattr(self, "encoder_provenance", None) is not None:
                with open(os.path.join(checkpoint_path, "encoder_provenance.json"), "w") as handle:
                    json.dump(self.encoder_provenance, handle, indent=2)

            # save training metadata
            summary_data = {
                "steps": self.completed_steps,
            }
            with open(os.path.join(self.config.output_dir, "summary.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps(summary_data) + "\n")
            self.accelerator.print(f"✅ Checkpoint saved at {checkpoint_path}")
        self.accelerator.wait_for_everyone()
        save_total_limit = self.config.trainer.get("save_total_limit", None)
        if save_total_limit is not None:
            if self.accelerator.is_main_process:
                removed = prune_old_checkpoints(
                    self.checkpoint_dir, save_total_limit=save_total_limit,
                    current_step=self.completed_steps,
                )
                if removed:
                    self.accelerator.print(f"Removed old checkpoints: {', '.join(removed)}")
            self.accelerator.wait_for_everyone()

    def _write_shared_metrics(self, metrics):
        """Write the six online metrics locally for the internet-host relay."""
        selected = select_wandb_metrics(metrics)
        if selected:
            path = Path(self.config.output_dir) / "metrics.jsonl"
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"step": self.completed_steps, "metrics": selected}, allow_nan=False) + "\n")

    def _log_metrics(self, metrics):
        """record training metrics"""
        if self.completed_steps % self.config.trainer.logging_frequency == 0 or self.completed_steps == int(self.config.trainer.max_train_steps):
            if dist.get_rank() == 0:
                # add learning rate
                metrics["learning_rate"] = self.lr_scheduler.get_last_lr()[0]

                # add epoch info
                metrics["epoch"] = round(self.data_stream.total_batches_consumed / len(self.vla_train_dataloader), 6)
                metrics["global_batch_size"] = self.total_batch_size

                if self.wandb_enabled:
                    wandb.log({"trainer_step": self.completed_steps, **select_wandb_metrics(metrics)})
                if self.config.trainer.get("write_metrics_jsonl", False):
                    self._write_shared_metrics(metrics)
                    progress = {"status": "running", "step": self.completed_steps, "max_train_steps": int(self.config.trainer.max_train_steps), "epoch": metrics["epoch"]}
                    target = Path(self.config.output_dir) / "training_progress.json"
                    temporary = target.with_suffix(".tmp")
                    temporary.write_text(json.dumps(progress) + "\n")
                    temporary.replace(target)
                # debug output
                logger.info(f"Step {self.completed_steps}, Loss: {metrics})")

    def _create_data_iterators(self):
        """Initialize the saved epoch/cursor without advancing model RNG."""
        self.data_stream.initialize()

    def _get_next_batch(self):
        return next(self.data_stream)

    import torch

    def compare_state_dict(self, sd1, sd2, verbose=True):
        # 1. key 完全一致
        keys1 = set(sd1.keys())
        keys2 = set(sd2.keys())

        if keys1 != keys2:
            missing_1 = keys2 - keys1
            missing_2 = keys1 - keys2
            if verbose:
                if missing_1:
                    print("❌ sd1 缺少 keys:", missing_1)
                if missing_2:
                    print("❌ sd2 缺少 keys:", missing_2)
            return False

        # 2. 逐 tensor 比较
        for k in keys1:
            t1 = sd1[k]
            t2 = sd2[k]

            # 允许 Parameter
            if isinstance(t1, torch.nn.Parameter):
                t1 = t1.data
            if isinstance(t2, torch.nn.Parameter):
                t2 = t2.data

            # shape
            if t1.shape != t2.shape:
                if verbose:
                    print(f"❌ [{k}] shape 不一致: {t1.shape} vs {t2.shape}")
                return False

            # dtype
            if t1.dtype != t2.dtype:
                if verbose:
                    print(f"❌ [{k}] dtype 不一致: {t1.dtype} vs {t2.dtype}")
                return False

            # device 无所谓，统一搬到 CPU 比
            t1_cpu = t1.detach().cpu()
            t2_cpu = t2.detach().cpu()

            # 数值完全一致（bit 级）
            if not torch.equal(t1_cpu, t2_cpu):
                if verbose:
                    max_diff = (t1_cpu - t2_cpu).abs().max().item()
                    print(f"❌ [{k}] 数值不一致, max diff = {max_diff}")
                return False

        if verbose:
            print("✅ 两个 state_dict 完全一致")

        return True


    def train(self):
        """execute training loop"""
        self._log_training_config()
        self._create_data_iterators()
        progress_bar = tqdm(
            total=self.config.trainer.max_train_steps,
            initial=self.completed_steps,
            disable=not self.accelerator.is_local_main_process,
        )
        accumulated_metrics = {}
        accumulated_micro_batches = 0
        accumulated_data_time = 0.0
        accumulated_model_time = 0.0
        window = []
        window_index = 0

        while self.completed_steps < self.config.trainer.max_train_steps:
            t_start_data = time.perf_counter()
            if window_index == len(window):
                accumulation = int(self.config.trainer.gradient_accumulation_steps)
                # Cross epoch boundaries to keep every update a full GA window.
                # Only data is buffered; model graphs are released per microbatch.
                window = [self._get_next_batch() for _ in range(accumulation)]
                window_index = 0
                self._window_normalization = WindowNormalization.from_batches(
                    window,
                    action_horizon=int(self.config.framework.action_model.future_action_window_size) + 1,
                    weighted=self.sample_weighting_enabled,
                    device=self.accelerator.device,
                    epsilon=float(self.config.trainer.get("sample_weighting", {}).get("epsilon", 1e-6)),
                )
            batch_vla = window[window_index]
            window_index += 1
            t_end_data = time.perf_counter()

            t_start_model = time.perf_counter()
            micro_metrics = self._train_step(batch_vla)
            t_end_model = time.perf_counter()

            for key, value in micro_metrics.items():
                accumulated_metrics[key] = accumulated_metrics.get(key, 0.0) + value
            accumulated_micro_batches += 1
            accumulated_data_time += t_end_data - t_start_data
            accumulated_model_time += t_end_model - t_start_model
            
            if self.accelerator.is_local_main_process:
                progress_bar.set_postfix(
                        {
                            "data_times": f"{t_end_data - t_start_data:.3f}",
                            "model_times": f"{t_end_model - t_start_model:.3f}",
                        }
                    )

            if self.accelerator.sync_gradients != (window_index == len(window)):
                raise RuntimeError("Optimizer update boundary differs from complete accumulation window")
            if not self.accelerator.sync_gradients:
                continue

            progress_bar.update(1)
            self.completed_steps += 1
            step_metrics = {
                key: value / accumulated_micro_batches for key, value in accumulated_metrics.items()
            }
            # Each backward contribution was scaled by world_size * GA.
            # Average those detached contributions for the actual global objective.
            objective_keys = [k for k in ("action_loss", "wm_loss", "subtask_loss") if k in step_metrics]
            objectives = torch.tensor([step_metrics[k] for k in objective_keys], device=self.accelerator.device, dtype=torch.float64)
            if dist.is_initialized():
                dist.all_reduce(objectives)
                objectives /= dist.get_world_size()
            step_metrics.update(zip(objective_keys, objectives.tolist()))
            # Counts are totals over rank x GA; means/fractions use that same
            # global window, overriding the diagnostic per-microbatch values.
            step_metrics.update(self._window_normalization.statistics())
            step_metrics["data_time"] = accumulated_data_time / accumulated_micro_batches
            step_metrics["model_time"] = accumulated_model_time / accumulated_micro_batches
            accumulated_metrics = {}
            accumulated_micro_batches = 0
            accumulated_data_time = 0.0
            accumulated_model_time = 0.0
            self._log_metrics(step_metrics)

            eval_interval = int(self.config.trainer.get("eval_interval", 0))
            if self.vla_eval_dataloader is not None and eval_interval > 0 and self.completed_steps % eval_interval == 0:
                self.evaluate()

            if self.completed_steps % self.config.trainer.save_interval == 0:
                self._save_checkpoint()

        self._finalize_training()

    @torch.no_grad()
    def evaluate(self):
        """Evaluate forward losses over the independent held-out episode split."""
        eval_seed = int(self.config.trainer.get("eval_seed", int(self.config.get("seed", 42)) + 100000))
        rank = int(getattr(self.accelerator, "process_index", 0))
        with isolated_evaluation(self.model, self.vla_eval_dataloader, eval_seed + rank):
            # Each entry is [numerator, denominator].  Keeping the denominators
            # explicit is important because the SARM-weighted action loss divides
            # by valid sum(weights), action diagnostics divide by supervised
            # examples, and WM divides by supervised pairs. WM is never SARM-weighted.
            metric_accumulators = {}
            evaluated_samples = 0
            evaluated_wm_pairs = 0
            subtask_records = []
            subtask_enabled = bool(self.config.framework.get("subtask", {}).get("enabled", False))
            max_batches = self.config.trainer.get("eval_max_batches", None)
            max_batches = None if max_batches is None else int(max_batches)

            for batch_index, batch_vla in enumerate(self.vla_eval_dataloader):
                if max_batches is not None and batch_index >= max_batches:
                    break
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    output_dict = self.model.forward(batch_vla, action_loss_reduction="none", return_subtask_logits=subtask_enabled)
                logits = output_dict.pop("subtask_logits", None)
                if logits is not None:
                    probabilities = logits.float().softmax(-1).detach().cpu().tolist()
                    for sample, probs in zip(batch_vla, probabilities):
                        if int(sample["stage_dense"]) == -100:
                            continue
                        subtask_records.append({"episode_index":int(sample["episode_index"]), "frame_index":int(sample["frame_index"]), "label":int(sample["stage_dense"]), "probabilities":probs})
                batch_size = len(batch_vla)
                evaluated_samples += batch_size
                per_sample_action_loss = output_dict["action_loss"]
                if per_sample_action_loss.ndim != 1 or len(per_sample_action_loss) != batch_size:
                    raise ValueError(
                        "Evaluation requires one action loss per sample, got "
                        f"{tuple(per_sample_action_loss.shape)} for batch size {batch_size}"
                    )
                action_valid = action_sample_validity(batch_vla, device=per_sample_action_loss.device, action_horizon=int(self.config.framework.action_model.future_action_window_size) + 1)
                valid_count = int(action_valid.sum().item())
                wm_pairs = wm_valid_pair_count(batch_vla)
                evaluated_wm_pairs += wm_pairs
                safe_action_loss = torch.where(action_valid, per_sample_action_loss, 0.0)
                metric_accumulators.setdefault("action_loss_unweighted", [0.0, 0.0])
                metric_accumulators["action_loss_unweighted"][0] += float(safe_action_loss.sum().item())
                metric_accumulators["action_loss_unweighted"][1] += valid_count

                if self.sample_weighting_enabled:
                    if not all("sarm_weight" in example for example in batch_vla):
                        raise KeyError("RA-BC eval is enabled but the loader did not provide sarm_weight")
                    sample_weights = torch.as_tensor(
                        [example["sarm_weight"] for example in batch_vla],
                        device=per_sample_action_loss.device,
                        dtype=per_sample_action_loss.dtype,
                    )
                    sample_weights = torch.where(action_valid, sample_weights, 0.0)
                    metric_accumulators.setdefault("action_loss_sarm_weighted", [0.0, 0.0])
                    metric_accumulators["action_loss_sarm_weighted"][0] += float(
                        (safe_action_loss * sample_weights).sum().item()
                    )
                    metric_accumulators["action_loss_sarm_weighted"][1] += float(
                        sample_weights.sum().item()
                    )

                for key, value in output_dict.items():
                    if key == "action_loss":
                        continue
                    if value.ndim == 0:
                        metric_name = key
                        denominator = wm_pairs if key == "wm_loss" else batch_size
                        if key == "subtask_loss":
                            denominator = sum(int(sample.get("stage_dense", 0)) != -100 for sample in batch_vla)
                        numerator = float(value.item()) * denominator if denominator else 0.0
                    elif value.ndim == 1 and len(value) == batch_size:
                        metric_name = f"{key}_unweighted"
                        numerator = float(torch.where(action_valid, value, 0.0).sum().item())
                        denominator = valid_count
                    else:
                        raise ValueError(
                            f"Unsupported eval metric shape for {key}: {tuple(value.shape)}"
                        )
                    metric_accumulators.setdefault(metric_name, [0.0, 0.0])
                    metric_accumulators[metric_name][0] += numerator
                    metric_accumulators[metric_name][1] += denominator

            keys = sorted(metric_accumulators)
            packed = torch.tensor(
                [
                    value
                    for key in keys
                    for value in metric_accumulators[key]
                ],
                dtype=torch.float64,
                device=self.accelerator.device,
            )
            dist.all_reduce(packed, op=dist.ReduceOp.SUM)
            eval_metrics = {}
            for index, key in enumerate(keys):
                numerator = float(packed[2 * index].item())
                denominator = max(float(packed[2 * index + 1].item()), 1e-12)
                eval_metrics[f"eval/{key}"] = numerator / denominator
            action_valid_count = metric_accumulators.get("action_loss_unweighted", [0.0, 0.0])[1]
            sample_counts = torch.tensor([evaluated_samples, action_valid_count, evaluated_wm_pairs], dtype=torch.float64, device=self.accelerator.device)
            dist.all_reduce(sample_counts, op=dist.ReduceOp.SUM)
            eval_metrics["eval/samples"] = int(sample_counts[0].item())
            eval_metrics["eval/action_valid_samples"] = int(sample_counts[1].item())
            eval_metrics["eval/wm_valid_pairs"] = int(sample_counts[2].item())

            if subtask_enabled:
                gathered = [None] * self.accelerator.num_processes
                dist.all_gather_object(gathered, subtask_records)
                stage_metrics = compute_subtask_metrics([row for rows in gathered for row in rows], num_classes=int(self.config.framework.subtask.get("num_classes", 3)))
                stage_metrics["label_target"] = self.config.get("datasets", {}).get("vla_data", {}).get("sarm_stage_target", "current_frame")
                for name, value in stage_metrics.items():
                    if isinstance(value, (int, float)):
                        eval_metrics[f"eval/subtask_{name}"] = value
                if self.accelerator.is_main_process:
                    path = Path(self.config.output_dir) / f"subtask_metrics_step_{self.completed_steps}.json"
                    path.write_text(json.dumps(stage_metrics, indent=2) + "\n")
            if self.accelerator.is_main_process:
                (Path(self.config.output_dir) / f"eval_step_{self.completed_steps}.json").write_text(json.dumps(eval_metrics, indent=2) + "\n")
                if self.wandb_enabled:
                    wandb.log({"trainer_step": self.completed_steps, **select_wandb_metrics(eval_metrics)})
                if self.config.trainer.get("write_metrics_jsonl", False):
                    self._write_shared_metrics(eval_metrics)
                logger.info(f"Step {self.completed_steps}, Eval: {eval_metrics}")
            self.accelerator.wait_for_everyone()
            return eval_metrics

    def _log_training_config(self):
        """record training config"""
        if self.accelerator.is_main_process:
            logger.info("***** Training Configuration *****")
            logger.info(f"  Total optimization steps = {self.config.trainer.max_train_steps}")
            logger.info(f"  Per device batch size = {self.config.datasets.vla_data.per_device_batch_size}")
            logger.info(f"  Gradient accumulation steps = {self.config.trainer.gradient_accumulation_steps}")
            logger.info(f"  Total batch size = {self.total_batch_size}")
            logger.info(f"  Optimizer steps per epoch = {self.steps_per_epoch}")
            logger.info(
                "  Action temporal sampling = start_offset=%s stride=%s horizon=%s final_offset=%s",
                self.config.datasets.vla_data.get("action_start_offset", 0),
                self.config.datasets.vla_data.get("action_stride", 3),
                self.config.framework.action_model.action_horizon,
                int(self.config.datasets.vla_data.get("action_start_offset", 0))
                + (int(self.config.framework.action_model.action_horizon) - 1)
                * int(self.config.datasets.vla_data.get("action_stride", 3)),
            )
            rotation_loss_cfg = self.config.framework.action_model.get("rotation_loss", {})
            logger.info(
                "  SO(3) rotation loss = enabled=%s weight=%s start_dim=%s",
                bool(rotation_loss_cfg.get("enabled", False)),
                rotation_loss_cfg.get("weight", 0.0),
                rotation_loss_cfg.get("start_dim", 3),
            )
            if self.vla_eval_dataloader is not None:
                logger.info(f"  Train samples = {len(self.vla_train_dataloader.dataset)}")
                logger.info(f"  Eval samples = {len(self.vla_eval_dataloader.dataset)}")
            keep_stats = getattr(
                self.vla_train_dataloader.dataset, "policy_keep_ranges_statistics", None
            )
            if keep_stats:
                logger.info(f"  Policy keep ranges = {keep_stats}")
            if self.sample_weighting_enabled:
                stats = getattr(self.vla_train_dataloader.dataset, "sample_weighting_statistics", None)
                logger.info(f"  Sample weighting = {stats}")

    def _train_step(self, batch_vla, batch_vlm=None):
        """execute single training step"""
        diagnostic_interval = int(self.config.trainer.get("gradient_diagnostics_interval", 0))
        diagnostics = diagnostic_interval > 0 and self.completed_steps % diagnostic_interval == 0
        with self.accelerator.accumulate(self.model):
            self.optimizer.zero_grad()
            # VLA task forward propagation
            with torch.autocast("cuda", dtype=torch.bfloat16):
                output_dict = self.model.forward(batch_vla, action_loss_reduction="none", return_diagnostic_hidden=diagnostics)
                per_sample_action_loss = output_dict["action_loss"]
                if per_sample_action_loss.ndim != 1 or len(per_sample_action_loss) != len(batch_vla):
                    raise ValueError("Training requires one action loss per original sample")
                action_valid = action_sample_validity(batch_vla, device=per_sample_action_loss.device, action_horizon=int(self.config.framework.action_model.future_action_window_size) + 1)
                sample_weights = None
                epsilon = 1e-6
                if self.sample_weighting_enabled:
                    if not all("sarm_weight" in example for example in batch_vla):
                        raise KeyError("RA-BC is enabled but the loader did not provide sarm_weight")
                    sample_weights = torch.as_tensor(
                        [example["sarm_weight"] for example in batch_vla],
                        device=per_sample_action_loss.device,
                        dtype=per_sample_action_loss.dtype,
                    )
                    sample_weights = torch.where(action_valid, sample_weights, 0.0)
                    epsilon = float(self.config.trainer.sample_weighting.get("epsilon", 1e-6))
                if not hasattr(self, "_window_normalization"):
                    raise RuntimeError("Training requires a prefetched accumulation window")
                objective_losses = self._window_normalization.losses(output_dict, batch_vla)
                weighted_action_loss = objective_losses["action_loss"]
                total_loss = sum(objective_losses.values())

            shared_hidden = output_dict.pop("diagnostic_shared_hidden", None)
            gradient_metrics = {}
            if diagnostics and shared_hidden is not None:
                fm_loss = weighted_action_loss
                wm_grad = torch.autograd.grad(objective_losses["wm_loss"], shared_hidden, retain_graph=True, allow_unused=True)[0]
                fm_grad = torch.autograd.grad(fm_loss, shared_hidden, retain_graph=True, allow_unused=True)[0]
                if wm_grad is None or fm_grad is None:
                    raise RuntimeError("WM/FM diagnostic graph is disconnected from the selected shared Qwen layer")
                if wm_grad is not None and fm_grad is not None:
                    wm, fm = wm_grad.float().reshape(-1), fm_grad.float().reshape(-1)
                    wm_norm, fm_norm = wm.norm(), fm.norm()
                    gradient_metrics = {"wm_shared_hidden_grad_norm":wm_norm.item(), "fm_shared_hidden_grad_norm":fm_norm.item(), "wm_fm_shared_hidden_grad_cosine":((wm @ fm) / (wm_norm*fm_norm).clamp_min(1e-12)).item()}
            del shared_hidden
            if not torch.isfinite(total_loss):
                raise FloatingPointError("Nonfinite combined training loss")
            # VLA backward propagation
            self.accelerator.backward(total_loss)

            # gradient clipping
            if self.config.trainer.gradient_clipping is not None:
                self.accelerator.clip_grad_norm_(self.model.parameters(), self.config.trainer.gradient_clipping)

            # optimizer step
            self.optimizer.step()
            if self.accelerator.sync_gradients:
                self.lr_scheduler.step()
            
            if self.sample_weighting_enabled:
                progress_deltas = np.asarray(
                    [example["sarm_progress_delta"] for example in batch_vla], dtype=np.float32
                )
                result_dict = {
                    "action_loss": weighted_action_loss.item(),
                    "action_loss_unweighted": valid_sample_mean(per_sample_action_loss, action_valid).item(),
                    "wm_loss": output_dict["wm_loss"].item(),
                    "sample_weight_mean": sample_weights.mean().item(),
                    "sample_weight_zero_fraction": (sample_weights == 0).to(torch.float32).mean().item(),
                    "sample_weight_full_fraction": (sample_weights == 1).to(torch.float32).mean().item(),
                    "sarm_progress_delta_mean": float(progress_deltas[np.isfinite(progress_deltas)].mean()) if np.isfinite(progress_deltas).any() else 0.0,
                }
                for name in (
                    "action_flow_loss",
                    "action_rotation_loss",
                    "action_rotation_error_deg",
                ):
                    if name not in output_dict:
                        continue
                    per_sample_value = output_dict[name]
                    result_dict[name] = valid_sample_mean(per_sample_value, action_valid, sample_weights, epsilon).item()
                    result_dict[f"{name}_unweighted"] = valid_sample_mean(per_sample_value, action_valid).item()
            else:
                result_dict = {key: (valid_sample_mean(value, action_valid).item() if value.ndim == 1 else value.item()) for key, value in output_dict.items()}
            result_dict["action_valid_samples"] = int(action_valid.sum().item())

            if "subtask_loss" in output_dict:
                result_dict["subtask_loss"] = output_dict["subtask_loss"].detach().item()
            result_dict.update({key: value.detach().item() for key, value in objective_losses.items()})
            result_dict.update(gradient_metrics)
        return result_dict

    def _finalize_training(self):
        """training end processing"""
        eval_interval = int(self.config.trainer.get("eval_interval", 0))
        if self.config.trainer.get("eval_at_end", False) and self.vla_eval_dataloader is not None:
            if eval_interval <= 0 or self.completed_steps % eval_interval != 0:
                self.evaluate()
        if self.completed_steps % self.config.trainer.save_interval != 0:
            self._save_checkpoint()

        # save final model
        if self.accelerator.is_main_process and self.config.trainer.get("save_final_model", True):
            final_checkpoint = os.path.join(self.config.output_dir, "final_model")
            os.makedirs(final_checkpoint, exist_ok=True)
            state_dict = self.accelerator.get_state_dict(self.model)
            torch.save(state_dict, os.path.join(final_checkpoint, "pytorch_model.pt"))
            logger.info(f"Training complete. Final model saved at {final_checkpoint}")

        if self.accelerator.is_main_process and self.wandb_enabled:
            wandb.finish()

        self.accelerator.wait_for_everyone()
        if self.config.trainer.get("record_cuda_memory", False) and self.accelerator.device.type == "cuda":
            device = self.accelerator.device
            torch.cuda.synchronize(device)
            rank = self.accelerator.process_index
            memory_stats = {
                "rank": rank,
                "device": str(device),
                "completed_steps": self.completed_steps,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
            }
            path = Path(self.config.output_dir) / f"cuda_memory_rank_{rank}.json"
            with path.open("w", encoding="utf-8") as handle:
                json.dump(memory_stats, handle, indent=2)


def main(cfg) -> None:
    logger.info("VLA Training :: Warming Up")

    # Fail launcher mismatches before allocating Qwen/V-JEPA weights.
    layout = distributed_layout(cfg, accelerator)
    # create output directory and save config
    output_dir = setup_directories(cfg=cfg)
    accelerator.wait_for_everyone()
    (output_dir / f"distributed_rank_{accelerator.process_index}.json").write_text(json.dumps(layout, indent=2) + "\n")
    # Model initialization must precede rank-specific training RNG seeding.
    set_seed(int(cfg.get("seed", 42)))
    encoder_provenance = verify_encoder_provenance(cfg)
    if accelerator.is_main_process and encoder_provenance is not None:
        (output_dir / "encoder_provenance.json").write_text(json.dumps(encoder_provenance, indent=2) + "\n")
    # build model
    vla = build_framework(cfg)
    # prepare data
    vla_train_dataloader, vla_eval_dataloader = prepare_data(
        cfg=cfg, accelerator=accelerator, output_dir=output_dir
    )
    configure_action_geometry_loss(vla, vla_train_dataloader)
    if accelerator.is_main_process:
        temporal = []
        for dataset in getattr(vla_train_dataloader.dataset, "datasets", []):
            fps = float(dataset.metadata.fps)
            offsets = list(dataset.video_offsets)
            actions = list(dataset.action_offsets)
            temporal.append({"dataset":str(dataset.metadata.root), "fps":fps,
                "video_offsets":offsets, "action_offsets":actions,
                "video_span_frames":offsets[-1]-offsets[0], "video_span_seconds":(offsets[-1]-offsets[0])/fps,
                "action_span_frames":actions[-1]-actions[0], "action_span_seconds":(actions[-1]-actions[0])/fps,
                "action_last_target_seconds":actions[-1]/fps,
                "geometry_policy":dataset.video_geometry_policy,
                "final_pose_hold":dataset.final_pose_hold_statistics})
        (output_dir / "temporal_sampling.json").write_text(json.dumps({"datasets":temporal, "gradient_probe":"Qwen hidden_states[-2]"}, indent=2) + "\n")

    # set optimizer and scheduler
    optimizer, lr_scheduler = setup_optimizer_and_scheduler(model=vla, cfg=cfg)

    # create trainer
    # Run VLA Training
    trainer = VLATrainer(
        cfg=cfg,
        model=vla,
        vla_train_dataloader=vla_train_dataloader,
        vla_eval_dataloader=vla_eval_dataloader,
        optimizer=optimizer,
        lr_scheduler=lr_scheduler,
        accelerator=accelerator,
    )

    trainer.encoder_provenance = encoder_provenance
    # execute training preparation
    trainer.prepare_training()
    # execute training
    trainer.train()

    # And... we're done!
    logger.info("... and that's all, folks!")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_yaml", type=str, default="starVLA/config/training/starvla_cotrain_oxe.yaml", help="Path to YAML config")
    args, clipargs = parser.parse_known_args()

    # Load YAML config & Convert CLI overrides to dotlist config
    cfg = OmegaConf.load(args.config_yaml)
    dotlist = normalize_dotlist_args(clipargs)  # Normalize CLI args to dotlist format
    cli_cfg = OmegaConf.from_dotlist(dotlist)
    cfg = OmegaConf.merge(cfg, cli_cfg)

    # if cfg.is_debug:
    if cfg.is_debug and dist.is_initialized() and dist.get_rank() == 0:
        import debugpy
        debugpy.listen(("localhost", 10092))
        print("🔍 Rank 0 waiting for debugger attach on port 10092...")
        debugpy.wait_for_client()

    main(cfg)
