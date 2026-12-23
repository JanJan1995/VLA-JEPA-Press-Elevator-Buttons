# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License");
# Implemented by [Junqiu YU / Fudan University] in [2025]. 
# Design and Merged by [Jinhui YE / HKUST University] in [2025].
"""
Qwen-GR00T Framework
A lightweight implementation that Qwen-VL + Flow-matching head to directly predict continuous actions
Flow-matching header is copyright from GR00T N1.5,
"""
from typing import List
from tqdm import tqdm
from typing import List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
from transformers import AutoVideoProcessor, AutoModel, AutoTokenizer

from starVLA.training.trainer_utils import initialize_overwatch

logger = initialize_overwatch(__name__)

# HuggingFace Default / LLaMa-2 IGNORE_INDEX (for labels)
IGNORE_INDEX = -100

from starVLA.model.framework.base_framework import baseframework
from starVLA.model.modules.vlm import get_vlm_model
from starVLA.model.modules.action_model.GR00T_ActionHeader import get_action_model, FlowmatchingActionHead
from starVLA.model.modules.world_model.vj2_predictor import VisionTransformerPredictorAC
from starVLA.model.modules.world_model.vjepa_encoder_adapter import VJEPAEncoderAdapter, load_vjepa_encoder
from starVLA.model.modules.world_model.loss_utils import video_pair_validity, masked_world_model_loss
from starVLA.model.modules.subtask_head import StateAwareSubtaskHead
from starVLA.model.modules.joint_space import validate_joint_policy
from starVLA.model.modules.image_geometry import transform_pil_image
from starVLA.training.trainer_utils.trainer_tools import resize_images
from starVLA.model.tools import FRAMEWORK_REGISTRY

@FRAMEWORK_REGISTRY.register("VLA_JEPA")
class VLA_JEPA(baseframework):
    """
    Multimodal vision-language-action model.

    Components:
      - Qwen VL interface for fused language/vision token embeddings
      - DiT diffusion head for future action sequence modeling
      - JEPA world model for future frame prediction

    Focus: Predict future continuous actions conditioned on images + instruction.
    """

    def __init__(
        self,
        config: Optional[dict] = None,
        **kwargs,
    ) -> None:
        """
        Construct all submodules and cache key configuration values.

        Args:
            config: Hierarchical configuration (OmegaConf/dict) containing framework + trainer sections.
            **kwargs: Reserved for future overrides (unused).
        """
        super().__init__()
        self.config = config
        subtask_config = config.framework.get("subtask", {})
        self.subtask_condition_action = bool(subtask_config.get("condition_action", False))
        if self.subtask_condition_action and not subtask_config.get("enabled", False):
            raise ValueError("subtask.condition_action requires subtask.enabled=true")
        validate_joint_policy(config)
        self.qwen_vl_interface = get_vlm_model(config=self.config)
        embodied_action_token = self.config.framework.vj2_model.get("embodied_action_token", "<|embodied_action|>")
        # Token identity is independent of the FM prediction horizon when
        # warm-starting a longer chunk from an existing tokenizer/checkpoint.
        action_token_vocab_size = self.config.framework.vj2_model.get(
            "action_token_vocab_size", self.config.framework.action_model.action_horizon * 4)
        if type(action_token_vocab_size) is not int or action_token_vocab_size < 1:
            raise ValueError("action_token_vocab_size must be a positive integer")
        action_tokens, self.action_token_ids, self.embodied_action_token_id = self.expand_tokenizer(
            tokenizer=self.qwen_vl_interface.processor.tokenizer,
            special_action_token=self.config.framework.vj2_model.special_action_token,
            max_action_tokens=action_token_vocab_size,
            embodied_action_token=embodied_action_token
        )

        # TODO speical tokens

        # align dims --> we should put them to config or no?
        self.config.framework.action_model.diffusion_model_cfg.cross_attention_dim = self.qwen_vl_interface.model.config.hidden_size

        self.action_model: FlowmatchingActionHead = get_action_model(config=self.config)  # 修复后续引用

        self.future_action_window_size = config.framework.action_model.future_action_window_size
        self.past_action_window_size = config.framework.action_model.past_action_window_size
        self.chunk_len = self.past_action_window_size + 1 + self.future_action_window_size
        
        encoder_config = self.config.framework.vj2_model
        self.vj_encoder = load_vjepa_encoder(
            encoder_config.base_encoder,
            trust_remote_code=encoder_config.get("trust_remote_code", False),
        )
        # The 2.1 weight directory has no pretrained processor configuration.
        processor = (
            AutoVideoProcessor.from_pretrained(encoder_config.base_encoder)
            if self.vj_encoder.config.model_type == "vjepa2" else None
        )
        self.vj_encoder_adapter = VJEPAEncoderAdapter(
            self.vj_encoder, processor=processor,
            encoder_family=encoder_config.get("encoder_family", "auto"),
            geometry_preprocessed=True,
        )
        self.vj_processor = self.vj_encoder_adapter.processor

        tubelet_size = self.vj_encoder_adapter.tubelet_size
        if int(encoder_config.num_frames) != 2 * tubelet_size:
            raise ValueError("context-only/full-teacher training currently requires exactly two temporal blocks")
        if encoder_config.get("context_teacher_mode", "context_only_full_clip_teacher") != "context_only_full_clip_teacher":
            raise ValueError("Unsupported JEPA context_teacher_mode")
        self.vj_predictor = VisionTransformerPredictorAC(
            rope_version=self.config.framework.vj2_model.get("rope_version", "legacy"),
            num_frames=self.config.framework.vj2_model.num_frames//tubelet_size,
            img_size=(self.vj_encoder_adapter.image_size, self.vj_encoder_adapter.image_size),
            patch_size=self.vj_encoder_adapter.patch_size,
            tubelet_size=1,
            depth=self.config.framework.vj2_model.depth,
            num_heads=self.config.framework.vj2_model.num_heads,
            embed_dim=self.vj_encoder.config.hidden_size * 2, # multi view
            action_embed_dim=self.qwen_vl_interface.model.config.hidden_size,
            num_add_tokens=self.config.framework.vj2_model.num_action_tokens_per_timestep,
        )
        self.replace_prompt = "".join(
            [each * self.config.framework.vj2_model.num_action_tokens_per_timestep for each in
             action_tokens[:self.config.framework.vj2_model.num_frames//tubelet_size - 1]]
        )

        self.embodied_replace_prompt = "".join([embodied_action_token * self.config.framework.vj2_model.num_embodied_action_tokens_per_instruction])
        subtask_config = self.config.framework.get("subtask", {})
        self.subtask_enabled = bool(subtask_config.get("enabled", False))
        self.subtask_use_state = bool(subtask_config.get("use_state", False))
        self.subtask_loss_weight = float(subtask_config.get("loss_weight", 0.1))
        if self.subtask_loss_weight < 0:
            raise ValueError("subtask.loss_weight must be non-negative")
        if self.subtask_enabled:
            self.subtask_token = "<|subtask|>"
            tokenizer = self.qwen_vl_interface.processor.tokenizer
            if self.subtask_token not in tokenizer.get_vocab():
                tokenizer.add_tokens([self.subtask_token], special_tokens=True)
            self.subtask_token_id = tokenizer.convert_tokens_to_ids(self.subtask_token)
            if self.qwen_vl_interface.model.get_input_embeddings().weight.shape[0] < len(tokenizer):
                self.qwen_vl_interface.model.resize_token_embeddings(len(tokenizer))
            hidden = self.qwen_vl_interface.model.config.hidden_size
            if self.subtask_use_state:
                if self.action_model.state_encoder is None:
                    raise ValueError("State-aware subtask readout requires action_model.state_encoder")
                self.subtask_head = StateAwareSubtaskHead(hidden, self.action_model.input_embedding_dim, int(subtask_config.get("hidden_dim", 512)), int(subtask_config.get("num_classes", 3)))
            else:
                # Preserve legacy keys and shapes for old readout checkpoints.
                self.subtask_head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden // 2), nn.GELU(), nn.Linear(hidden // 2, int(subtask_config.get("num_classes", 3))))


    def train(self, mode: bool = True):
        super().train(mode)
        if not any(parameter.requires_grad for parameter in self.vj_encoder.parameters()):
            self.vj_encoder.eval()
        return self

    def _task_prompt(self, template):
        template = str(template or "")
        if not self.subtask_enabled:
            return template.replace("{subtask}", "")
        # Put the readout AFTER action queries so causal Qwen action embeddings
        # cannot consume it inside Qwen. Optional FM conditioning appends its
        # hidden state explicitly after Qwen, without injecting a stage label.
        template = template.replace("{subtask}", "").replace(self.subtask_token, "")
        return template + "\n" + self.subtask_token

    def _encode_current_state(self, state, reference, batch_size):
        if state is None:
            if getattr(self, "subtask_use_state", False):
                raise ValueError("State-aware subtask readout requires the current state during training and inference")
            return None
        if isinstance(state, torch.Tensor):
            state_tensor = state.to(device=reference.device)
        elif isinstance(state, list) and state and all(isinstance(value, torch.Tensor) for value in state):
            state_tensor = torch.stack(state).to(device=reference.device)
        else:
            state_tensor = torch.as_tensor(np.asarray(state), device=reference.device)
        return self.action_model.encode_state(state_tensor, batch_size=batch_size)

    def _subtask_hidden(self, hidden, input_ids):
        mask = input_ids == self.subtask_token_id
        if not torch.all(mask.sum(-1) == 1):
            raise ValueError("Every prompt must contain exactly one independent subtask token")
        return hidden[mask]

    def _action_condition_tokens(self, embodied_tokens, hidden, input_ids):
        """Shared train/inference FM context; never uses labels or classifier logits."""
        if not getattr(self, "subtask_condition_action", False):
            return embodied_tokens
        if not self.subtask_enabled:
            raise ValueError("subtask.condition_action requires subtask.enabled=true")
        # Keep the graph live: action loss also trains the stage representation.
        stage_token = self._subtask_hidden(hidden, input_ids).unsqueeze(1)
        return torch.cat((embodied_tokens, stage_token), dim=1)

    def _subtask_logits(self, hidden, input_ids, state_features=None):
        stage_hidden = self._subtask_hidden(hidden, input_ids)
        if getattr(self, "subtask_use_state", False):
            return self.subtask_head(stage_hidden, state_features)
        return self.subtask_head(stage_hidden.to(dtype=self.subtask_head[0].weight.dtype))

    def _compute_world_model_loss(self, batch_videos, action_tokens, video_frame_valid=None, return_latents=False):
        video = torch.as_tensor(batch_videos)
        if video.ndim != 6 or video.shape[3] != 3:
            raise ValueError("Expected world-model video [B,V,T,3,H,W]")
        b, v, t, _, _, _ = video.shape
        tubelet = self.vj_encoder_adapter.tubelet_size
        if t != 2 * tubelet:
            raise ValueError("WM supervision requires exactly two complete temporal blocks")
        valid = torch.ones((b, v, t), dtype=torch.bool, device=video.device) if video_frame_valid is None else torch.as_tensor(video_frame_valid, device=video.device, dtype=torch.bool)
        if valid.shape != (b, v, t):
            raise ValueError("Video validity shape must match [B,V,T]")
        # Teacher attention is noncausal. Invalid pixels must never influence
        # other latents, even when their own loss position is masked.
        video = torch.where(valid[..., None, None, None], video, torch.zeros_like(video))
        context = self.vj_encoder_adapter.fuse_views(self.vj_encoder_adapter.encode_context(video[:, :, :tubelet]))
        teacher = self.vj_encoder_adapter.fuse_views(self.vj_encoder_adapter.encode_teacher(video))
        target = teacher[:, 1:].detach()
        prediction = self.vj_predictor(context.flatten(1, 2), action_tokens)
        if prediction.shape != target.flatten(1, 2).shape:
            raise ValueError("Predictor output does not match teacher temporal/spatial grid")
        prediction = prediction.reshape_as(target)
        loss = masked_world_model_loss(prediction, target, video_pair_validity(valid, tubelet))
        if return_latents:
            return loss, {"context": context, "target": target, "prediction": prediction}
        return loss

    def configure_action_normalization_stats(self, action_stats: dict) -> None:
        """Configure train-split action statistics used by geometry losses."""

        self.action_model.configure_action_normalization_stats(action_stats)

    def expand_tokenizer(self, 
                         tokenizer: AutoTokenizer,
                         special_action_token: str = "<|action_{}|>",
                         max_action_tokens: int = 32,
                         embodied_action_token: str = "<|embodied_action|>"):
        action_tokens, action_token_ids = [], []
        for i in range(0, max_action_tokens):
            action_token_i = special_action_token.format(i)
            action_tokens.append(action_token_i)
            if action_token_i not in tokenizer.get_vocab():
                added = tokenizer.add_tokens([action_token_i], special_tokens=True)
                if added == 0:
                    logger.warning(f"Warning: 0 tokens added (they may already exist) action_token_i: {action_token_i}.")
            action_token_id = tokenizer.convert_tokens_to_ids(action_token_i)    
            action_token_ids.append(action_token_id)
        
        if embodied_action_token not in tokenizer.get_vocab():
            added = tokenizer.add_tokens([embodied_action_token], special_tokens=True)
            if added == 0:
                logger.warning(f"Warning: 0 tokens added (they may already exist) embodied_action_token: {embodied_action_token}.")
        embodied_action_token_id = tokenizer.convert_tokens_to_ids(embodied_action_token)

        vla_embedding_size = self.qwen_vl_interface.model.get_input_embeddings().weight.size(0)
        if vla_embedding_size < len(tokenizer):
            # 2) resize embeddings of vla
            self.qwen_vl_interface.model.resize_token_embeddings(len(tokenizer))
        logger.info(f"Model embedding size: {vla_embedding_size} ;tokenizer.vocab_size: {len(tokenizer)}")
        return action_tokens, action_token_ids, embodied_action_token_id

    def forward(
        self,
        examples: List[dict] = None,
        **kwargs,
    ) -> Tuple:
        """

        """
        action_loss_reduction = kwargs.pop("action_loss_reduction", "mean")
        return_subtask_logits = kwargs.pop("return_subtask_logits", False)
        return_diagnostic_hidden = kwargs.pop("return_diagnostic_hidden", False)
        if kwargs:
            raise TypeError(f"Unexpected VLA-JEPA forward kwargs: {sorted(kwargs)}")
        batch_images = [example["image"] for example in examples]  # [B, [PIL.Image]]
        batch_videos = [example["video"] for example in examples]  #  [B, V, T, H, W, 3]
        instructions = [example["lang"] for example in examples]  # [B, str]
        actions = [example["action"]for example in examples] if "action" in examples[0] else None # label [B， len, 7]
        
        if getattr(self, "subtask_use_state", False) and not all("state" in example for example in examples):
            raise ValueError("Every state-aware training example requires current state")
        state = [example["state"] for example in examples] if "state" in examples[0] else None  # [B, 1, state_dim]

        """
        if self.action_model.device == torch.device("cuda:0") and "action" in examples[0]:
            print(batch_videos[0].shape) #[V, T, H, W, 3]
            print(instructions[0])
            print(actions[0].shape) # [T-1, action_dim]
            print(state[0].shape) if state is not None else print("No state") #[state_dim]
            print(len(batch_videos), len(instructions), len(actions), len(state) if state is not None else "No state")
            from diffusers.utils import export_to_video
            export_to_video(batch_videos[0][0]/255.0, "data_view_0.mp4")
            export_to_video(batch_videos[0][1]/255.0, "data_view_1.mp4")
            batch_images[0][0].save("data_image_view_0.png")
            batch_images[0][1].save("data_image_view_1.png")
            #print(self.action_tokens)
            print(self.replace_prompt)
            print(self.action_token_ids)
        elif self.action_model.device == torch.device("cuda:0") and "action" not in examples[0]:
            print(batch_videos[0].shape) #[V, T, H, W, 3]
            print(instructions[0])
            print(len(batch_videos), len(instructions))
            from diffusers.utils import export_to_video
            export_to_video(batch_videos[0][0]/255.0, "video_view_0.mp4")
            export_to_video(batch_videos[0][1]/255.0, "video_view_1.mp4")
            batch_images[0][0].save("video_image_view_0.png")
        exit()
        """
        
        

        #[print(each.shape, end=";") for each in batch_videos]
        batch_videos = np.stack(batch_videos)  #  [B, V, T, H, W, 3]
        batch_videos = batch_videos.transpose(0,1,2,5,3,4)  # [B, V, T, 3, H, W]

        # Step 1: QWenVL input format
        if actions is not None:
            qwen_inputs = self.qwen_vl_interface.build_qwenvl_inputs(
                images=batch_images, 
                instructions=instructions,
                prompt_replace_dict={"{actions}":self.replace_prompt, "{e_actions}":self.embodied_replace_prompt},
                prompt_template=self._task_prompt(self.config.datasets.vla_data.get("CoT_prompt", "")))
        else:
            qwen_inputs = self.qwen_vl_interface.build_qwenvl_inputs(
                images=batch_images, 
                instructions=instructions,
                prompt_replace_dict={"{actions}":self.replace_prompt},
                prompt_template=self._task_prompt(self.config.datasets.video_data.get("CoT_prompt", "")))
        
        action_indices = torch.isin(qwen_inputs['input_ids'], torch.tensor(self.action_token_ids, device=qwen_inputs['input_ids'].device))
        action_indices = action_indices.nonzero(as_tuple=True)

        # TODO action condition tokens
        #embodied_action_indices = torch.isin(qwen_inputs['input_ids'], torch.tensor([self.embodied_action_token_id], device=qwen_inputs['input_ids'].device))
        embodied_action_indices = torch.isin(qwen_inputs['input_ids'], torch.tensor([self.embodied_action_token_id], device=qwen_inputs['input_ids'].device))
        embodied_action_indices = embodied_action_indices.nonzero(as_tuple=True)
        
        with torch.autocast("cuda", dtype=torch.bfloat16):
            qwenvl_outputs = self.qwen_vl_interface(
                **qwen_inputs,
                output_attentions=False,
                output_hidden_states=True,
                return_dict=True,
            )
            # last_hidden_state: [B, seq_len, H]
            last_hidden = qwenvl_outputs.hidden_states[-1]   # [B, L, H]
            B, _, H = last_hidden.shape
            action_tokens = last_hidden[action_indices[0], action_indices[1], :].view(B, -1, H)  # [B, action_len, H]
            embodied_action_tokens = last_hidden[embodied_action_indices[0], embodied_action_indices[1], :].view(B, -1, H)  # [B, action_len, H]
            # One current-state encoding is shared by auxiliary readout and DiT.
            state_features = self._encode_current_state(state, last_hidden, B)

            video_valid = np.stack([
                example.get("video_frame_valid", ~np.asarray(example.get("video_is_pad", np.zeros(example["video"].shape[:2], dtype=bool)), dtype=bool))
                for example in examples
            ])
            teacher_forcing_wm_loss = self._compute_world_model_loss(batch_videos, action_tokens, video_valid)
            auxiliary = {"wm_loss": teacher_forcing_wm_loss * float(self.config.trainer.get("wm_loss_weight", 0.1))}
            if self.subtask_enabled:
                logits = self._subtask_logits(last_hidden, qwen_inputs["input_ids"], state_features)
                labels = torch.tensor([example["stage_dense"] for example in examples], device=logits.device, dtype=torch.long)
                # A real episode tail can have no future action-window label.
                # Sum/clamp avoids mean CE NaN when an entire microbatch is ignored.
                stage_sum = F.cross_entropy(logits.float(), labels, ignore_index=IGNORE_INDEX, reduction="sum")
                auxiliary["subtask_loss"] = stage_sum / (labels != IGNORE_INDEX).sum().clamp_min(1) * self.subtask_loss_weight
                if return_subtask_logits:
                    auxiliary["subtask_logits"] = logits
            if return_diagnostic_hidden:
                auxiliary["diagnostic_shared_hidden"] = qwenvl_outputs.hidden_states[-2]
        if "action" not in examples[0]:
            return auxiliary

        # Step 4: Action Expert Forward and Loss
        with torch.autocast("cuda", dtype=torch.float32):
            # 标签对齐：取最后 chunk_len 段
            actions = torch.tensor(
                np.array(actions), device=last_hidden.device, dtype=last_hidden.dtype
            )  # [B, T_full, action_dim]
            actions_target = actions[:, -(self.future_action_window_size+1):, :]  # (B, chunk_len, action_dim)

            repeated_diffusion_steps = (
                self.config.trainer.get("repeated_diffusion_steps", 4) if self.config and self.config.trainer else 4
            )
            action_valid = torch.as_tensor(np.stack([
                example.get("action_loss_valid", ~np.asarray(example.get("action_is_pad", np.zeros(len(example["action"]), dtype=bool)), dtype=bool))
                for example in examples
            ]), dtype=torch.bool, device=actions_target.device)[:, -actions_target.shape[1]:]
            actions_target_repeated = actions_target.repeat(repeated_diffusion_steps, 1, 1)
            action_condition_tokens = self._action_condition_tokens(
                embodied_action_tokens, last_hidden, qwen_inputs["input_ids"])
            embodied_action_repeated = action_condition_tokens.repeat(repeated_diffusion_steps, 1, 1)
            
            state_features_repeated = state_features.repeat(repeated_diffusion_steps, 1, 1) if state_features is not None else None

            action_loss_components_repeated = self.action_model(
                embodied_action_repeated,
                actions_target_repeated,
                state_features=state_features_repeated,
                reduction="none",
                return_loss_components=True,
                action_loss_valid=action_valid.repeat(repeated_diffusion_steps, 1),
            )
            action_loss_components = {}
            for name, repeated_value in action_loss_components_repeated.items():
                per_sample_value = repeated_value.reshape(
                    repeated_diffusion_steps, len(examples)
                ).mean(dim=0)
                if action_loss_reduction == "none":
                    action_loss_components[name] = per_sample_value
                elif action_loss_reduction == "mean":
                    action_loss_components[name] = per_sample_value.mean()
                else:
                    raise ValueError(f"Unsupported action loss reduction: {action_loss_reduction}")

        return {**action_loss_components, **auxiliary}

    @torch.inference_mode()
    def predict_action(
        self,
        batch_images: List[List[Image.Image]],  # Batch of PIL Image list as [view1, view2]
        instructions: List[str],
        state: Optional[np.ndarray] = None,
        **kwargs: str,
    ) -> np.ndarray:
        """
        推理：Qwen 编码当前观测，再通过 Flow Matching 积分生成动作片段。

        Steps:
          1. Resize images to training resolution (if specified)
          2. Encode with QwenVL (hidden states retained)
          6. Return normalized action trajectory

        Args:
            batch_images: List of samples; each sample is List[PIL.Image] (multi-view).
            instructions: List[str] natural language task instructions.
            state: Current normalized joint/proprioceptive state, when configured.
            **kwargs: return_subtask_logits requests the optional phase readout.

        Returns:
            dict:
                normalized_actions (np.ndarray): Float32 [B, T, action_dim], Flow Matching samples.
        """
        if getattr(self, "subtask_use_state", False) and state is None:
            raise ValueError("State-aware inference requires current state even when logits are not requested")
        train_obs_image_size = self.config.datasets.vla_data.get("resolution_size", self.config.datasets.vla_data.get("image_size", 224))
        if train_obs_image_size:
            if not isinstance(train_obs_image_size, int):
                sizes = tuple(train_obs_image_size)
                if len(sizes) != 2 or sizes[0] != sizes[1]:
                    raise ValueError("Qwen geometry requires a square configured resolution")
                train_obs_image_size = sizes[0]
            policy = self.config.datasets.vla_data.get("image_geometry_policy", "square_warp")
            batch_images = [[transform_pil_image(image, int(train_obs_image_size), policy) for image in views] for views in batch_images]
    
        # Step 1: QWenVL input format
        qwen_inputs = self.qwen_vl_interface.build_qwenvl_inputs(
            images=batch_images, 
            instructions=instructions,
            prompt_replace_dict={"{actions}":self.replace_prompt, "{e_actions}":self.embodied_replace_prompt},
            prompt_template=self._task_prompt(self.config.datasets.vla_data.get("CoT_prompt", "")))
        
        embodied_action_indices = torch.isin(qwen_inputs['input_ids'], torch.tensor([self.embodied_action_token_id], device=qwen_inputs['input_ids'].device))
        #embodied_action_indices = ~torch.isin(qwen_inputs['input_ids'], torch.tensor(self.action_token_ids, device=qwen_inputs['input_ids'].device))
        embodied_action_indices = embodied_action_indices.nonzero(as_tuple=True)

        with torch.autocast("cuda", dtype=torch.bfloat16):
            qwenvl_outputs = self.qwen_vl_interface(
                **qwen_inputs,
                output_attentions=False,
                output_hidden_states=True,
                return_dict=True,
            )
            # last_hidden_state: [B, seq_len, H]
            last_hidden = qwenvl_outputs.hidden_states[-1]   # [B, L, H]
            B, _, H = last_hidden.shape
            embodied_action_tokens = last_hidden[embodied_action_indices[0], embodied_action_indices[1], :].view(B, -1, H)

        state_features = self._encode_current_state(state, last_hidden, B)
        action_condition_tokens = self._action_condition_tokens(
            embodied_action_tokens, last_hidden, qwen_inputs["input_ids"])
        # Step 4: Action Expert Forward and Loss
        with torch.autocast("cuda", dtype=torch.float32):
            sampling = self.action_model.predict_action(
                action_condition_tokens, state_features=state_features,
                generator=kwargs.get('fm_generator'),
                return_initial_noise=bool(kwargs.get('return_fm_noise', False)),
                rtc_action_prefix=kwargs.get('rtc_action_prefix'),
                rtc_prefix_lengths=kwargs.get('rtc_prefix_lengths'))
            if kwargs.get('return_fm_noise', False):
                pred_actions, initial_noise = sampling
            else:
                pred_actions = sampling

        normalized_actions = pred_actions.detach().float().cpu().numpy()
        result = {"normalized_actions": normalized_actions, "embodied_action_tokens": embodied_action_tokens.to(dtype=torch.float32).detach().cpu().numpy()}
        if kwargs.get('return_fm_noise', False):
            result['fm_initial_noise'] = initial_noise.detach().float().cpu().numpy()
        if kwargs.get("return_subtask_logits", False):
            if not self.subtask_enabled:
                raise ValueError("Subtask readout is not enabled")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                result["subtask_logits"] = self._subtask_logits(last_hidden, qwen_inputs["input_ids"], state_features).float().cpu().numpy()
        return result



if __name__ == "__main__":
    from omegaconf import OmegaConf
    import debugpy
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_yaml", type=str, default="./starVLA/config/training/starvla_cotrain_oxe.yaml", help="Path to YAML config")
    args, clipargs = parser.parse_known_args()

    debugpy.listen(("localhost", 10092))
    print("🔍 Rank 0 waiting for debugger attach on port 10092...")
    debugpy.wait_for_client()

    cfg = OmegaConf.load(args.config_yaml)
    # try get model
    cfg.framework.qwenvl.base_vlm = "./playground/Pretrained_models/Qwen3-VL-4B-Instruct"
     
    model: Qwen_GR00T = Qwen_GR00T(cfg)
    print(model)



    # fake sample 
    image = Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))
    # Create a sample
    sample = {
        "action": np.random.uniform(-1, 1, size=(16, 7)).astype(np.float16), # action_chunk, action_dim
        "image": [image, image], # two views
        "lang": "This is a fake for testing.",
        "state" : np.random.uniform(-1, 1, size=(1, 7)).astype(np.float16), # chunk, state_dim
    }

    batch  = [sample, sample]  # batch size 2
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    forward_output = model(batch)
    action_loss = forward_output['action_loss']
    print(f"Action Loss: {action_loss.item()}")

    # test predict action
    predict_output = model.predict_action(batch_images=[batch[0]["image"]], instructions=[batch[0]["lang"]], state=[batch[0]["state"]])
    normalized_actions = predict_output['normalized_actions']
    print(f"Unnormalized Action: {normalized_actions}")

    # # Advance: try forward model with dataloader
    # # can be fake sample， but here get from dataloader for simpler
    # from starVLA.dataloader.lerobot_datasets import get_vla_dataset, collate_fn

    # vla_dataset_cfg = cfg.datasets.vla_data
    # dataset = get_vla_dataset(data_cfg=vla_dataset_cfg)

    # from torch.utils.data import DataLoader

    # train_dataloader = DataLoader(
    #     dataset,
    #     batch_size=2,
    #     num_workers=1,  # For Debug
    #     collate_fn=collate_fn,
    # )
    # # 
    # for batch in tqdm(train_dataloader, desc="Processing Batches"):
    #     batch
    #     break

    # # try get model
    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # model = model.to(device)
    # model(batch)

    # action = model.predict_action(batch_images=[batch[0]["image"]], instructions=[batch[0]["lang"]])

    # # fake state
    # for ba in batch:
    #     ba["state"] = ba["action"][0][None]

    # model(batch)
    # action = model.predict_action(batch_images=[batch[0]["image"]], instructions=[batch[0]["lang"]], state=[batch[0]["state"]])
