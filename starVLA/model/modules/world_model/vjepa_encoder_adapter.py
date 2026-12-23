"""Version-specific V-JEPA input handling without additional module registration."""

import torch
import torch.nn.functional as F


class VJEPA21VideoProcessor:
    """Resize RGB video to a square and apply explicit ImageNet normalization.

    Inputs are raw 0..255 values in [T, C, H, W], including floating-point
    inputs. This intentionally never guesses the scale from image contents.
    The dataset already supplies square frames at the configured resolution.
    """

    def __init__(self, image_size=384):
        self.image_size = image_size

    def __call__(self, videos, return_tensors="pt"):
        if return_tensors != "pt":
            raise ValueError("V-JEPA 2.1 preprocessing only supports return_tensors='pt'")
        frames = torch.as_tensor(videos)
        if frames.ndim != 4 or frames.shape[1] != 3:
            raise ValueError(f"Expected RGB video [T,3,H,W], got {tuple(frames.shape)}")
        frames = frames.to(dtype=torch.float32)
        if not torch.isfinite(frames).all() or frames.min() < 0 or frames.max() > 255:
            raise ValueError("V-JEPA 2.1 video values must be finite raw RGB in [0,255]")
        if frames.shape[-2:] != (self.image_size, self.image_size):
            frames = F.interpolate(
                frames, size=(self.image_size, self.image_size),
                mode="bilinear", align_corners=False, antialias=True,
            )
        mean = frames.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = frames.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        frames = (frames / 255.0 - mean) / std
        return {"pixel_values_videos": frames.unsqueeze(0)}


class VJEPAEncoderAdapter:
    """Plain Python adapter; the owner alone registers ``vj_encoder``.

    Both versions accept raw [B,T,3,H,W] here. Only the 2.1 branch converts
    the processed tensor to [B,3,T,H,W] before calling the encoder.
    """

    def __init__(self, encoder, processor=None, encoder_family="auto", geometry_preprocessed=False):
        self.encoder = encoder
        self.geometry_preprocessed = geometry_preprocessed
        config = encoder.config
        self.model_type = config.model_type
        if self.model_type not in ("vjepa2", "vjepa21"):
            raise ValueError(f"Unsupported V-JEPA model_type: {self.model_type!r}")
        if encoder_family not in ("auto", self.model_type):
            raise ValueError(
                f"encoder_family={encoder_family!r} does not match model_type={self.model_type!r}"
            )
        self.image_size = getattr(config, "image_size", None)
        if self.image_size is None:
            self.image_size = getattr(config, "crop_size", None)
        if self.image_size is None:
            raise ValueError("V-JEPA config contains neither image_size nor crop_size")
        self.patch_size = config.patch_size
        self.tubelet_size = config.tubelet_size
        self.hidden_size = config.hidden_size
        if self.model_type == "vjepa21":
            expected = (384, 16, 2, 1024)
            actual = (self.image_size, self.patch_size, self.tubelet_size, self.hidden_size)
            if actual != expected:
                raise ValueError(f"Expected V-JEPA 2.1 ViT-L/16 384 config {expected}, got {actual}")
            self.processor = VJEPA21VideoProcessor(self.image_size)
        else:
            if processor is None:
                raise ValueError("V-JEPA 2.0 requires its original pretrained video processor")
            self.processor = processor

    def preprocess(self, batch_videos):
        if batch_videos.ndim != 5 or batch_videos.shape[2] != 3:
            raise ValueError(f"Expected RGB videos [B,T,3,H,W], got {tuple(batch_videos.shape)}")
        if batch_videos.shape[0] == 0 or batch_videos.shape[1] == 0:
            raise ValueError("V-JEPA videos must have a nonempty batch and time dimension")
        if self.geometry_preprocessed and tuple(batch_videos.shape[-2:]) != (self.image_size, self.image_size):
            raise ValueError("Dataset geometry must produce the encoder's exact square resolution")
        processor_kwargs = {"do_resize": False, "do_center_crop": False} if self.geometry_preprocessed and self.model_type == "vjepa2" else {}
        input_videos = torch.cat([
            self.processor(videos=video, return_tensors="pt", **processor_kwargs)["pixel_values_videos"].to(self.encoder.device)
            for video in batch_videos
        ], dim=0)
        if input_videos.ndim != 5 or input_videos.shape[2] != 3:
            raise ValueError(f"Video processor must return [B,T,3,H,W], got {tuple(input_videos.shape)}")
        if self.model_type == "vjepa21":
            input_videos = input_videos.permute(0, 2, 1, 3, 4).contiguous()
            if input_videos.shape[1] != 3:
                raise ValueError("V-JEPA 2.1 requires [B,3,T,H,W]")
        return input_videos

    def encode(self, batch_videos):
        # Trainer/model.train() must never enable dropout in a frozen teacher.
        if not any(parameter.requires_grad for parameter in self.encoder.parameters()):
            self.encoder.eval()
        input_videos = self.preprocess(batch_videos)
        with torch.no_grad():
            return self.encoder.get_vision_features(pixel_values_videos=input_videos)


    def _encode_grid(self, video):
        if video.ndim != 6 or video.shape[3] != 3:
            raise ValueError("Expected multi-view video [B,V,T,3,H,W]")
        b, v, t, c, h, w = video.shape
        if t == 0 or t % self.tubelet_size or (h, w) != (self.image_size, self.image_size):
            raise ValueError("Video must contain complete tubelets at the configured encoder resolution")
        spatial = (self.image_size // self.patch_size) ** 2
        output = self.encode(video.reshape(b * v, t, c, h, w))
        expected = (b * v, t // self.tubelet_size * spatial, self.hidden_size)
        if tuple(output.shape) != expected:
            raise ValueError(f"Encoder token grid mismatch: expected {expected}, got {tuple(output.shape)}")
        return output.reshape(b, v, t // self.tubelet_size, spatial, self.hidden_size)

    def encode_context(self, video):
        return self._encode_grid(video)

    def encode_teacher(self, video):
        return self._encode_grid(video)

    @staticmethod
    def fuse_views(latents):
        return fuse_views(latents)


def fuse_views(latents):
    """Fuse each sample's own cameras, preserving temporal/spatial token order."""
    if latents.ndim != 5:
        raise ValueError("Expected latents [B,V,T,S,D]")
    b, v, t, s, d = latents.shape
    return latents.permute(0, 2, 3, 1, 4).contiguous().reshape(b, t, s, v * d)


def load_vjepa_encoder(base_encoder, trust_remote_code=False):
    """Fail closed on any missing, unexpected, or mismatched pretrained weights."""
    from transformers import AutoModel
    encoder, info = AutoModel.from_pretrained(
        base_encoder, trust_remote_code=trust_remote_code, output_loading_info=True,
    )
    problems = {name: info.get(name, []) for name in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs") if info.get(name)}
    print(f"V-JEPA pretrained loading information: {info}")
    if problems:
        raise ValueError(f"V-JEPA encoder checkpoint failed strict loading validation: {problems}")
    return encoder
