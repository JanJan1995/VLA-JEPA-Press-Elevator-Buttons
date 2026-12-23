"""One RGB uint8 geometry contract for training video, Qwen images, and inference."""
import numpy as np
from PIL import Image


def rgb_geometry(image, output_size, policy="square_warp"):
    image = np.asarray(image)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Image geometry requires RGB uint8 [H,W,3] before normalization")
    if isinstance(output_size, bool) or not isinstance(output_size, (int, np.integer)) or output_size <= 0:
        raise ValueError("Image geometry requires a positive integer output size")
    if policy not in ("square_warp", "crop", "letterbox"):
        raise ValueError(f"Unknown image geometry policy: {policy}")
    height, width = image.shape[:2]
    if min(height, width) == 0:
        raise ValueError("Cannot transform an empty RGB image")
    if (height, width) == (output_size, output_size):
        return image.copy()
    source = Image.fromarray(image)
    if policy == "square_warp":
        # Keep the previous PIL image-path interpolation for legacy policies.
        result = source.resize((output_size, output_size), resample=Image.Resampling.BICUBIC)
    else:
        scale = output_size / (max(height, width) if policy == "letterbox" else min(height, width))
        resized_width, resized_height = max(1, round(width * scale)), max(1, round(height * scale))
        resized = source.resize((resized_width, resized_height), resample=Image.Resampling.BILINEAR)
        if policy == "letterbox":
            result = Image.new("RGB", (output_size, output_size), (0, 0, 0))
            result.paste(resized, ((output_size - resized_width) // 2, (output_size - resized_height) // 2))
        else:
            left, top = (resized_width - output_size) // 2, (resized_height - output_size) // 2
            result = resized.crop((left, top, left + output_size, top + output_size))
    return np.asarray(result).copy()


def transform_pil_image(image, output_size, policy="square_warp"):
    if not isinstance(image, Image.Image):
        raise ValueError("Expected a PIL camera image")
    return Image.fromarray(rgb_geometry(np.asarray(image.convert("RGB")), output_size, policy))
