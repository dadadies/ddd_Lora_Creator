import os
from pathlib import Path


def get_gpu_info():
    import torch
    if not torch.cuda.is_available():
        return None
    name = torch.cuda.get_device_name(0)
    props = torch.cuda.get_device_properties(0)
    total_bytes = getattr(props, "total_memory", None)
    if total_bytes is None:
        total_bytes = getattr(props, "total_mem", 0)
    vram_gb = total_bytes / (1024**3)
    return {"name": name, "vram_gb": round(vram_gb, 1)}


def check_vram(required_gb):
    info = get_gpu_info()
    if info is None:
        return False, "No CUDA GPU detected. A GPU with CUDA support is required."
    if info["vram_gb"] < required_gb:
        return False, (
            f"Your GPU ({info['name']}, {info['vram_gb']}GB) has less than the "
            f"recommended {required_gb}GB VRAM. Training may be slow or fail."
        )
    return True, f"GPU: {info['name']} ({info['vram_gb']}GB VRAM) — looks good."


def scan_directory(path):
    extensions = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
    images = []
    captions = []
    if not os.path.isdir(path):
        return images, captions
    for f in sorted(os.listdir(path)):
        ext = os.path.splitext(f)[1].lower()
        if ext in extensions:
            images.append(f)
            txt = os.path.splitext(f)[0] + ".txt"
            if os.path.exists(os.path.join(path, txt)):
                captions.append(txt)
    return images, captions


def find_comfyui_loras_dir():
    common_paths = [
        os.path.expanduser("~/ComfyUI/models/loras"),
        "C:/ComfyUI/models/loras",
        "./ComfyUI/models/loras",
    ]
    for p in common_paths:
        if os.path.isdir(p):
            return p
    return None


def estimate_training_time(num_images, steps, vram_gb):
    seconds_per_step = 0.5
    if vram_gb and vram_gb < 10:
        seconds_per_step = 1.0
    elif vram_gb and vram_gb >= 24:
        seconds_per_step = 0.3
    total_seconds = steps * seconds_per_step
    minutes = total_seconds / 60
    if minutes < 1:
        return f"~{int(total_seconds)} seconds"
    elif minutes < 60:
        return f"~{int(minutes)} minutes"
    else:
        hours = minutes / 60
        return f"~{hours:.1f} hours"
