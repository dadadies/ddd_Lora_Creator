import os
import torch
from diffusers import StableDiffusionPipeline, StableDiffusionXLPipeline
from peft import LoraConfig, get_peft_model


log = None


def _get_logger():
    global log
    if log is None:
        from utils.logging import get_logger
        log = get_logger("lora_trainer")
    return log


MODEL_REGISTRY = {
    "sd15": {
        "repo": "runwayml/stable-diffusion-v1-5",
        "resolution": 512,
        "pipe_class": StableDiffusionPipeline,
        "min_vram_gb": 8,
    },
    "sdxl": {
        "repo": "stabilityai/stable-diffusion-xl-base-1.0",
        "resolution": 1024,
        "pipe_class": StableDiffusionXLPipeline,
        "min_vram_gb": 12,
    },
}


def get_model_type(path_or_name):
    name = path_or_name.lower()
    if "xl" in name:
        return "sdxl"
    return "sd15"


def load_base_model(model_path_or_name, model_type=None, device="cuda"):
    log = _get_logger()
    
    if model_type is None:
        model_type = get_model_type(model_path_or_name)

    info = MODEL_REGISTRY[model_type]

    if os.path.isfile(model_path_or_name):
        log.info(f"Loading local model: {model_path_or_name}")
        
        import shutil
        import tempfile
        import uuid
        
        temp_dir = os.path.join(tempfile.gettempdir(), f"lora_trainer_{uuid.uuid4().hex[:8]}")
        os.makedirs(temp_dir, exist_ok=True)
        
        temp_model_path = os.path.join(temp_dir, os.path.basename(model_path_or_name))
        try:
            shutil.copy2(model_path_or_name, temp_model_path)
            log.info(f"Copied model to temp location: {temp_model_path}")
        except Exception as copy_err:
            log.warning(f"Could not copy model to temp: {copy_err}, trying direct load")
            temp_model_path = model_path_or_name
        
        try:
            pipe = info["pipe_class"].from_single_file(
                temp_model_path,
                torch_dtype=torch.float16,
            )
        except Exception as e:
            log.warning(f"Load from temp failed: {e}")
            try:
                pipe = info["pipe_class"].from_single_file(
                    model_path_or_name,
                    torch_dtype=torch.float16,
                )
            except Exception as e2:
                if os.path.exists(temp_dir):
                    try:
                        shutil.rmtree(temp_dir)
                    except:
                        pass
                log.error(f"Local model load failed: {e2}")
                raise Exception(
                    f"Failed to load local model. Try these solutions:\n"
                    f"1. Make sure the file isn't corrupted\n"
                    f"2. Try re-downloading the model\n"
                    f"3. Clear HuggingFace cache in: C:\\Users\\dadad\\.cache\\huggingface\\hub\\\n"
                    f"Original error: {e2}"
                )
        
        if os.path.exists(temp_dir):
            try:
                shutil.rmtree(temp_dir)
            except:
                pass
    else:
        pipe = info["pipe_class"].from_pretrained(
            model_path_or_name,
            torch_dtype=torch.float16,
            variant="fp16" if model_type == "sdxl" else None,
        )

    pipe = pipe.to(device)

    return pipe, model_type, info


def inject_lora(unet, config):
    lora_config = LoraConfig(
        r=config["rank"],
        lora_alpha=config["alpha"],
        target_modules=config["target_modules"],
        lora_dropout=0.0,
        bias="none",
    )
    unet = get_peft_model(unet, lora_config)
    return unet


def save_lora(unet, output_dir, filename):
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, f"{filename}.safetensors")
    unet.save_pretrained(output_dir, safe_serialization=True)

    peft_path = os.path.join(output_dir, "adapter_model.safetensors")
    if os.path.exists(peft_path):
        os.rename(peft_path, path)

    return path
