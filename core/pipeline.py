import os
import torch
import torch.nn.functional as F
from PIL import Image
from .dataset import LoRADataset
from .model import inject_lora, save_lora
from utils.logging import get_logger

log = get_logger("lora_trainer")


class TrainingState:
    def __init__(self):
        self.is_training: bool = False
        self.should_stop: bool = False
        self.current_step: int = 0
        self.total_steps: int = 0
        self.loss: float = 0.0
        self.loss_history: list = []
        self.preview_image = None
        self.status: str = "idle"
        self.error: str | None = None

    def reset(self):
        self.__init__()


state = TrainingState()


def get_state():
    return state


def stop_training():
    state.should_stop = True


def run_training(pipe, unet, data_dir, config, output_dir, filename, device="cuda"):
    state.reset()
    state.is_training = True
    state.status = "preparing"
    state.total_steps = config["steps"]

    log.info(f"Preparing training: data_dir={data_dir}, output={output_dir}/{filename}")
    log.debug(f"Config: {config}")

    resolution = 512 if config.get("model_type") == "sd15" else 1024
    augment = config.get("augment", True)
    dataset = LoRADataset(data_dir, resolution=resolution, augment=augment)
    total_images, captioned = dataset.get_stats()

    log.info(f"Dataset loaded: {total_images} images, {captioned} captioned")

    if total_images == 0:
        state.is_training = False
        state.error = "No images found in the dataset folder."
        log.error("No images found in dataset")
        return None

    state.status = "training"
    unet.train()

    unet = inject_lora(unet, config)
    trainable = [p for p in unet.parameters() if p.requires_grad]
    trainable_count = sum(p.numel() for p in trainable)
    log.info(f"LoRA injected: {trainable_count:,} trainable parameters")

    optimizer = torch.optim.AdamW(trainable, lr=config["learning_rate"])

    vae = pipe.vae
    text_encoder = pipe.text_encoder
    tokenizer = pipe.tokenizer
    noise_scheduler = pipe.scheduler

    if config.get("train_text_encoder") and config.get("text_encoder_lr"):
        text_encoder_params = [p for p in text_encoder.parameters()]
        for p in text_encoder_params:
            p.requires_grad = True
        optimizer.add_param_group({"params": text_encoder_params, "lr": config["text_encoder_lr"]})
        log.info(f"Text encoder training enabled, lr={config['text_encoder_lr']}")

    step = 0
    accum_steps = max(1, config.get("gradient_accumulation_steps", 1))

    log.info(f"Starting training loop: {config['steps']} steps")

    import random
    random.seed(42)
    images_per_epoch = len(dataset)
    epochs_needed = max(1, config["steps"] // images_per_epoch)
    
    while step < config["steps"] and not state.should_stop:
        indices = list(range(len(dataset)))
        random.shuffle(indices)
        
        for batch_idx in indices:
            if step >= config["steps"] or state.should_stop:
                break

            item = dataset[batch_idx]
            image = item["image"].unsqueeze(0).to(device, dtype=torch.float16)
            caption = item["caption"]

            with torch.no_grad():
                latents = vae.encode(image).latent_dist.sample()
                latents = latents * vae.config.scaling_factor

                text_inputs = tokenizer(
                    caption,
                    padding="max_length",
                    max_length=77,
                    truncation=True,
                    return_tensors="pt",
                ).to(device)
                encoder_hidden_states = text_encoder(text_inputs.input_ids)[0]

            noise = torch.randn_like(latents)
            timesteps = torch.randint(
                0, noise_scheduler.config.num_train_timesteps,
                (1,), device=device
            ).long()
            noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

            noise_pred = unet(noisy_latents, timesteps, encoder_hidden_states).sample
            loss = F.mse_loss(noise_pred, noise)
            loss = loss / accum_steps
            loss.backward()

            if (step + 1) % accum_steps == 0:
                optimizer.step()
                optimizer.zero_grad()

            state.current_step = step + 1
            state.loss = loss.item() * accum_steps
            state.loss_history.append(state.loss)

            if (step + 1) % 100 == 0:
                log.info(f"Step {step+1}/{config['steps']} | Loss: {state.loss:.4f}")

            step += 1

    if state.should_stop:
        log.info(f"Training stopped by user at step {step}")
    else:
        log.info(f"Training loop complete at step {step}")

    state.status = "saving"
    log.info("Saving LoRA weights...")
    lora_path = save_lora(unet, output_dir, filename)
    log.info(f"LoRA saved to: {lora_path}")

    state.is_training = False
    state.status = "done"
    state.should_stop = False

    return lora_path
