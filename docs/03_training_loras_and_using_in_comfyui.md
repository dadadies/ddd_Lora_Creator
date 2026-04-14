# Training LoRAs and Using Them in ComfyUI

This guide covers how to use the **DDD LoRA Creator** application and how to use trained LoRAs in ComfyUI.

## Recommended Stack

| Component | Tool | Why |
|-----------|------|-----|
| Training | **DDD LoRA Creator** (this app) | Simple UI, no command line needed |
| Base models | SD 1.5 / SDXL from HuggingFace or CivitAI | Match your target output |
| Inference | **ComfyUI** | Node-based, flexible, handles all generation |
| File format | `.safetensors` | Universal, safe, what ComfyUI expects |

## Part 1: Setting Up

### Requirements

```
Python 3.10+
PyTorch 2.0+
CUDA-capable GPU (6GB+ for SD 1.5, 12GB+ for SDXL)
```

### Install and Run

```bash
cd lora_trainer
pip install -r requirements.txt
python main.py
```

The app opens at `http://localhost:7860`.

## Model Caching

When you download a base model from HuggingFace, it is cached on your disk for future use.

### How It Works

| Source | Behavior |
|--------|----------|
| **HuggingFace** | Downloads once (~2-7GB), stored in cache. Future runs use cached version - no re-download. |
| **Local file** | Uses file directly, nothing cached. |

### Cache Location

```
Windows: C:\Users\YOUR_USER\.cache\huggingface\hub\
Mac/Linux: ~/.cache/huggingface/hub/
```

### Managing Cache

- **Cache persists** between sessions - speeds up future runs
- **To free disk space**: Delete the cache folder manually
- **To force re-download**: Delete specific model folder from cache

> ⚠️ **Important**: HuggingFace downloads are not automatically deleted after training. If you download multiple models, they will all stay in your cache and use disk space.

## Part 2: Data Preparation

### Collecting Images

| Training Type | Recommended Images |
|---------------|-------------------|
| Style LoRA | 15-50 images of the style |
| Subject/Character LoRA | 15-30 images from different angles, lighting, backgrounds |
| Concept LoRA | 20-50 images showing the concept clearly |

**Quality over quantity**: 20 great images beat 100 mediocre ones.

### Resolution

Resize images to match the base model:

| Model | Resolution |
|-------|------------|
| SD 1.5 | 512×512 (or 512×768, 768×512) |
| SDXL | 1024×1024 (or 1024×768, 768×1024) |

### Captioning

Every image needs a `.txt` file with the same name:

```
dataset/
  image_001.png
  image_001.txt   ← Include trigger word: a woman in the style of ddd_my_style, natural lighting
  image_002.png
  image_002.txt   ← ddd_my_style portrait, studio lighting, soft focus
```

**Use a trigger word** consistently across captions. This is the word you will use in ComfyUI to activate the LoRA.

### Small Datasets (Under 20 Images)

If you have fewer than 20 images, the app enables **data augmentation** automatically. This applies:
- Random horizontal flip (50%)
- Color jitter (brightness, contrast, saturation, hue)
- Random affine transforms (rotation, translation, scale)

This helps the LoRA generalize better without memorizing exact images.

## Part 3: Training Configuration

### Using the App

1. **Step 1**: System Check - verify GPU and environment
2. **Step 2**: Choose Base Model - SD 1.5 or SDXL
3. **Step 3**: Import Images - select folder with images and captions
4. **Step 4**: Choose Training Type - Style, Subject, or Concept
5. **Step 5**: Review and Start

### Preset Configurations

The app provides pre-configured settings:

| Type | Rank | Alpha | Learning Rate | Steps |
|------|------|-------|---------------|-------|
| Style (SD 1.5) | 128 | 64 | 1e-4 | 2500 |
| Style (SDXL) | 128 | 64 | 5e-5 | 2500 |
| Subject (SD 1.5) | 256 | 128 | 1e-4 | 3500 |
| Subject (SDXL) | 256 | 128 | 5e-5 | 3500 |
| Concept (SD 1.5) | 128 | 64 | 1e-4 | 3000 |
| Concept (SDXL) | 128 | 64 | 5e-5 | 3000 |

### Manual Configuration

You can adjust advanced settings:

| Parameter | Effect | Recommendation |
|-----------|--------|----------------|
| Rank (dim) | Higher = more capacity, larger file | 64-256 |
| Alpha | Controls contribution magnitude | Usually rank/2 |
| Learning rate | How fast the model learns | 1e-4 (SD 1.5), 5e-5 (SDXL) |
| Steps | How long to train | 2000-5000 |
| Data augmentation | Improves generalization with small datasets | Enable for <20 images |

### Steps Guide

| Images | Recommended Steps |
|--------|-------------------|
| 10 | 2500-3000 (with augmentation) |
| 15-20 | 3000-4000 |
| 30+ | 3500-5000 |

## Part 4: Output Files

After training, the LoRA is saved to:

```
lora_trainer/output/
  your_lora_name.safetensors
```

## Part 5: Loading Your LoRA in ComfyUI

### Where to Place the File

Copy your `.safetensors` file into the ComfyUI LoRA directory:

```
ComfyUI/
  models/
    loras/
      your_lora.safetensors    ← Place here
```

### Basic LoRA Workflow in ComfyUI

```
[Load Checkpoint] → outputs MODEL, CLIP
        │
        ▼
[Load LoRA] → connects to MODEL and CLIP inputs
  - lora_name: your_lora.safetensors
  - strength_model: 0.7
  - strength_clip: 0.7
        │
        ▼
[KSampler] → connects to MODEL input
  - seed: <random or fixed>
  - steps: 20-30
  - cfg: 7-8
  - sampler: euler_ancestral
        │
        ▼
[VAE Decode] → connects to LATENT
        │
        ▼
[Save Image]
```

### Using the Trigger Word

In your prompt, include the trigger word you used during training:

```
a portrait photo of a woman, ddd_my_trigger_word, natural lighting, 1girl
```

### Finding the Right Strength

| Strength | Effect |
|----------|--------|
| 0.3-0.5 | Subtle influence |
| 0.5-0.7 | Balanced (usually best) |
| 0.7-0.9 | Strong effect |
| 1.0 | Maximum, may cause artifacts |

Start with 0.7 and adjust based on results.

### Stacking Multiple LoRAs

You can chain multiple LoRAs:

```
[Load Checkpoint]
      │
      ▼
[Load LoRA 1] strength: 0.5
      │
      ▼
[Load LoRA 2] strength: 0.3
      │
      ▼
[KSampler] ...
```

## Part 6: Troubleshooting

| Problem | Cause | Fix |
|---------|-------|-----|
| LoRA has no effect | Strength too low or wrong trigger word | Increase to 0.8+, check trigger word in prompt |
| Image is distorted | Strength too high | Lower to 0.5-0.7 |
| LoRA looks like exact training images | Overfitting - too many steps | Reduce steps, use earlier checkpoint |
| LoRA does nothing | Underfitting - too few steps | Increase to 3000+ |
| OOM during training | Batch size too high | Use batch size 1 |
| Incompatible LoRA | Wrong base model | SD 1.5 LoRA needs SD 1.5 model |
