# LoRA Technology and Architecture

## The Core Idea

Stable Diffusion is a neural network with millions of weight parameters organized in matrices. Fine-tuning means updating all of those weights. LoRA's insight is that you do not need to update every weight — the changes needed for learning a new style or subject live in a much lower-dimensional space.

Instead of modifying a weight matrix **W** directly, LoRA adds a parallel path:

```
W' = W + (B × A)
```

Where:
- **W** is the original frozen weight (never changes)
- **A** is a small matrix that reduces dimension (down-projection)
- **B** is a small matrix that restores dimension (up-projection)
- **B × A** produces a matrix the same shape as **W**

The key constraint: A and B are much smaller than W. This is the "low-rank" part.

## Rank Decomposition Visualized

```
Original weight matrix W:  [768 × 768] = 589,824 parameters

LoRA decomposition (rank=4):
  A: [768 × 4] = 3,072 parameters
  B: [4 × 768] = 3,072 parameters
  Total: 6,144 parameters (1% of original)
```

At rank 4, you only train 1% of the parameters. At rank 128, you train about 33%. The rank is the bottleneck dimension that controls how much information the LoRA can encode.

## Where LoRA Is Applied in Stable Diffusion

### SD 1.5 Architecture (U-Net)

Stable Diffusion 1.5 uses a U-Net backbone with cross-attention layers. LoRA is typically injected into:

```
U-Net Blocks
├── ResNet blocks (in_layers, out_layers, skip_connection)
│   └── LoRA applied here: the convolutional weight matrices
├── Cross-Attention blocks (to_q, to_k, to_v, to_out)
│   └── LoRA applied here: query, key, value, output projections
└── Spatial Transformer blocks
    └── LoRA applied to the attention matrices inside
```

**Most common target modules for SD 1.5:**
- `to_q` (query projection)
- `to_k` (key projection)
- `to_v` (value projection)
- `to_out.0` (output projection)

### SDXL Architecture

SDXL uses a larger U-Net with two text encoders (CLIP ViT-L/14 and OpenCLIP ViT-bigG). The LoRA injection points are the same types of layers but the model has:

- More transformer blocks (4 SDXL transformer blocks per stage vs. 1–2 in SD 1.5)
- Additional `proj_in` and `proj_out` projection layers
- Text encoder LoRA (optional, but recommended for SDXL)

```
SDXL U-Net
├── Down blocks (4 levels)
│   ├── Transformer blocks
│   │   ├── Attention: to_q, to_k, to_v, to_out.0
│   │   └── Feed-forward: ff.0, ff.2
│   └── Resnet blocks: conv1, conv2
├── Mid block
│   └── Same structure
└── Up blocks (4 levels)
    └── Same structure
```

## The Forward Pass

When you run inference with a LoRA loaded:

```
Input
  │
  ├──────────────────┐
  │                  │
  ▼                  ▼
Original W       LoRA path
(frozen)         A → B
  │                  │
  │                  │
  └── + (scaled) ────┘
       │
       ▼
     Output

Scale factor = (alpha / rank) × strength
```

The LoRA output is scaled by `(alpha / rank)` and then multiplied by the user-controlled strength (e.g., 0.7). This is why `alpha` matters — it controls the base magnitude of the LoRA's contribution.

## Alpha and Rank: How They Interact

```
effective_contribution = (alpha / rank) × user_weight × (B × A × input)
```

| Rank | Alpha | User Weight | Effective Scale |
|------|-------|-------------|-----------------|
| 128  | 64    | 1.0         | 0.50            |
| 128  | 128   | 1.0         | 1.00            |
| 256  | 128   | 0.7         | 0.35            |
| 32   | 16    | 0.8         | 0.40            |

**Common practice:** Set `alpha = rank / 2`. This gives a base scale of 0.5, which provides a good balance between influence and controllability.

## Training Process

### What Gets Trained

```
Frozen:   Base model weights (U-Net, text encoder, VAE)
Trained:  LoRA A and B matrices (only these get gradient updates)
```

### Training Loop (Simplified)

```
1. Encode text prompt → text embeddings
2. Add noise to training image at random timestep t
3. Predict noise with U-Net (base + LoRA applied)
4. Compute loss: MSE between predicted noise and actual noise
5. Backpropagate: gradients flow only through A and B matrices
6. Update A and B with optimizer
7. Repeat for all timesteps and images
```

### Key Training Hyperparameters

| Parameter | SD 1.5 | SDXL | Effect |
|-----------|--------|------|--------|
| Rank | 128–256 | 128–256 | Higher = more capacity, larger file |
| Alpha | 64–128 | 64–128 | Controls contribution magnitude |
| LR (UNet) | 1e-4 | 5e-5 to 1e-4 | Learning speed |
| LR (text enc) | 1e-5 | 5e-6 | Text encoder adaptation |
| Batch size | 1–4 | 1–2 | Stability vs. speed |
| Steps | 1500–5000 | 2000–5000 | How long to train |
| Optimizer | AdamW8bit | AdamW8bit / Prodigy | Weight update strategy |
| Scheduler | cosine | cosine | Learning rate schedule |

## File Format

LoRA weights are saved as `.safetensors` files. Inside, the keys follow this pattern:

```
lora_unet_down_blocks_0_attentions_0_transformer_blocks_0_attn1_to_q.lora_down.weight
lora_unet_down_blocks_0_attentions_0_transformer_blocks_0_attn1_to_q.lora_up.weight

# Or for diffusers-style:
down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_q.lora_A.weight
down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_q.lora_B.weight
```

Each target layer has two matrices: the down-projection (`lora_down` / `lora_A`) and the up-projection (`lora_up` / `lora_B`).

## LoRA vs. Full Fine-Tuning: Mathematical Comparison

```
Full fine-tuning:  W' = W + ΔW          (update full matrix)
LoRA:             W' = W + B × A        (low-rank update)
                  where ΔW ≈ B × A

Parameters:
  Full: dim²            = 768² = 589,824
  LoRA (rank 4): 2×dim×r = 2 × 768 × 4 = 6,144
  Ratio: ~1% of original
```

This works because research shows that the weight updates during fine-tuning have low intrinsic rank — most of the useful change can be captured in a small subspace.
