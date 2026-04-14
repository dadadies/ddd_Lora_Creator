PRESETS = {
    "style": {
        "name": "Style",
        "description": (
            "Teach the model a new visual style (e.g., watercolor, pixel art, "
            "a specific artist's painting style).\n\n"
            "Best with: 15–50 images of the style you want to learn."
        ),
        "recommended_images": "15-50",
        "sd15": {
            "rank": 128,
            "alpha": 64,
            "learning_rate": 1e-4,
            "text_encoder_lr": 5e-6,
            "steps": 2500,
            "target_modules": ["to_q", "to_k", "to_v", "to_out.0"],
            "train_text_encoder": True,
            "augment": True,
        },
        "sdxl": {
            "rank": 128,
            "alpha": 64,
            "learning_rate": 5e-5,
            "text_encoder_lr": 5e-6,
            "steps": 2500,
            "target_modules": ["to_q", "to_k", "to_v", "to_out.0", "proj_in", "proj_out"],
            "train_text_encoder": True,
            "augment": True,
        },
    },
    "subject": {
        "name": "Subject / Character",
        "description": (
            "Teach the model a specific person, object, or character.\n\n"
            "Best with: 15–30 photos of the subject from different angles, "
            "different lighting, different backgrounds."
        ),
        "recommended_images": "15-30",
        "sd15": {
            "rank": 256,
            "alpha": 128,
            "learning_rate": 1e-4,
            "text_encoder_lr": 5e-6,
            "steps": 3500,
            "target_modules": ["to_q", "to_k", "to_v", "to_out.0"],
            "train_text_encoder": True,
            "augment": True,
        },
        "sdxl": {
            "rank": 256,
            "alpha": 128,
            "learning_rate": 5e-5,
            "text_encoder_lr": 5e-6,
            "steps": 3500,
            "target_modules": ["to_q", "to_k", "to_v", "to_out.0", "proj_in", "proj_out"],
            "train_text_encoder": True,
            "augment": True,
        },
    },
    "concept": {
        "name": "Concept / Pose / Clothing",
        "description": (
            "Teach the model a new concept like a specific pose, clothing type, "
            "or aesthetic pattern.\n\n"
            "Best with: 20–50 images showing the concept clearly."
        ),
        "recommended_images": "20-50",
        "sd15": {
            "rank": 128,
            "alpha": 64,
            "learning_rate": 1e-4,
            "text_encoder_lr": 1e-5,
            "steps": 3000,
            "target_modules": ["to_q", "to_k", "to_v", "to_out.0"],
            "train_text_encoder": True,
            "augment": True,
        },
        "sdxl": {
            "rank": 128,
            "alpha": 64,
            "learning_rate": 5e-5,
            "text_encoder_lr": 1e-5,
            "steps": 3000,
            "target_modules": ["to_q", "to_k", "to_v", "to_out.0", "proj_in", "proj_out"],
            "train_text_encoder": True,
            "augment": True,
        },
    },
}


def get_preset(preset_key, model_type):
    preset = PRESETS[preset_key]
    config = preset[model_type].copy()
    config["preset_name"] = preset["name"]
    return config


def get_preset_options():
    return {f"{v['name']}": k for k, v in PRESETS.items()}
