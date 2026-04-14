ERRORS = {
    "no_gpu": {
        "title": "No GPU Found",
        "message": (
            "No CUDA-compatible GPU was detected. LoRA training requires a GPU.\n\n"
            "What to do:\n"
            "- Make sure you have an NVIDIA GPU\n"
            "- Install the correct CUDA drivers: https://developer.nvidia.com/cuda-downloads\n"
            "- Restart the app after installing drivers"
        ),
    },
    "low_vram": {
        "title": "Not Enough GPU Memory",
        "message": (
            "Your GPU doesn't have enough VRAM for this training configuration.\n\n"
            "Options:\n"
            "- Use an SD 1.5 base model instead of SDXL (needs less VRAM)\n"
            "- Lower the Rank setting in Advanced Options\n"
            "- Close other GPU-using apps (games, browsers with hardware acceleration, etc.)"
        ),
    },
    "no_images": {
        "title": "No Images Found",
        "message": (
            "No valid images were found in the selected folder.\n\n"
            "Make sure:\n"
            "- The folder contains .png, .jpg, .jpeg, or .webp files\n"
            "- You selected the correct folder"
        ),
    },
    "no_captions": {
        "title": "No Captions Found",
        "message": (
            "Images were found, but none of them have caption files.\n\n"
            "Each image needs a .txt file with the same name:\n"
            "  my_image.png → my_image.txt (contains the description)\n\n"
            "You can also use the 'Auto-Caption' button to generate them automatically."
        ),
    },
    "model_not_found": {
        "title": "Base Model Not Found",
        "message": (
            "The selected base model file could not be found.\n\n"
            "Make sure:\n"
            "- The file exists at the path you specified\n"
            "- It's a valid .safetensors or .ckpt file\n"
            "- If downloading, wait for the download to complete"
        ),
    },
    "out_of_memory": {
        "title": "Ran Out of GPU Memory During Training",
        "message": (
            "Training crashed because the GPU ran out of memory.\n\n"
            "Try:\n"
            "- Lower the Rank setting (e.g., from 128 to 64)\n"
            "- Use an SD 1.5 base model instead of SDXL\n"
            "- Close other applications using the GPU\n"
            "- Restart the app and try again"
        ),
    },
    "training_failed": {
        "title": "Training Failed",
        "message": (
            "Something went wrong during training.\n\n"
            "Check the error details below. Common fixes:\n"
            "- Make sure your images are valid and not corrupted\n"
            "- Try fewer images or a different base model\n"
            "- Restart the app and try again"
        ),
    },
}


def get_error(key):
    err = ERRORS.get(key, {
        "title": "Unknown Error",
        "message": "An unexpected error occurred. Check the details below.",
    })
    return f"### {err['title']}\n\n{err['message']}"
