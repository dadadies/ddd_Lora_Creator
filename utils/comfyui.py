import os
import shutil


def find_comfyui_loras_dir():
    common_paths = [
        os.path.expanduser("~/ComfyUI/models/loras"),
        "C:/ComfyUI/models/loras",
        "./ComfyUI/models/loras",
        os.path.expanduser("~/comfyui/models/loras"),
    ]
    for p in common_paths:
        if os.path.isdir(p):
            return p
    return None


def copy_to_comfyui(lora_path, comfyui_dir=None):
    if comfyui_dir is None:
        comfyui_dir = find_comfyui_loras_dir()

    if comfyui_dir is None:
        return False, (
            "Could not find ComfyUI's loras folder automatically.\n"
            "You can manually copy the file to: ComfyUI/models/loras/"
        )

    filename = os.path.basename(lora_path)
    dest = os.path.join(comfyui_dir, filename)

    try:
        shutil.copy2(lora_path, dest)
        return True, f"Copied to {dest}"
    except Exception as e:
        return False, f"Failed to copy: {e}"


def get_comfyui_status():
    dir_path = find_comfyui_loras_dir()
    if dir_path:
        return f"Found: {dir_path}"
    return "Not found — you'll need to copy the file manually"
