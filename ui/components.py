import gradio as gr
import os

from utils.logging import get_logger

log = get_logger("lora_trainer")


def gpu_status_display():
    from utils.system import get_gpu_info
    info = get_gpu_info()
    if info is None:
        log.warning("No CUDA GPU detected")
        return (
            "### No GPU Detected\n\n"
            "A CUDA-compatible GPU is required for training.\n"
            "Make sure NVIDIA drivers are installed."
        )
    log.info(f"GPU detected: {info['name']} ({info['vram_gb']}GB VRAM)")
    return (
        f"### GPU Ready\n\n"
        f"**{info['name']}** — {info['vram_gb']}GB VRAM"
    )


def environment_check_display():
    from utils.environment import run_all_checks, format_results_markdown
    results = run_all_checks()
    fails = [r for r in results if r.status == "fail"]
    warns = [r for r in results if r.status == "warn"]
    log.info(f"Environment check: {len(results)} checks, {len(fails)} failures, {len(warns)} warnings")
    return format_results_markdown(results)


def image_scan_display(folder):
    from utils.system import scan_directory
    if not folder or not os.path.isdir(folder):
        log.warning(f"Invalid folder selected: {folder}")
        return "Select a valid folder to scan."

    images, captions = scan_directory(folder)
    log.info(f"Scanned folder '{folder}': {len(images)} images, {len(captions)} captioned")

    if not images:
        return (
            "### No Images Found\n\n"
            "This folder doesn't contain any supported image files.\n"
            "Supported: .png, .jpg, .jpeg, .webp, .bmp"
        )

    caption_pct = (len(captions) / len(images) * 100) if images else 0
    msg = f"### Found {len(images)} images\n\n"
    msg += f"**{len(captions)}** have captions ({caption_pct:.0f}%)\n\n"

    if len(captions) == 0:
        msg += (
            "**No captions found.** You can create them using the caption editor below.\n\n"
            "Each image needs a .txt file with the same name containing a description.\n\n"
            "Example: `photo.png` -> `photo.txt` with text: "
            "`a painting of a mountain in the style of my_style, sunset, warm colors`"
        )
    elif len(captions) < len(images):
        uncaptioned = len(images) - len(captions)
        msg += f"**{uncaptioned} images are missing captions.** Use the caption editor below to add them."
    else:
        msg += "**All images are captioned.** You're ready to train."

    return msg


def build_image_gallery(folder):
    if not folder or not os.path.isdir(folder):
        return []

    extensions = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
    items = []
    folder = os.path.normpath(os.path.abspath(folder))
    for f in sorted(os.listdir(folder)):
        ext = os.path.splitext(f)[1].lower()
        if ext in extensions:
            items.append(os.path.normpath(os.path.join(folder, f)))
    return items


def load_caption(image_path):
    if not image_path or not os.path.exists(image_path):
        return ""
    txt_path = os.path.splitext(image_path)[0] + ".txt"
    if os.path.exists(txt_path):
        with open(txt_path, "r", encoding="utf-8") as f:
            return f.read().strip()
    return ""


def save_caption(image_path, caption_text):
    if not image_path:
        return "No image selected. Click an image in the gallery first."
    
    if not os.path.exists(image_path):
        return f"Image not found: {image_path}"

    txt_path = os.path.splitext(image_path)[0] + ".txt"
    try:
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(caption_text)
        log.info(f"Saved caption for {os.path.basename(image_path)}")
        return f"✓ Saved: {os.path.basename(txt_path)}"
    except Exception as e:
        log.error(f"Failed to save caption: {e}")
        return f"Error saving: {e}"


def select_image_for_caption(selected_image):
    if not selected_image:
        return "", "No image selected", None

    try:
        if isinstance(selected_image, str):
            image_path = selected_image
        elif isinstance(selected_image, dict):
            image_path = selected_image.get("path", "") or selected_image.get("name", "")
        elif isinstance(selected_image, (list, tuple)):
            image_path = selected_image[0] if selected_image else ""
        else:
            image_path = str(selected_image)
        
        if not image_path or not os.path.isfile(image_path):
            log.warning(f"Image path not found or invalid: {image_path}")
            return "", "Invalid image path", None
            
        caption = load_caption(image_path)
        log.info(f"Selected image: {os.path.basename(image_path)}")
        return caption, os.path.basename(image_path), image_path
    except Exception as e:
        log.error(f"Error selecting image: {e}")
        return "", f"Error: {str(e)}", None
