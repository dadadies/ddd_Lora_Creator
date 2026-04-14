import gradio as gr
import os
import threading
import tkinter as tk
from tkinter import filedialog

from ui.components import (
    gpu_status_display, environment_check_display, image_scan_display, build_image_gallery,
    load_caption, save_caption, select_image_for_caption
)
from presets.configurations import PRESETS, get_preset
from core.pipeline import run_training, get_state, stop_training
from core.model import load_base_model, MODEL_REGISTRY, get_model_type
from core.dataset import validate_dataset
from utils.comfyui import find_comfyui_loras_dir, copy_to_comfyui, get_comfyui_status
from utils.system import estimate_training_time, get_gpu_info
from utils.errors import get_error
from utils.logging import get_logger, get_session_log

log = get_logger("lora_trainer")


def pick_folder_dialog():
    root = tk.Tk()
    root.withdraw()
    root.attributes('-topmost', True)
    folder = filedialog.askdirectory(title="Select Image Folder")
    root.destroy()
    if folder:
        return os.path.normpath(folder)
    return ""


def create_app():
    with gr.Blocks(title="DDD LoRA Creator") as app:

        gr.Markdown("# DDD LoRA Creator")
        gr.Markdown("Train LoRA models for Stable Diffusion. Simple steps, full control.")

        current_step = gr.State(value=1)
        selected_image_path = gr.State(value=None)
        
        # Folder path states - each has its own separate state
        model_folder_state = gr.State(value=None)  # Step 2: local model folder
        dataset_folder_state = gr.State(value=None)  # Step 3: images folder
        gallery_files_state = gr.State(value=[])  # Store gallery file paths
        output_folder_state = gr.State(value=None)  # Step 5: output folder

        # ═══════════════════════════════════════════
        # Step 1: Environment Check
        # ═══════════════════════════════════════════
        with gr.Group(visible=True) as step1:
            gr.Markdown("## Step 1: System Check")
            gr.Markdown("Let's make sure your environment is ready for training.")
            gpu_info = gr.Markdown(value=gpu_status_display())

            with gr.Accordion("Full Environment Check", open=False):
                env_info = gr.Markdown(value=environment_check_display())
                env_check_btn = gr.Button("Re-check Environment", variant="secondary")

            check_btn = gr.Button("Re-check GPU", variant="secondary")
            step1_next = gr.Button("Continue", variant="primary")

        # ═══════════════════════════════════════════
        # Step 2: Base Model
        # ═══════════════════════════════════════════
        with gr.Group(visible=False) as step2:
            gr.Markdown("## Step 2: Choose Base Model")
            gr.Markdown(
                "Pick the Stable Diffusion model your LoRA will be based on.\n\n"
                "- **SD 1.5**: Faster, less VRAM (8GB+), best for 512x512 images. Good for most use cases.\n"
                "- **SDXL**: Higher quality, more VRAM (12GB+), best for 1024x1024 images. Better for detailed subjects but requires more powerful GPU."
            )

            model_source = gr.Radio(
                choices=["Download from HuggingFace", "Use local file"],
                value="Download from HuggingFace",
                label="How do you want to get the base model?",
                info="HuggingFace: downloads and caches model (~2-7GB) in your user cache folder. Future runs won't re-download. Local: uses file directly, nothing cached."
            )

            hf_model_dropdown = gr.Dropdown(
                choices=[
                    "runwayml/stable-diffusion-v1-5",
                    "stabilityai/stable-diffusion-xl-base-1.0",
                ],
                value="runwayml/stable-diffusion-v1-5",
                label="Base model",
                info="SD 1.5 is more popular and faster. SDXL is newer with better quality but needs more VRAM.",
                visible=True,
            )

            local_model_file = gr.File(
                label="Select local model file (.safetensors or .ckpt)",
                file_types=[".safetensors", ".ckpt"],
                visible=False,
                type="filepath",
            )

            with gr.Row(visible=False) as local_model_row:
                local_model_path = gr.Textbox(
                    label="Selected model path",
                    interactive=False,
                    scale=4,
                )
                pick_local_model_btn = gr.Button("Browse", scale=1)

            model_type_display = gr.Markdown("**Detected type:** SD 1.5")

            step2_back = gr.Button("Back")
            step2_next = gr.Button("Continue", variant="primary")

        # ═══════════════════════════════════════════
        # Step 3: Dataset
        # ═══════════════════════════════════════════
        with gr.Group(visible=False) as step3:
            gr.Markdown("## Step 3: Your Images")
            gr.Markdown(
                "Select the folder containing your training images.\n\n"
                "Each image should have a matching `.txt` file with a description. "
                "You can create and edit captions directly in this app using the editor below."
            )

            gr.Markdown("**Tip:** Click Browse Folder to select your images folder.")

            with gr.Row():
                dataset_folder_display = gr.Textbox(
                    label="Selected folder",
                    placeholder="No folder selected",
                    interactive=False,
                    scale=4,
                )
                select_folder_btn = gr.Button("Browse Folder", variant="primary", scale=1)

            scan_btn = gr.Button("Scan for Images", variant="primary")
            dataset_info = gr.Markdown("Click Browse Folder to select your images folder, then click Scan.")

            # ── Image Gallery + Caption Editor ──
            gr.Markdown("### Image Gallery")
            gr.Markdown("Click an image to view or edit its caption.")

            image_gallery = gr.Gallery(
                label="Training images",
                columns=6,
                height=250,
                object_fit="cover",
                type="filepath",
            )

            selected_filename = gr.Markdown("No image selected")

            with gr.Row():
                caption_editor = gr.Textbox(
                    label="Caption for selected image",
                    placeholder="Describe this image... (e.g., a painting of a mountain in the style of my_style)",
                    lines=3,
                    scale=4,
                )
                save_caption_btn = gr.Button("Save Caption", variant="primary", scale=1)

            caption_status = gr.Markdown("")

            trigger_word = gr.Textbox(
                label="Trigger word",
                placeholder="e.g., my_style, sks, xyz_art",
                info="A unique word to activate your LoRA. Include it in your captions and prompts.",
            )

            output_name = gr.Textbox(
                label="Output name",
                placeholder="my_style_lora",
                info="The filename for your trained LoRA.",
            )

            step3_back = gr.Button("Back")
            step3_next = gr.Button("Continue", variant="primary")

        # ═══════════════════════════════════════════
        # Step 4: Training Type & Settings
        # ═══════════════════════════════════════════
        with gr.Group(visible=False) as step4:
            gr.Markdown("## Step 4: What Are You Training?")
            gr.Markdown(
                "Pick what best matches your goal. This sets the training parameters "
                "to work well for your use case.\n\n"
                "**How to choose:**\n"
                "- **Style**: Teaching a new artistic style (e.g., watercolor, pixel art, anime)\n"
                "- **Subject**: Teaching a specific person, character, or object\n"
                "- **Concept**: Teaching a pose, clothing, or specific visual pattern"
            )

            preset_choice_widget = gr.Radio(
                choices=[(PRESETS[k]["name"], k) for k in PRESETS],
                value="style",
                label="Training type",
                info="Each type has different recommended settings. Choose the one closest to your goal."
            )

            preset_description = gr.Markdown(PRESETS["style"]["description"])

            gr.Markdown("### Advanced Settings")
            gr.Markdown("These are pre-configured based on your training type. Only change if you know what you're doing.")

            with gr.Accordion("Advanced", open=False):
                adv_rank = gr.Slider(4, 512, value=128, step=4, label="Rank (network dim)", 
                    info="Higher = more detail but more overfitting risk. Lower = more generalizable.")
                adv_alpha = gr.Slider(1, 512, value=64, step=1, label="Alpha",
                    info="LoRA strength. Lower = subtler effect. Higher = stronger effect.")
                adv_lr = gr.Number(value=1e-4, label="Learning rate",
                    info="How fast the model learns. Too high = bad quality. Too low = underfitting.")
                adv_steps = gr.Slider(500, 20000, value=2500, step=100, label="Training steps",
                    info="More steps = more training but risk of overfitting.")
                adv_batch = gr.Slider(1, 8, value=1, step=1, label="Batch size",
                    info="How many images processed at once. Higher = faster but needs more VRAM.")
                adv_augment = gr.Checkbox(value=True, label="Data Augmentation",
                    info="Apply random flips, color shifts to increase variety. Recommended for small datasets (under 20 images).")
                adv_save_every = gr.Slider(100, 2000, value=500, step=100, label="Save checkpoint every N steps")

            step4_back = gr.Button("Back")
            step4_next = gr.Button("Continue", variant="primary")

        # ═══════════════════════════════════════════
        # Step 5: Review & Start
        # ═══════════════════════════════════════════
        with gr.Group(visible=False) as step5:
            gr.Markdown("## Step 5: Review & Start")
            gr.Markdown("Everything looks good? Let's train.")

            output_folder_display = gr.Textbox(
                label="Output folder",
                placeholder="Default: ./output",
                interactive=False,
                scale=4,
            )
            pick_output_folder_btn = gr.Button("Browse Output Folder", variant="secondary", scale=1)

            review_markdown = gr.Markdown("Loading review...")
            comfyui_status = gr.Markdown(f"**ComfyUI:** {get_comfyui_status()}")

            step5_back = gr.Button("Back")
            start_btn = gr.Button("Start Training", variant="primary", size="lg")

        # ═══════════════════════════════════════════
        # Step 6: Training
        # ═══════════════════════════════════════════
        with gr.Group(visible=False) as step6:
            gr.Markdown("## Training")

            status_display = gr.Markdown("Preparing...")
            progress_bar = gr.Slider(minimum=0, maximum=100, value=0, label="Progress", interactive=False)
            loss_display = gr.Markdown("Loss: --")
            loss_plot = gr.Plot(label="Loss over time")

            stop_btn = gr.Button("Stop Training", variant="stop")
            finish_btn = gr.Button("Finish & Save to ComfyUI", variant="primary", visible=False)
            done_markdown = gr.Markdown("", visible=False)

        # ═══════════════════════════════════════════
        # Log Viewer (always visible, collapsible)
        # ═══════════════════════════════════════════
        with gr.Accordion("Session Log", open=False):
            gr.Markdown("Full session log — useful for debugging and seeing what happened.")
            log_display = gr.Textbox(
                label="Log",
                value="",
                lines=12,
                max_lines=50,
                interactive=False,
            )
            refresh_log_btn = gr.Button("Refresh Log", variant="secondary")
            log_file_path_display = gr.Markdown(f"Log file: `{get_session_log()[:0] or 'logs/...'}`")

        # ═══════════════════════════════════════════
        # Navigation helpers
        # ═══════════════════════════════════════════
        step_groups = [step1, step2, step3, step4, step5, step6]

        def show_step(step_num):
            updates = []
            for i, group in enumerate(step_groups, 1):
                updates.append(gr.update(visible=(i == step_num)))
            return updates

        def go_next(current):
            log.info(f"Navigating to step {current + 1}")
            return show_step(current + 1) + [current + 1]

        def go_back(current):
            log.info(f"Navigating back to step {current - 1}")
            return show_step(current - 1) + [current - 1]

        # ═══════════════════════════════════════════
        # Log viewer
        # ═══════════════════════════════════════════
        def refresh_log():
            from utils.logging import get_log_file_path
            return get_session_log(), f"Log file: `{get_log_file_path()}`"

        refresh_log_btn.click(fn=refresh_log, outputs=[log_display, log_file_path_display])

        # ═══════════════════════════════════════════
        # Step 1 events
        # ═══════════════════════════════════════════
        check_btn.click(fn=gpu_status_display, outputs=gpu_info)
        env_check_btn.click(fn=environment_check_display, outputs=env_info)

        # ═══════════════════════════════════════════
        # Step 2 events
        # ═══════════════════════════════════════════
        def update_model_visibility(source):
            if source == "Download from HuggingFace":
                log.info("Model source: HuggingFace download")
                return gr.update(visible=True), gr.update(visible=False), gr.update(visible=False), gr.update(visible=False)
            log.info("Model source: local file")
            return gr.update(visible=False), gr.update(visible=True), gr.update(visible=True), gr.update(visible=True)

        model_source.change(
            update_model_visibility,
            inputs=[model_source],
            outputs=[hf_model_dropdown, local_model_file, local_model_path],
        )

        def on_local_file_selected(file_path):
            model_dir = os.path.dirname(file_path) if file_path else ""
            if file_path and os.path.exists(file_path):
                from core.model import get_model_type
                mt = get_model_type(file_path)
                label = "SDXL" if mt == "sdxl" else "SD 1.5"
                log.info(f"Local model selected: {os.path.basename(file_path)} ({label}), folder: {model_dir}")
                return file_path, f"**Detected type:** {label}", model_dir
            return "", "**Detected type:** Unknown", ""

        local_model_file.change(
            on_local_file_selected,
            inputs=[local_model_file],
            outputs=[local_model_path, model_type_display, model_folder_state],
        )

        def on_pick_local_model_click():
            folder = pick_folder_dialog()
            if folder and os.path.isdir(folder):
                log.info(f"Local model folder selected: {folder}")
                model_files = [f for f in os.listdir(folder) if f.endswith(('.safetensors', '.ckpt'))]
                if model_files:
                    model_path = os.path.join(folder, model_files[0])
                    from core.model import get_model_type
                    mt = get_model_type(model_path)
                    label = "SDXL" if mt == "sdxl" else "SD 1.5"
                    return model_path, f"**Detected type:** {label}", folder
                return "", "**No model files found**", folder
            return "", "**Detected type:** Unknown", ""

        pick_local_model_btn.click(
            on_pick_local_model_click,
            outputs=[local_model_path, model_type_display, model_folder_state],
        )

        def on_pick_output_folder_click():
            folder = pick_folder_dialog()
            if folder and os.path.isdir(folder):
                log.info(f"Output folder selected: {folder}")
                return folder, folder
            default_output = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "output")
            return default_output, default_output

        pick_output_folder_btn.click(
            on_pick_output_folder_click,
            outputs=[output_folder_display, output_folder_state],
        )

        def update_model_type_display(hf_name):
            mt = get_model_type(hf_name)
            label = "SDXL" if mt == "sdxl" else "SD 1.5"
            log.info(f"Model selected: {hf_name} ({label})")
            return f"**Detected type:** {label}"

        hf_model_dropdown.change(
            update_model_type_display,
            inputs=hf_model_dropdown,
            outputs=model_type_display,
        )

        # ═══════════════════════════════════════════
        # Step 3 events
        # ═══════════════════════════════════════════
        def on_scan(folder):
            try:
                log.info(f"on_scan called with: {folder}")
                if not folder or not os.path.isdir(folder):
                    return "Please select a folder first using Browse Folder.", [], folder, []
                info_text = image_scan_display(folder)
                gallery = build_image_gallery(folder)
                log.info(f"Folder scanned: {folder} — {len(gallery) if gallery else 0} images")
                return info_text, gallery, folder, gallery
            except Exception as e:
                log.error(f"Error scanning folder: {e}")
                return f"Error: {str(e)}", [], folder, []

        scan_btn.click(
            fn=on_scan,
            inputs=[dataset_folder_state],
            outputs=[dataset_info, image_gallery, dataset_folder_state, gallery_files_state],
        )

        def on_select_folder_click():
            folder = pick_folder_dialog()
            if folder and os.path.isdir(folder):
                log.info(f"Folder selected via dialog: {folder}")
                return folder, "Folder selected. Click 'Scan for Images' to find images.", folder
            log.warning(f"Invalid folder or cancelled: {folder}")
            return "", "No folder selected. Click Browse Folder to select.", ""

        select_folder_btn.click(
            fn=on_select_folder_click,
            outputs=[dataset_folder_display, dataset_info, dataset_folder_state],
        )

        selected_index = gr.State(value=None)

        def on_gallery_select(evt: gr.SelectData, gallery_files):
            if evt is None or evt.index is None or not gallery_files:
                return "", "No image selected", None
            
            try:
                image_path = gallery_files[evt.index]
                return select_image_for_caption(image_path)
            except (IndexError, KeyError) as e:
                log.error(f"Error selecting image: {e}")
                return "", "Error selecting image", None

        image_gallery.select(
            fn=on_gallery_select,
            inputs=[gallery_files_state],
            outputs=[caption_editor, selected_filename, selected_image_path],
        )

        def on_save_caption(image_path, caption):
            result = save_caption(image_path, caption)
            return result

        save_caption_btn.click(
            fn=on_save_caption,
            inputs=[selected_image_path, caption_editor],
            outputs=[caption_status],
        )

        # ═══════════════════════════════════════════
        # Step 4 events
        # ═══════════════════════════════════════════
        def apply_preset(preset_key, model_source_val, hf_name):
            if model_source_val == "Download from HuggingFace":
                mt = get_model_type(hf_name)
            else:
                mt = "sd15"
            p = get_preset(preset_key, mt)
            log.info(f"Preset applied: {preset_key} for {mt}")
            return (
                gr.update(value=p["rank"]),
                gr.update(value=p["alpha"]),
                gr.update(value=p["learning_rate"]),
                gr.update(value=p["steps"]),
                PRESETS[preset_key]["description"],
            )

        preset_choice_widget.change(
            apply_preset,
            inputs=[preset_choice_widget, model_source, hf_model_dropdown],
            outputs=[adv_rank, adv_alpha, adv_lr, adv_steps, preset_description],
        )

        # ═══════════════════════════════════════════
        # Navigation buttons
        # ═══════════════════════════════════════════
        step1_next.click(go_next, inputs=[current_step], outputs=step_groups + [current_step])

        step2_next.click(go_next, inputs=[current_step], outputs=step_groups + [current_step])
        step2_back.click(go_back, inputs=[current_step], outputs=step_groups + [current_step])

        step3_next.click(go_next, inputs=[current_step], outputs=step_groups + [current_step])
        step3_back.click(go_back, inputs=[current_step], outputs=step_groups + [current_step])

        step4_next.click(go_next, inputs=[current_step], outputs=step_groups + [current_step])
        step4_back.click(go_back, inputs=[current_step], outputs=step_groups + [current_step])

        step5_back.click(go_back, inputs=[current_step], outputs=step_groups + [current_step])

        # ═══════════════════════════════════════════
        # Review generation
        # ═══════════════════════════════════════════
        def generate_review(preset_key, model_src, hf_name, local_path, dataset_dir, trigger, output, rank, alpha, lr, steps):
            if model_src == "Download from HuggingFace":
                model_name = hf_name
                mt = get_model_type(hf_name)
            else:
                model_name = local_path or "(no file selected)"
                mt = "sd15"

            valid, msg, images = validate_dataset(dataset_dir) if dataset_dir else (False, "No folder", [])
            model_label = "SDXL" if mt == "sdxl" else "SD 1.5"
            gpu = get_gpu_info()
            vram = gpu["vram_gb"] if gpu else 0
            est_time = estimate_training_time(len(images) if images else 0, int(steps), vram)

            img_count = len(images) if images else 0
            recommended = PRESETS[preset_key].get("recommended_images", "15-30")
            
            warn_msg = ""
            if img_count < 15:
                warn_msg = f"\n\n⚠️ **Warning:** Only {img_count} images detected. For best results, use at least {recommended} images. Data augmentation is strongly recommended."
            elif img_count < 20:
                warn_msg = f"\n\nℹ️ **Tip:** You have {img_count} images. For better results, consider using {recommended}+ images. Data augmentation is enabled by default."
            
            log.info(f"Review generated: {model_label}, {img_count} images, {int(steps)} steps")

            return (
                f"### Training Summary\n\n"
                f"| Setting | Value |\n|---|---|\n"
                f"| Base Model | {model_label} | `{model_name}` |\n"
                f"| Training Type | {PRESETS[preset_key]['name']} |\n"
                f"| Images | {img_count} |\n"
                f"| Trigger Word | `{trigger or '(none)'}` |\n"
                f"| Rank / Alpha | {int(rank)} / {int(alpha)} |\n"
                f"| Learning Rate | {lr} |\n"
                f"| Steps | {int(steps)} |\n"
                f"| Output | `{output or 'lora_output'}.safetensors` |\n"
                f"| Estimated Time | {est_time} |"
                f"{warn_msg}"
            )

        step4_next.click(
            generate_review,
            inputs=[
                preset_choice_widget, model_source, hf_model_dropdown, local_model_path,
                dataset_folder_state, trigger_word, output_name, adv_rank, adv_alpha, adv_lr, adv_steps
            ],
            outputs=[review_markdown],
        )

        # ═══════════════════════════════════════════
        # Training launch
        # ═══════════════════════════════════════════
        def start_training(preset_key, model_src, hf_name, local_path, dataset_dir, output_dir_val, trigger, output, rank, alpha, lr, steps, batch_size, augment, save_every):
            if model_src == "Download from HuggingFace":
                model_name = hf_name
                mt = get_model_type(hf_name)
            else:
                model_name = local_path
                mt = "sd15"

            p = get_preset(preset_key, mt)
            config = {
                "rank": int(rank),
                "alpha": int(alpha),
                "learning_rate": lr,
                "text_encoder_lr": p["text_encoder_lr"],
                "steps": int(steps),
                "target_modules": p["target_modules"],
                "train_text_encoder": p["train_text_encoder"],
                "gradient_accumulation_steps": int(batch_size),
                "model_type": mt,
                "augment": augment,
            }

            if output_dir_val:
                output_dir = output_dir_val
            else:
                output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "output")
            os.makedirs(output_dir, exist_ok=True)
            fname = output or "lora_output"

            log.info(f"Starting training: model={model_name}, type={mt}, steps={int(steps)}, rank={int(rank)}")

            try:
                pipe, _, info = load_base_model(model_name, mt)
                log.info(f"Model loaded successfully")
            except Exception as e:
                log.error(f"Failed to load model: {e}")
                return f"### Failed to load model\n\n{str(e)}"

            def train_fn():
                try:
                    run_training(pipe, pipe.unet, dataset_dir, config, output_dir, fname)
                    log.info(f"Training complete. Output: {fname}.safetensors")
                except Exception as e:
                    import traceback
                    s = get_state()
                    s.is_training = False
                    s.status = "error"
                    s.error = str(e)
                    log.error(f"Training failed: {e}")
                    log.debug(traceback.format_exc())

            t = threading.Thread(target=train_fn, daemon=True)
            t.start()

            return "Training started..."

        start_btn.click(
            start_training,
            inputs=[
                preset_choice_widget, model_source, hf_model_dropdown, local_model_path,
                dataset_folder_state, output_folder_state, trigger_word, output_name, 
                adv_rank, adv_alpha, adv_lr, adv_steps, adv_batch, adv_augment, adv_save_every
            ],
            outputs=[status_display],
        ).then(
            fn=lambda: show_step(6) + [6],
            outputs=step_groups + [current_step],
        )

        # ═══════════════════════════════════════════
        # Poll training state
        # ═══════════════════════════════════════════
        def poll_training():
            s = get_state()

            if s.status == "idle" or not s.is_training and s.status not in ("done", "error"):
                return (
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(visible=False),
                    gr.update(visible=True),
                )

            if s.status == "error":
                return (
                    get_error("training_failed") + f"\n\n**Details:** {s.error}",
                    gr.update(value=0),
                    "Error",
                    gr.update(),
                    gr.update(visible=False),
                    gr.update(visible=False),
                )

            pct = (s.current_step / s.total_steps * 100) if s.total_steps > 0 else 0

            try:
                import plotly.graph_objects as go
                fig = go.Figure()
                fig.add_trace(go.Scatter(y=s.loss_history, mode="lines", name="Loss"))
                fig.update_layout(title="Training Loss", xaxis_title="Step", yaxis_title="Loss")
            except ImportError:
                fig = None

            if s.status == "done":
                log.info("Training finished successfully")
                return (
                    f"### Training Complete\n\n{s.current_step} steps finished. Final loss: {s.loss:.4f}",
                    gr.update(value=100),
                    f"Final Loss: {s.loss:.4f}",
                    fig,
                    gr.update(visible=True),
                    gr.update(visible=False),
                )

            return (
                f"### Training...\n\nStep {s.current_step} / {s.total_steps}",
                gr.update(value=pct),
                f"Loss: {s.loss:.4f}",
                fig,
                gr.update(visible=False),
                gr.update(visible=True),
            )

        timer = gr.Timer(2)
        timer.tick(
            poll_training,
            outputs=[status_display, progress_bar, loss_display, loss_plot, finish_btn, stop_btn],
        )

        stop_btn.click(fn=stop_training)

        # ═══════════════════════════════════════════
        # Finish: Copy to ComfyUI
        # ═══════════════════════════════════════════
        def finish_and_copy(output_val):
            fname = output_val or "lora_output"
            output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "output")
            lora_path = os.path.join(output_dir, f"{fname}.safetensors")

            if os.path.exists(lora_path):
                ok, msg = copy_to_comfyui(lora_path)
                log.info(f"ComfyUI copy: {msg}")
                return gr.update(value=f"### Done\n\n{msg}", visible=True)
            log.warning(f"Output file not found: {lora_path}")
            return gr.update(value="### Done\n\nLoRA saved to output folder. Copy it to ComfyUI/models/loras/ manually.", visible=True)

        finish_btn.click(fn=finish_and_copy, inputs=[output_name], outputs=[done_markdown])

    return app
