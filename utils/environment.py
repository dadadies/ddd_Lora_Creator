import sys
import platform
import importlib
import subprocess


class CheckResult:
    def __init__(self, name, status, message, suggestion=None, command=None):
        self.name = name
        self.status = status  # "pass", "warn", "fail", "info"
        self.message = message
        self.suggestion = suggestion
        self.command = command

    def to_dict(self):
        d = {
            "name": self.name,
            "status": self.status,
            "message": self.message,
        }
        if self.suggestion:
            d["suggestion"] = self.suggestion
        if self.command:
            d["command"] = self.command
        return d


def _get_version(package_name):
    try:
        mod = importlib.import_module(package_name)
        version = getattr(mod, "__version__", None) or getattr(mod, "version", None)
        if version is None and package_name == "PIL":
            from PIL import Image
            version = getattr(Image, "VERSION", None) or getattr(Image, "__version__", None)
        return version
    except ImportError:
        return None


def _parse_version(v):
    try:
        cleaned = str(v).split("+")[0].split("post")[0]
        return tuple(int(x) for x in cleaned.split(".")[:3])
    except (ValueError, AttributeError):
        return (0, 0, 0)


def _compare_versions(installed, required_min, required_max=None):
    v = _parse_version(installed)
    min_v = _parse_version(required_min)
    if v < min_v:
        return False
    if required_max:
        max_v = _parse_version(required_max)
        if v >= max_v:
            return False
    return True


def check_python():
    version = platform.python_version()
    major, minor = sys.version_info[:2]
    if major == 3 and 10 <= minor <= 12:
        return CheckResult(
            "Python", "pass",
            f"Python {version}",
        )
    elif major == 3 and minor < 10:
        return CheckResult(
            "Python", "warn",
            f"Python {version} — older than recommended (3.10+)",
            "Some dependencies may not work. Consider upgrading to Python 3.10 or 3.11.",
        )
    else:
        return CheckResult(
            "Python", "warn",
            f"Python {version} — newer than tested (3.10–3.12)",
            "Most things should work but some packages may not be compatible yet.",
        )


def check_cuda():
    try:
        import torch
    except ImportError:
        return CheckResult(
            "PyTorch", "fail",
            "PyTorch is not installed.",
            "Install PyTorch first.",
            "pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121",
        )

    if not torch.cuda.is_available():
        return CheckResult(
            "CUDA", "fail",
            "CUDA is not available. No compatible GPU detected.",
            "You need an NVIDIA GPU with CUDA support. Make sure drivers are installed.",
            None,
        )

    cuda_version = torch.version.cuda
    gpu_name = torch.cuda.get_device_name(0)
    props = torch.cuda.get_device_properties(0)
    total_vram = getattr(props, "total_memory", getattr(props, "total_mem", 0)) / (1024**3)

    return CheckResult(
        "CUDA / GPU", "pass",
        f"CUDA {cuda_version} — {gpu_name} ({total_vram:.1f} GB VRAM)",
    )


def check_vram():
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        props = torch.cuda.get_device_properties(0)
        total_vram = getattr(props, "total_memory", getattr(props, "total_mem", 0)) / (1024**3)

        if total_vram >= 12:
            return CheckResult(
                "VRAM", "pass",
                f"{total_vram:.1f} GB — sufficient for SD 1.5 and SDXL",
            )
        elif total_vram >= 8:
            return CheckResult(
                "VRAM", "warn",
                f"{total_vram:.1f} GB — sufficient for SD 1.5, limited for SDXL",
                "SDXL training may cause out-of-memory errors. Use SD 1.5 or lower ranks for SDXL.",
            )
        elif total_vram >= 6:
            return CheckResult(
                "VRAM", "warn",
                f"{total_vram:.1f} GB — limited. SD 1.5 with low ranks may work, SDXL unlikely.",
                "Use SD 1.5 with rank 64 or lower. Close other GPU-using applications. "
                "SDXL will likely cause out-of-memory errors.",
            )
        else:
            return CheckResult(
                "VRAM", "fail",
                f"{total_vram:.1f} GB — below minimum for training",
                "You need at least 6 GB VRAM. Consider cloud GPU services or reducing rank to 32.",
            )
    except Exception:
        return None


def check_torch_version():
    version = _get_version("torch")
    if version is None:
        return CheckResult(
            "PyTorch", "fail",
            "PyTorch is not installed.",
            "Install PyTorch.",
            "pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121",
        )
    return CheckResult(
        "PyTorch", "pass",
        f"PyTorch {version}",
    )


def check_xformers():
    torch_ver = _get_version("torch")
    xformers_ver = _get_version("xformers")

    if xformers_ver is None:
        return CheckResult(
            "xFormers", "warn",
            "xFormers is not installed. Training will work but use more VRAM.",
            "Install xFormers for memory-efficient attention (reduces VRAM usage by 30–50%).",
            f"pip install xformers",
        )

    if torch_ver:
        try:
            import xformers
            has_cpp = getattr(xformers, "_has_cpp_library", True)
            if not has_cpp:
                return CheckResult(
                    "xFormers", "warn",
                    f"xFormers {xformers_ver} installed but C++ extensions failed to load. "
                    f"Likely built for a different PyTorch version than {torch_ver}. "
                    f"Memory-efficient attention is disabled.",
                    "Reinstall xFormers to match your PyTorch version.",
                    f"pip install xformers --index-url https://download.pytorch.org/whl/cu121",
                )
        except Exception:
            pass

    return CheckResult(
        "xFormers", "pass",
        f"xFormers {xformers_ver} installed",
    )


def check_triton():
    try:
        import triton
        return CheckResult(
            "Triton", "pass",
            f"Triton installed",
        )
    except ImportError:
        if platform.system() == "Windows":
            return CheckResult(
                "Triton", "info",
                "Triton is not available on Windows. This is normal.",
                "No action needed. Some PyTorch optimizations are skipped but training works fine.",
            )
        else:
            return CheckResult(
                "Triton", "warn",
                "Triton is not installed. Some optimizations will be skipped.",
                "Install Triton for additional performance.",
                "pip install triton",
            )


REQUIRED_PACKAGES = {
    "torch": ("torch", "2.0.0", None),
    "torchvision": ("torchvision", "0.15.0", None),
    "diffusers": ("diffusers", "0.25.0", "0.31.0"),
    "transformers": ("transformers", "4.36.0", "5.0.0"),
    "accelerate": ("accelerate", "0.25.0", None),
    "peft": ("peft", "0.7.0", None),
    "safetensors": ("safetensors", "0.4.0", None),
    "gradio": ("gradio", "4.0.0", None),
    "pillow": ("PIL", "10.0.0", None),
    "bitsandbytes": ("bitsandbytes", "0.41.0", None),
    "einops": ("einops", "0.7.0", None),
}

OPTIONAL_PACKAGES = {
    "plotly": ("plotly", None, None, "Loss chart visualization"),
    "prodigyopt": ("prodigyopt", "1.0", None, "Prodigy optimizer (alternative to AdamW)"),
    "tensorflow": ("tensorflow", None, None, "Not used by this app — can be removed to clean up logs"),
}


def check_required_packages():
    results = []
    for label, (module, min_ver, max_ver) in REQUIRED_PACKAGES.items():
        installed = _get_version(module)
        if installed is None:
            results.append(CheckResult(
                label, "fail",
                f"Not installed (required: >={min_ver})",
                f"Install {label}.",
                f"pip install {label}",
            ))
        elif not _compare_versions(installed, min_ver, max_ver):
            max_msg = f", <{max_ver}" if max_ver else ""
            results.append(CheckResult(
                label, "warn",
                f"Version {installed} — expected >={min_ver}{max_msg}",
                f"Update {label} to a compatible version.",
                f"pip install \"{label}>={min_ver}{max_msg}\"",
            ))
        else:
            results.append(CheckResult(
                label, "pass",
                f"Version {installed}",
            ))
    return results


def check_optional_packages():
    results = []
    for label, (module, min_ver, max_ver, description) in OPTIONAL_PACKAGES.items():
        installed = _get_version(module)
        if installed is None:
            if label == "tensorflow":
                results.append(CheckResult(
                    label, "info",
                    f"Not installed. {description}",
                ))
            else:
                results.append(CheckResult(
                    label, "info",
                    f"Not installed. {description}",
                    f"Optional: install with pip install {label}",
                    f"pip install {label}",
                ))
        else:
            if label == "tensorflow":
                results.append(CheckResult(
                    label, "info",
                    f"Installed (v{installed}). {description}",
                    "This app doesn't use TensorFlow. You can uninstall it to reduce log noise.",
                    "pip uninstall tensorflow",
                ))
            else:
                results.append(CheckResult(
                    label, "pass",
                    f"Version {installed}",
                ))
    return results


def check_hf_cache():
    import os
    cache_dir = os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub")
    if not os.path.isdir(cache_dir):
        return CheckResult(
            "HF Cache", "info",
            "No HuggingFace cache found yet. Models will be downloaded on first use to: C:\\Users\\YOUR_USER\\.cache\\huggingface\\hub\\",
        )

    total_size = 0
    model_count = 0
    try:
        for item in os.listdir(cache_dir):
            item_path = os.path.join(cache_dir, item)
            if os.path.isdir(item_path):
                model_count += 1
                for root, dirs, files in os.walk(item_path):
                    for f in files:
                        try:
                            total_size += os.path.getsize(os.path.join(root, f))
                        except:
                            pass
    except Exception:
        pass

    size_gb = total_size / (1024**3) if total_size > 0 else 0
    
    symlink_warning = False
    try:
        import platform
        if platform.system() == "Windows":
            import ctypes
            is_admin = ctypes.windll.shell32.IsUserAnAdmin() != 0
            import winreg
            try:
                key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                    r"SOFTWARE\Microsoft\Windows\CurrentVersion\AppModelUnlock")
                dev_mode = winreg.QueryValueEx(key, "AllowDevelopmentWithoutDevLicense")[0]
                winreg.CloseKey(key)
            except Exception:
                dev_mode = 0
            symlink_warning = not (is_admin or dev_mode)
    except Exception:
        pass

    msg = f"{model_count} model(s) cached ({size_gb:.2f} GB). Location: {cache_dir}"
    
    if symlink_warning:
        return CheckResult(
            "HF Cache", "warn",
            msg + " (symlinks disabled - using more disk space)",
            "Enable Windows Developer Mode, or run as administrator, to use symlinks and save disk space.",
            "set HF_HUB_DISABLE_SYMLINKS_WARNING=1",
        )

    return CheckResult(
        "HF Cache", "pass",
        msg,
    )


def check_system_info():
    results = []
    results.append(CheckResult(
        "OS", "info",
        f"{platform.system()} {platform.release()} ({platform.machine()})",
    ))
    results.append(CheckResult(
        "Python", _python_status_code(),
        f"Python {platform.python_version()}",
    ))
    return results


def _python_status_code():
    major, minor = sys.version_info[:2]
    if major == 3 and 10 <= minor <= 12:
        return "pass"
    elif major == 3 and minor < 10:
        return "warn"
    else:
        return "warn"


def run_all_checks():
    results = []

    # System info
    results.extend(check_system_info())

    # CUDA / GPU
    results.append(check_cuda())

    # VRAM
    vram_result = check_vram()
    if vram_result:
        results.append(vram_result)

    # PyTorch
    results.append(check_torch_version())

    # xFormers
    results.append(check_xformers())

    # Triton
    results.append(check_triton())

    # Required packages
    results.extend(check_required_packages())

    # Optional packages
    results.extend(check_optional_packages())

    # HF cache
    results.append(check_hf_cache())

    return results


def format_results_markdown(results):
    lines = []

    status_icons = {
        "pass": "PASS",
        "warn": "WARN",
        "fail": "FAIL",
        "info": "INFO",
    }

    fails = [r for r in results if r.status == "fail"]
    warns = [r for r in results if r.status == "warn"]
    passed = [r for r in results if r.status == "pass"]
    infos = [r for r in results if r.status == "info"]

    if fails:
        lines.append("### Issues Found\n")
        for r in fails:
            lines.append(f"- **[{status_icons[r.status]}] {r.name}**: {r.message}")
            if r.suggestion:
                lines.append(f"  - Suggestion: {r.suggestion}")
            if r.command:
                lines.append(f"  - Command: `{r.command}`")
        lines.append("")

    if warns:
        lines.append("### Warnings\n")
        for r in warns:
            lines.append(f"- **[{status_icons[r.status]}] {r.name}**: {r.message}")
            if r.suggestion:
                lines.append(f"  - Suggestion: {r.suggestion}")
            if r.command:
                lines.append(f"  - Command: `{r.command}`")
        lines.append("")

    if passed:
        lines.append("### Passed\n")
        for r in passed:
            lines.append(f"- **[{status_icons[r.status]}] {r.name}**: {r.message}")
        lines.append("")

    if infos:
        lines.append("### Information\n")
        for r in infos:
            lines.append(f"- **[{status_icons[r.status]}] {r.name}**: {r.message}")
            if r.suggestion:
                lines.append(f"  - Suggestion: {r.suggestion}")
            if r.command:
                lines.append(f"  - Command: `{r.command}`")
        lines.append("")

    if not fails:
        lines.insert(0, "### Environment Check Passed\n")
        if warns:
            lines[0] = "### Environment Check — Warnings Only\n"
        elif not warns and not infos:
            lines[0] = "### All Checks Passed\n"

    return "\n".join(lines)
