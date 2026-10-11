"""Python-only launching of the pinned training and vLLM containers."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess

from scripts.parameters import REPO_ROOT


def container_command(runtime, arguments):
    if runtime not in {"training", "vllm"}:
        raise ValueError(runtime)
    executable = shutil.which("apptainer")
    if executable is None:
        modulecmd = shutil.which("modulecmd")
        if modulecmd is None:
            raise RuntimeError("Install Apptainer or load the apptainer/1.3.5 environment module")
        # Standard Environment Modules emits Python for environment changes.
        result = subprocess.run([modulecmd, "python", "load", "apptainer/1.3.5"],
                                check=True, capture_output=True, text=True)
        exec(compile(result.stdout, "<modulecmd apptainer>", "exec"), {"os": os})
        executable = shutil.which("apptainer")
    if executable is None:
        raise RuntimeError("Apptainer is unavailable after loading the module")
    env = dict(os.environ)
    env["APPTAINERENV_OURO_RUNTIME"] = runtime
    env["APPTAINERENV_PYTHONUNBUFFERED"] = "1"
    binds = ["--bind", f"{REPO_ROOT}:{REPO_ROOT}"]
    if runtime == "training":
        image = REPO_ROOT / "containers/nvidia-pytorch-25.01-py3.sif"
        python = str(REPO_ROOT / ".venv-ouro-gpu/bin/python")
        env["APPTAINERENV_PYTHONPATH"] = str(REPO_ROOT)
        env["APPTAINERENV_HF_MODULES_CACHE"] = str(REPO_ROOT / ".hf_modules")
        if "--method" in arguments and arguments[arguments.index("--method") + 1] == "osft":
            # NGC environment overrides can defeat the PyTorch allow_tf32 flag.
            env["APPTAINERENV_TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"] = "0"
            env["APPTAINERENV_NVIDIA_TF32_OVERRIDE"] = "0"
    else:
        image = REPO_ROOT / "containers/nvidia-vllm-26.02-py3.sif"
        python = "python3"
        cache = REPO_ROOT.parent / ".cache/vllm"
        cache.mkdir(parents=True, exist_ok=True)
        binds += ["--bind", f"{cache}:{cache}"]
        env.update(APPTAINERENV_VLLM_CACHE_ROOT=str(cache), APPTAINERENV_CUDA_VISIBLE_DEVICES="0",
                   APPTAINERENV_HF_HUB_OFFLINE="1",
                   APPTAINERENV_PYTHONPATH=f"{REPO_ROOT / '.vllm-metrics'}:{REPO_ROOT}",
                   APPTAINERENV_HF_MODULES_CACHE=str(REPO_ROOT / ".hf_modules_vllm"))
    if not image.is_file():
        raise FileNotFoundError(image)
    return [executable, "exec", "--nv", *binds, "--pwd", str(REPO_ROOT), str(image), python,
            str(REPO_ROOT / "scripts/experiment.py"), *arguments], env


def run_in_container(runtime, arguments):
    command, env = container_command(runtime, arguments)
    subprocess.run(command, env=env, cwd=REPO_ROOT, check=True)
