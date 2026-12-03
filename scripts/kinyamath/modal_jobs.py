"""Modal jobs for the Kinyarwanda math run: an OpenAI-compatible vLLM server for a policy, and Halo offline GRPO.

    # serve the base model (or a checkpoint on the volume: KINYAMATH_SERVE_MODEL=/mnt/halo/checkpoints/round1)
    KINYAMATH_SERVE_MODEL=Qwen/Qwen3-4B-Instruct-2507 modal serve scripts/kinyamath/modal_jobs.py
    # train one round on rows already scored and uploaded to the volume
    modal run scripts/kinyamath/modal_jobs.py::train --round-name round1 --data data/round1_scored.jsonl

Both run on the public Halo images, so the training is stock Halo 1.3.0: the rewards are already in the rows.
The server asks for the key in the Modal secret ``kinyamath-vllm`` (``VLLM_API_KEY``).
"""

import os
import subprocess
from pathlib import Path

import modal
import yaml

APP_NAME = "kinyamath"
MOUNT = "/mnt/halo"
SERVE_MODEL = os.environ.get("KINYAMATH_SERVE_MODEL", "Qwen/Qwen3-4B-Instruct-2507")
SERVE_GPU = os.environ.get("KINYAMATH_SERVE_GPU", "H100")
TRAIN_GPU = os.environ.get("KINYAMATH_TRAIN_GPU", "H100")
RECIPE = Path(__file__).resolve().parent / "../../examples/grpo/offline/qwen3/offline-grpo-qwen3-4b-kinyamath.yaml"
CACHE_ENV = {
    "HF_HOME": f"{MOUNT}/hf",
    "HF_DATASETS_CACHE": f"{MOUNT}/hf/datasets",
    "TMPDIR": f"{MOUNT}/tmp",
    "HALO_DATA_ROOT": MOUNT,
}

app = modal.App(APP_NAME)
volume = modal.Volume.from_name("kinyamath", create_if_missing=True, version=2)

vllm_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("vllm==0.32.0")
    .env(
        {
            **CACHE_ENV,
            "KINYAMATH_SERVE_MODEL": SERVE_MODEL,
            "VLLM_USE_FLASHINFER_SAMPLER": "0",
            "VLLM_ATTENTION_BACKEND": "FLASH_ATTN",
        }
    )
)
halo_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'")
    .env(
        {
            **CACHE_ENV,
            "PYTHONPATH": "/workspace",
            "HALO_IN_CONTAINER": "1",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
    .add_local_file(RECIPE, "/recipe/offline-grpo.yaml")
)


def _make_dirs() -> None:
    for sub in ("hf/datasets", "tmp", "checkpoints", "data"):
        Path(MOUNT, sub).mkdir(parents=True, exist_ok=True)


@app.function(
    image=vllm_image,
    gpu=SERVE_GPU,
    volumes={MOUNT: volume},
    secrets=[modal.Secret.from_name("kinyamath-vllm")],
    timeout=6 * 3600,
    scaledown_window=10 * 60,
)
@modal.concurrent(max_inputs=512)
@modal.web_server(8000, startup_timeout=20 * 60)
def serve() -> None:
    _make_dirs()
    model = os.environ["KINYAMATH_SERVE_MODEL"]
    subprocess.Popen(
        [
            "vllm",
            "serve",
            model,
            "--served-model-name",
            "policy",
            "--port",
            "8000",
            "--host",
            "0.0.0.0",
            "--max-model-len",
            "4096",
            "--gpu-memory-utilization",
            "0.92",
            "--max-num-seqs",
            "256",
            "--enable-prefix-caching",
            "--api-key",
            os.environ["VLLM_API_KEY"],
        ]
    )


@app.function(
    image=halo_image,
    gpu=TRAIN_GPU,
    volumes={MOUNT: volume},
    timeout=6 * 3600,
)
def train(round_name: str, data: str, init: str = "", max_steps: int = 0) -> int:
    """Offline GRPO from ``init`` (a checkpoint on the volume, or the recipe's base model) on scored rows at
    ``data`` (relative to the volume); writes the checkpoint to ``checkpoints/<round_name>``."""
    _make_dirs()
    config = yaml.safe_load(Path("/recipe/offline-grpo.yaml").read_text())
    config["dataset"] = [f"{MOUNT}/{data}"]
    config["output_dir"] = f"{MOUNT}/checkpoints/{round_name}"
    if init:
        config["model_name_or_path"] = f"{MOUNT}/{init}"
        config.pop("model_revision", None)
    if max_steps:
        config["max_steps"] = max_steps
    run_config = Path(MOUNT, "tmp", f"{round_name}.yaml")
    run_config.write_text(yaml.safe_dump(config, sort_keys=False))
    os.chdir("/workspace")
    result = subprocess.run(["whitehalo", "launch", "grpo/offline", str(run_config), "-n", "1"], check=False)
    volume.commit()
    return result.returncode
