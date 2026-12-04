"""Modal jobs for the Kinyarwanda math run: a vLLM server for a policy, Halo SFT and offline GRPO, NLLB translation.

    # serve the base model (or a checkpoint on the volume: KINYAMATH_SERVE_MODEL=/mnt/halo/checkpoints/round1)
    KINYAMATH_SERVE_MODEL=Qwen/Qwen3-4B-Instruct-2507 modal serve scripts/kinyamath/modal_jobs.py
    # SFT warm start, then one offline GRPO round on rows already scored, both uploaded to the volume
    modal run scripts/kinyamath/modal_jobs.py::train --method sft --round-name sft --data data/sft_rows.jsonl
    modal run scripts/kinyamath/modal_jobs.py::train --method grpo/offline --round-name round1         --data data/round1_scored.jsonl --init checkpoints/sft/checkpoint-<step>

Training runs stock Halo 1.3.0 on the public Halo image (the rewards are already in the rows); the server runs stock
vLLM. The server asks for the key in the Modal secret ``kinyamath-vllm`` (``VLLM_API_KEY``). ``translate_nllb``
translates sentences to Kinyarwanda with NLLB-200 (scripts/kinyamath/translate_nllb.py drives it).
"""

import os
import subprocess
from pathlib import Path

import modal
import torch
import yaml
from huggingface_hub import HfApi
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

APP_NAME = "kinyamath"
MOUNT = "/mnt/halo"
SERVE_MODEL = os.environ.get("KINYAMATH_SERVE_MODEL", "Qwen/Qwen3-4B-Instruct-2507")
SERVE_GPU = os.environ.get("KINYAMATH_SERVE_GPU", "H100")
TRAIN_GPU = os.environ.get("KINYAMATH_TRAIN_GPU", "H100")
NLLB_MODEL = "facebook/nllb-200-3.3B"
EXAMPLES = Path(__file__).resolve().parent / "../../examples"
RECIPES = {
    "sft": EXAMPLES / "sft/qwen3/qwen3-4b-kinyamath-sft.yaml",
    "grpo/offline": EXAMPLES / "grpo/offline/qwen3/offline-grpo-qwen3-4b-kinyamath.yaml",
}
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
    .add_local_dir(EXAMPLES / "sft/qwen3", "/recipe/sft")
    .add_local_dir(EXAMPLES / "grpo/offline/qwen3", "/recipe/grpo/offline")
)

# The judges' setting: this checkout at /workspace on the public Halo image.
checkout_image = halo_image.add_local_dir(
    EXAMPLES.parent, "/workspace", ignore=[".git", ".venv*", "**/__pycache__", "checkpoints", ".env"]
)

nllb_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("torch==2.11.0", "transformers==5.24.0", "sentencepiece", "accelerate")
    .env({**CACHE_ENV, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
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
def train(method: str, round_name: str, data: str, init: str = "", max_steps: int = 0, overrides: str = "") -> int:
    """Halo ``method`` (``sft`` or ``grpo/offline``) from ``init`` (a checkpoint on the volume, or the recipe's base
    model) on rows at ``data`` (relative to the volume); writes the checkpoint under ``checkpoints/<round_name>``.
    ``overrides`` holds space-separated ``--field=value`` scalar overrides for the recipe."""
    _make_dirs()
    recipe = Path("/recipe", method, RECIPES[method].name)
    config = yaml.safe_load(recipe.read_text())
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
    command = ["whitehalo", "launch", method, str(run_config), "-n", "1", *overrides.split()]
    result = subprocess.run(command, check=False)
    volume.commit()
    return result.returncode


@app.function(image=checkout_image, gpu=TRAIN_GPU, volumes={MOUNT: volume}, timeout=3 * 3600)
def evaluate_checkout(model: str, output: str, limit: int = 0) -> int:
    """scripts/kinyamath/evaluate.py run locally on the GPU, as the judges run it; ``model`` is a Hub ID or a path on
    the volume, and the results land at ``output`` on the volume."""
    _make_dirs()
    os.chdir("/workspace")
    command = ["python", "scripts/kinyamath/evaluate.py", "--model", model, "--output", f"{MOUNT}/{output}"]
    result = subprocess.run(command + (["--limit", str(limit)] if limit else []), check=False)
    volume.commit()
    return result.returncode


@app.function(
    image=nllb_image, volumes={MOUNT: volume}, secrets=[modal.Secret.from_name("kinyamath-hf")], timeout=3600
)
def publish_checkpoint(path: str, repo: str, card: str) -> str:
    """Upload the checkpoint at ``path`` on the volume to the private model repo ``repo`` with ``card`` as its
    README, leaving out the trainer's optimizer and RNG state. Returns the repo's URL."""
    api = HfApi()
    api.create_repo(repo, private=True, exist_ok=True)
    Path(MOUNT, path, "README.md").write_text(card, encoding="utf-8")
    api.upload_folder(
        repo_id=repo,
        folder_path=f"{MOUNT}/{path}",
        ignore_patterns=["optimizer*", "rng_state*", "scheduler*", "trainer_state.json", "training_args.bin"],
    )
    return f"https://huggingface.co/{repo}"


@app.cls(image=nllb_image, gpu="L40S", volumes={MOUNT: volume}, timeout=3600, scaledown_window=5 * 60)
class Translator:
    @modal.enter()
    def load(self) -> None:
        _make_dirs()
        self.tokenizer = AutoTokenizer.from_pretrained(NLLB_MODEL, src_lang="eng_Latn")
        self.model = AutoModelForSeq2SeqLM.from_pretrained(NLLB_MODEL, dtype=torch.bfloat16).to("cuda").eval()
        volume.commit()

    @modal.method()
    def translate_nllb(self, sentences: list[str], batch_size: int = 24) -> list[str]:
        """English sentences to Kinyarwanda, in order; beam search 4. Sentences run longest first, and a batch that
        runs out of GPU memory is split in half and retried."""
        order = sorted(range(len(sentences)), key=lambda index: -len(sentences[index]))
        out: dict[int, str] = {}
        pending = [order[start : start + batch_size] for start in range(0, len(order), batch_size)]
        while pending:
            batch = pending.pop()
            try:
                out.update(zip(batch, self._generate([sentences[index] for index in batch]), strict=True))
                continue
            except torch.OutOfMemoryError:
                if len(batch) == 1:
                    raise
            # Outside the handler, so the failed batch's tensors are already freed.
            torch.cuda.empty_cache()
            pending += [batch[: len(batch) // 2], batch[len(batch) // 2 :]]
        return [out[index] for index in range(len(sentences))]

    def _generate(self, sentences: list[str]) -> list[str]:
        batch = self.tokenizer(sentences, return_tensors="pt", padding=True, truncation=True, max_length=256).to(
            "cuda"
        )
        target = self.tokenizer.convert_tokens_to_ids("kin_Latn")
        with torch.inference_mode():
            tokens = self.model.generate(**batch, forced_bos_token_id=target, num_beams=4, max_new_tokens=320)
        return self.tokenizer.batch_decode(tokens, skip_special_tokens=True)
