#!/usr/bin/env python
"""Online GRPO for Kinyamath on one 2xH100 Modal container: Halo's patched vLLM 0.32.0 server on GPU 1, the trainer
on GPU 0, weights synced over NCCL on the loopback interface. Both run in one container because Modal's links between
containers carry IPv6 only. The vLLM server is built as Dockerfile.vllm builds it, in its own venv on the trainer image.

    python -m modal run --detach scripts/kinyamath/online_grpo_modal.py --name ogrpo \\
        --config examples/grpo/online/qwen3/online-grpo-qwen3-4b-kinyamath.yaml

Checkpoints land on the ``kinyamath`` volume under ``checkpoints/<name>``, the two logs under ``ogrpo/<name>``.
"""

import os
import subprocess
import time
from pathlib import Path

import modal
import yaml

# Joined rather than indexed: inside the container the module sits at /root, with no parents to index.
REPO = Path(__file__).resolve().parent / "../.."
DOCKER = REPO / "docker"
MOUNT = "/mnt/halo"
TRAINER_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
VLLM_VERSION = "0.32.0"
VLLM_ENV = "/opt/vllmenv"
VLLM_PORT = 8000
# Seconds to wait for the vLLM server to answer /health before the run fails.
SERVER_START_TIMEOUT = 900

volume = modal.Volume.from_name("kinyamath", create_if_missing=True)
image = (
    modal.Image.from_registry(TRAINER_IMAGE)
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12'")
    .run_commands(
        f"uv venv --seed {VLLM_ENV} --python /usr/bin/python3",
        f"uv pip install --python {VLLM_ENV}/bin/python 'vllm=={VLLM_VERSION}'",
    )
    .add_local_file(DOCKER / "engine_source_patch.py", "/opt/halo/engine_source_patch.py", copy=True)
    .add_local_file(DOCKER / "vllm/patches/patch_vllm_source.py", "/opt/halo/patch_vllm_source.py", copy=True)
    .run_commands(f"cd /opt/halo && {VLLM_ENV}/bin/python patch_vllm_source.py")
    # The server's NCCL is pinned to the trainer's, read from uv.lock, so the two speak the same wire protocol.
    .add_local_file(REPO / "uv.lock", "/tmp/uv.lock", copy=True)
    .add_local_file(DOCKER / "nccl_pin.py", "/tmp/nccl_pin.py", copy=True)
    .run_commands(
        f"NCCL_V=$({VLLM_ENV}/bin/python /tmp/nccl_pin.py /tmp/uv.lock) && "
        f'uv pip install --python {VLLM_ENV}/bin/python "nvidia-nccl-cu13==${{NCCL_V}}" --no-deps',
        "mkdir -p /opt/nccl_compat/halo/weight_sync/transport && touch /opt/nccl_compat/halo/__init__.py "
        "/opt/nccl_compat/halo/weight_sync/__init__.py /opt/nccl_compat/halo/weight_sync/transport/__init__.py && "
        "echo 'from vllm.distributed.device_communicators.pynccl_wrapper import *' "
        "> /opt/nccl_compat/halo/weight_sync/transport/nccl_library.py",
    )
    .add_local_dir(
        DOCKER / "vllm/patches",
        "/opt/vllm_patches",
        copy=True,
        ignore=["patch_vllm_source.py", "patch_vllm_inkling2.py", "verify_topp_split_guard.py"],
    )
    .add_local_file(DOCKER / "vllm/verify_image.py", "/tmp/verify_image.py", copy=True)
    .run_commands(
        "PYTHONPATH=/opt/vllm_patches:/opt/nccl_compat VLLM_USE_V2_MODEL_RUNNER=1 VLLM_ENFORCE_STRICT_TOOL_CALLING=0 "
        f"{VLLM_ENV}/bin/python /tmp/verify_image.py release {VLLM_VERSION}"
    )
    .env(
        {
            "HF_HOME": f"{MOUNT}/hf",
            "HALO_IN_CONTAINER": "1",
            "PYTHONPATH": "/workspace",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        }
    )
    .add_local_dir(
        REPO,
        "/workspace",
        ignore=[".git", ".venv*", "**/__pycache__", "checkpoints", ".env", "*.tar.gz", ".ruff_cache", ".pytest_cache"],
    )
)
app = modal.App("kinyamath-online-grpo", image=image)
# Weight sync stays on the loopback interface: both processes share the host.
LOOPBACK_NCCL = {"NCCL_IB_DISABLE": "1", "NCCL_NET": "Socket", "NCCL_SOCKET_IFNAME": "lo", "NCCL_DEBUG": "WARN"}


def build_server_env() -> dict:
    """The vLLM server's environment: its venv, Halo's server patches and the pinned NCCL, on GPU 1."""
    nccl_dir = subprocess.run(
        [f"{VLLM_ENV}/bin/python", "-c", "import nvidia.nccl; print(list(nvidia.nccl.__path__)[0])"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    env = {key: value for key, value in os.environ.items() if not key.startswith("PYTHON")}
    env.update(
        LOOPBACK_NCCL,
        PYTHONPATH="/opt/vllm_patches:/opt/nccl_compat",
        VLLM_USE_V2_MODEL_RUNNER="1",
        VLLM_NCCL_SO_PATH=f"{nccl_dir}/lib/libnccl.so.2",
        VLLM_SERVER_DEV_MODE="1",
        VLLM_ENFORCE_STRICT_TOOL_CALLING="0",
        CUDA_VISIBLE_DEVICES="1",
        PATH=f"{VLLM_ENV}/bin:{os.environ['PATH']}",
    )
    return env


def wait_for_server(server: subprocess.Popen, log: Path) -> None:
    deadline = time.monotonic() + SERVER_START_TIMEOUT
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"vLLM exited with {server.returncode}:\n{log.read_text()[-5000:]}")
        if subprocess.run(["curl", "-sf", f"localhost:{VLLM_PORT}/health"], capture_output=True).returncode == 0:
            return
        time.sleep(5)
    raise TimeoutError(f"vLLM did not answer /health within {SERVER_START_TIMEOUT} s; see {log}")


@app.function(gpu="H100:2", volumes={MOUNT: volume}, timeout=6 * 3600, cpu=16, memory=131072)
def run(name: str, config: str, overrides: str = "") -> int:
    """Serve the config's model (or the one ``--model_name_or_path`` in ``overrides`` names) on GPU 1, train on
    GPU 0, and return the trainer's exit code."""
    log_dir = Path(MOUNT, "ogrpo", name)
    log_dir.mkdir(parents=True, exist_ok=True)
    config = config.replace("\\", "/")
    model = yaml.safe_load(Path("/workspace", config).read_text())["model_name_or_path"]
    for override in overrides.split():
        if override.startswith("--model_name_or_path="):
            model = override.split("=", 1)[1]
    server_log = log_dir / "vllm.log"
    with server_log.open("w") as out:
        server = subprocess.Popen(
            [
                f"{VLLM_ENV}/bin/vllm", "serve", model, "--port", str(VLLM_PORT),
                "--gpu-memory-utilization", "0.85", "--max-model-len", "2048",
                "--weight-transfer-config", '{"backend": "nccl"}', "--moe-backend", "triton",
                "--return-tokens-as-token-ids", "--logprobs-mode", "processed_logprobs", "--enable-prefix-caching",
            ],
            env=build_server_env(),
            stdout=out,
            stderr=subprocess.STDOUT,
        )  # fmt: skip
    try:
        wait_for_server(server, server_log)
        trainer_env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", **LOOPBACK_NCCL)
        command = [
            "python", "scripts/training/grpo/online.py", config,
            f"--output_dir={MOUNT}/checkpoints/{name}", *overrides.split(),
        ]  # fmt: skip
        with (log_dir / "train.log").open("w") as out:
            code = subprocess.run(command, cwd="/workspace", env=trainer_env, stdout=out, stderr=subprocess.STDOUT)
    finally:
        server.terminate()
        volume.commit()
    print((log_dir / "train.log").read_text()[-6000:])
    return code.returncode


@app.local_entrypoint()
def main(name: str, config: str, overrides: str = "") -> None:
    print("trainer exit code", run.remote(name, config, overrides))
