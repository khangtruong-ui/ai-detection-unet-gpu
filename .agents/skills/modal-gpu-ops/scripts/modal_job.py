"""Run one shell command on a Modal GPU or CPU, with this repo checked out at a git ref.

    SID_GPU=T4 SID_HOURS=1 modal run --detach .agents/skills/modal-gpu-ops/scripts/modal_job.py \
        --cmd "sid-train --config ... --hf-repo KhangTruong/<exp> --push-to-hub" --ref <pushed-branch>

    SID_GPU=none SID_HOURS=1 modal run .agents/skills/modal-gpu-ops/scripts/modal_job.py \\
        --cmd "pytest -n 4 -q -o addopts='' --timeout=240" --ref <pushed-branch>

``SID_GPU=none`` is a CPU container with no Hugging Face secret (for tests and CPU analysis of public data).

Env (read on the launching machine): SID_GPU (T4), SID_HOURS (1, max 24), SID_CPU (2 physical
cores), SID_MEM_GIB (8), SID_CREDIT (30, monthly free credit in USD). Modal bills CPU and memory at
the larger of the request and the actual use, so the request is a floor on the price, not a cap.
Only needs `modal` locally; torch and the repo are installed in the Modal image.
"""

import json
import os
import subprocess

import modal

REPO = "https://github.com/khangtruong-ui/ai-detection-unet-gpu"
GPU = os.environ.get("SID_GPU", "T4")
CPU_ONLY = GPU.lower() == "none"
HOURS = float(os.environ.get("SID_HOURS", "1"))
CORES = float(os.environ.get("SID_CPU", "2"))
MEM_GIB = int(os.environ.get("SID_MEM_GIB", "8"))
RATE_KEYS = {
    "T4": "t4", "L4": "l4", "A10": "a10g", "L40S": "l40s",
    "A100": "a100_40gb", "A100-40GB": "a100_40gb", "A100-80GB": "a100_80gb",
    "RTX-PRO-6000": "rtx6000", "H100": "h100", "H200": "h200", "B200": "b200", "B300": "b300",
}

app = modal.App("sid-unet-job")
volume = modal.Volume.from_name("sid-unet-data", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install("uv")
    .run_commands(
        f"git clone {REPO} /repo",
        "cd /repo && uv pip install --system -e '.[all]'",
    )
    .env(
        {
            # the container imports this file again, so it must see the same choice as the launcher
            "SID_GPU": GPU,
            "HF_HOME": "/data/cache/huggingface",
            # sid-train / sid-cross-eval detach by default, which would end the container early.
            "SID_UNET_NO_DETACH": "1",
        }
    )
)


@app.function(
    image=image,
    gpu=None if CPU_ONLY else GPU,
    cpu=CORES,
    memory=MEM_GIB * 1024,
    timeout=int(HOURS * 3600),
    retries=0,
    secrets=[] if CPU_ONLY else [modal.Secret.from_name("huggingface")],
    volumes={"/data": volume},
)
def job(cmd: str, ref: str) -> None:
    def sh(command: str) -> None:
        subprocess.run(["bash", "-o", "pipefail", "-c", command], cwd="/repo", check=True)

    # The ref is passed as an argv item, never interpolated into a shell line.
    subprocess.run(["git", "fetch", "--quiet", "origin", "--", ref], cwd="/repo", check=True)
    sh("git checkout --quiet --force FETCH_HEAD && git log --oneline -1")
    sh("uv pip install --quiet --system -e '.[all]'")
    os.makedirs("/data/outputs", exist_ok=True)
    if not os.path.lexists("/repo/outputs"):
        os.symlink("/data/outputs", "/repo/outputs")
    if CPU_ONLY:
        # HF_HOME is on the shared volume, where an earlier job may have left a token file
        os.environ["HF_TOKEN_PATH"] = "/nonexistent"
    else:
        sh("nvidia-smi --query-gpu=name,memory.total --format=csv")
    try:
        sh(cmd)
    finally:
        volume.commit()


def _modal_json(*args: str) -> dict:
    out = subprocess.run(["modal", *args, "--json"], capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


@app.local_entrypoint()
def main(cmd: str, ref: str = "main") -> None:
    name, _, count = GPU.partition(":")
    key = RATE_KEYS.get(name.rstrip("!+").upper())
    if key is None and not CPU_ONLY:
        raise SystemExit(f"unknown GPU '{GPU}': add it to RATE_KEYS so its cost can be checked")
    rates = _modal_json("billing", "rates")
    hourly = CORES * float(rates["cpu_hour_cost"]) + MEM_GIB * float(rates["mem_gib_hour_cost"])
    if not CPU_ONLY:
        hourly += int(count or 1) * float(rates[f"gpu_hour_cost_{key}"])
    used = float(_modal_json("billing", "summary")["metered_cost"])
    left = float(os.environ.get("SID_CREDIT", "30")) - used
    worst = hourly * HOURS
    print(f"[budget] {GPU} ${hourly:.2f}/h x {HOURS:g} h = ${worst:.2f}; credit left ${left:.2f}")
    if worst > left - 1.0:  # keep $1 for image builds, storage and billing lag
        raise SystemExit("[budget] not launched: would leave less than $1 of free credit")
    job.remote(cmd, ref)
