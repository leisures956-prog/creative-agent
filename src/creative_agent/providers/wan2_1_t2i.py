
from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import time
from pathlib import Path

from .generation import (
    GeneratedArtifact,
    GenerationRequest,
    ImageGeneratorProvider,
)

try:
    from PIL import Image
except ImportError:
    Image = None


class WanT2IProvider(ImageGeneratorProvider):
    provider_name = "wan2.1-t2i-14b"

    def __init__(
        self,
        repo_dir: str | Path,
        model_dir: str | Path,
        output_dir: str | Path,
        device: str = "0",
        python_executable: str | None = None,
        size: str = "1024*1024",
        offload_model: bool = True,
    ):
        self.repo_dir = Path(repo_dir)
        self.model_dir = Path(model_dir)
        self.output_dir = Path(output_dir)
        self.device = str(device)
        self.python_executable = (
            python_executable
            or os.getenv("WAN_T2I_PYTHON")
            or os.getenv("WAN_PYTHON")
            or sys.executable
        )
        self.size = size
        self.offload_model = offload_model

    def build_command(
        self,
        prompt: str,
        output_path: str | Path,
        seed: int = 42,
        sample_steps: int = 50,
    ) -> list[str]:
        return [
            self.python_executable,
            str(self.repo_dir / "generate.py"),
            "--task",
            "t2i-14B",
            "--size",
            self.size,
            "--ckpt_dir",
            str(self.model_dir),
            "--offload_model",
            str(self.offload_model),
            "--prompt",
            prompt,
            "--base_seed",
            str(seed),
            "--sample_steps",
            str(sample_steps),
            "--save_file",
            str(output_path),
        ]

    def generate(self, request: GenerationRequest) -> GeneratedArtifact:
        if request.output_type != "image":
            raise ValueError("WanT2IProvider only supports image generation")

        metadata = dict(request.metadata or {})
        seed = int(metadata.get("seed", 42))
        sample_steps = int(metadata.get("sample_steps", 50))

        token = hashlib.sha256(
            f"{request.prompt}|{request.aspect_ratio}|{seed}".encode("utf-8")
        ).hexdigest()[:12]

        output_path = Path(
            metadata.get(
                "output_path",
                self.output_dir / f"wan_t2i_{token}.png",
            )
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)

        command = self.build_command(
            prompt=request.prompt,
            output_path=output_path,
            seed=seed,
            sample_steps=sample_steps,
        )

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = self.device

        log_path = os.getenv("WAN_T2I_LOG_PATH")
        log_handle = None
        started = time.perf_counter()

        try:
            if log_path:
                log_file = Path(log_path)
                log_file.parent.mkdir(parents=True, exist_ok=True)
                log_handle = log_file.open("ab")
                stdout = log_handle
            else:
                stdout = subprocess.PIPE

            completed = subprocess.run(
                command,
                cwd=str(self.repo_dir),
                env=env,
                stdout=stdout,
                stderr=subprocess.STDOUT,
                check=False,
            )
        finally:
            if log_handle is not None:
                log_handle.close()

        elapsed_ms = (time.perf_counter() - started) * 1000

        if completed.returncode != 0:
            detail = ""
            if log_path and Path(log_path).is_file():
                detail = Path(log_path).read_text(
                    encoding="utf-8",
                    errors="replace",
                )[-4000:]
            elif completed.stdout:
                detail = completed.stdout[-4000:].decode(
                    "utf-8",
                    errors="replace",
                )

            raise RuntimeError(
                f"Wan T2I failed with return code "
                f"{completed.returncode}\\n{detail}"
            )

        if not output_path.is_file() or output_path.stat().st_size == 0:
            raise RuntimeError(f"Wan T2I output missing: {output_path}")

        width = 0
        height = 0
        if Image is not None:
            with Image.open(output_path) as image:
                width, height = image.size

        digest = hashlib.sha256(output_path.read_bytes()).hexdigest()

        return GeneratedArtifact(
            artifact_id=f"wan_t2i_{token}",
            artifact_type="image",
            uri=str(output_path),
            provider=self.provider_name,
            real_generation=True,
            elapsed_ms=elapsed_ms,
            width=width,
            height=height,
            duration_sec=None,
            metadata={
                "mode": "local_wan2_1_t2i",
                "prompt": request.prompt,
                "size": self.size,
                "seed": seed,
                "sample_steps": sample_steps,
                "sha256": digest,
            },
        )
