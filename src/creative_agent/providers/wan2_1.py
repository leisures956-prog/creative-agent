from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


class WanI2VError(RuntimeError):
    pass


class WanI2VProvider:
    def __init__(
        self,
        repo_dir: str | Path,
        model_dir: str | Path,
        output_dir: str | Path,
        device: str = "0",
        size: str = "832*480",
        offload_model: bool = True,
        frame_num: int = 41,
        python_executable: str | None = None,
    ):
        self.repo_dir = Path(repo_dir).resolve()
        self.model_dir = Path(model_dir).resolve()
        self.output_dir = Path(output_dir).resolve()
        self.device = device
        self.size = size
        self.offload_model = offload_model
        self.frame_num = frame_num
        self.python_executable = python_executable or sys.executable

    def build_command(
        self,
        image_ref: str,
        prompt: str,
        output_path: str | Path,
        frame_num: int | None = None,
        sample_steps: int = 20,
        seed: int = 42,
    ) -> list[str]:
        image_path = Path(image_ref).resolve()
        output_path = Path(output_path).resolve()
        frame_num = frame_num or self.frame_num

        if not image_path.is_file():
            raise WanI2VError(f"input image does not exist: {image_path}")
        if not (frame_num >= 5 and (frame_num - 1) % 4 == 0):
            raise WanI2VError("frame_num must be 4n+1")
        if not prompt.strip():
            raise WanI2VError("prompt must not be empty")

        output_path.parent.mkdir(parents=True, exist_ok=True)

        return [
            self.python_executable,
            str(self.repo_dir / "generate.py"),
            "--task",
            "i2v-14B",
            "--size",
            self.size,
            "--frame_num",
            str(frame_num),
            "--ckpt_dir",
            str(self.model_dir),
            "--offload_model",
            str(self.offload_model),
            "--image",
            str(image_path),
            "--prompt",
            prompt,
            "--sample_steps",
            str(sample_steps),
            "--base_seed",
            str(seed),
            "--save_file",
            str(output_path),
        ]

    @staticmethod
    def _probe(path: Path) -> dict[str, Any]:
        ffprobe = shutil.which("ffprobe")
        if not ffprobe:
            return {}

        result = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-show_entries",
                "format=duration,size",
                "-show_entries",
                "stream=width,height,nb_frames,r_frame_rate",
                "-of",
                "json",
                str(path),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        payload = json.loads(result.stdout)
        stream = (payload.get("streams") or [{}])[0]
        fmt = payload.get("format") or {}

        output: dict[str, Any] = {}
        for key in ("width", "height", "nb_frames", "r_frame_rate"):
            if key in stream:
                output[key] = stream[key]
        if "duration" in fmt:
            output["duration_sec"] = float(fmt["duration"])
        if "size" in fmt:
            output["file_size_bytes"] = int(fmt["size"])
        return output

    def generate_video(
        self,
        image_ref: str,
        prompt: str,
        output_path: str | Path | None = None,
        frame_num: int | None = None,
        sample_steps: int = 20,
        seed: int = 42,
    ) -> dict[str, Any]:
        image_path = Path(image_ref).resolve()
        if output_path is None:
            digest = hashlib.sha256(
                f"{image_path}|{prompt}|{seed}".encode("utf-8")
            ).hexdigest()[:12]
            output_path = self.output_dir / f"wan_i2v_{digest}.mp4"

        output_path = Path(output_path).resolve()
        command = self.build_command(
            image_ref=str(image_path),
            prompt=prompt,
            output_path=output_path,
            frame_num=frame_num,
            sample_steps=sample_steps,
            seed=seed,
        )

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = self.device

        started = time.perf_counter()
        subprocess.run(
            command,
            cwd=str(self.repo_dir),
            env=env,
            check=True,
        )
        elapsed_ms = (time.perf_counter() - started) * 1000

        if not output_path.is_file() or output_path.stat().st_size == 0:
            raise WanI2VError(f"Wan2.1 did not create a valid video: {output_path}")

        file_hash = hashlib.sha256(output_path.read_bytes()).hexdigest()
        media = self._probe(output_path)

        return {
            "artifact_id": f"wan2_1_i2v_{file_hash[:12]}",
            "artifact_type": "video",
            "uri": str(output_path),
            "provider": "wan2.1-i2v-14b",
            "real_generation": True,
            "elapsed_ms": round(elapsed_ms, 3),
            "width": media.get("width"),
            "height": media.get("height"),
            "duration_sec": media.get("duration_sec"),
            "metadata": {
                "mode": "local_wan2_1",
                "source_image_ref": str(image_path),
                "frame_num": frame_num or self.frame_num,
                "sample_steps": sample_steps,
                "seed": seed,
                "sha256": file_hash,
                **media,
            },
        }
