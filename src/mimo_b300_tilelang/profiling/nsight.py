from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


@dataclass(frozen=True)
class NsightSystemsConfig:
    output: Path
    trace: str = "cuda,nvtx,nvlink,osrt,cudnn,cublas,nccl"
    gpu_metrics_device: str = "all"

    def build(self, command: Sequence[str]) -> list[str]:
        return [
            "nsys",
            "profile",
            "-t",
            self.trace,
            "--cuda-memory-usage=true",
            f"--gpu-metrics-device={self.gpu_metrics_device}",
            "--force-overwrite=true",
            "-o",
            str(self.output),
            *command,
        ]


@dataclass(frozen=True)
class NsightComputeConfig:
    output: Path
    kernel_name: str | None = None
    sections: tuple[str, ...] = (
        "SpeedOfLight",
        "MemoryWorkloadAnalysis",
        "SchedulerStats",
        "WarpStateStats",
        "LaunchStats",
    )

    def build(self, command: Sequence[str]) -> list[str]:
        cmd = ["ncu", "--target-processes", "all", "--kernel-name-base", "demangled"]
        for section in self.sections:
            cmd += ["--section", section]
        if self.kernel_name:
            cmd += ["--kernel-name", self.kernel_name]
        cmd += ["-o", str(self.output), *command]
        return cmd
