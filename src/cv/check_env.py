#!/usr/bin/env python3
"""Environment check for the SmartAgriculture-AIoT CV module (P0).

Collects interpreter, OS, library and GPU information, runs a small CUDA
smoke computation (matmul + conv2d forward/backward compared against CPU),
and writes a JSON and a Markdown report.

The report deliberately omits hostname, username and absolute home paths
because it is committed to the repository.

Usage:
    python -m src.cv.check_env --require-cuda --out-dir reports/env

Exit codes: 0 = PASS, 1 = FAIL (a required check failed).
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib
import json
import os
import platform
import subprocess
import sys
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]

# (import name, distribution label) – direct dependencies from requirements.txt.
REQUIRED_MODULES: list[tuple[str, str]] = [
    ("torch", "torch"),
    ("torchvision", "torchvision"),
    ("numpy", "numpy"),
    ("PIL", "pillow"),
    ("yaml", "pyyaml"),
    ("pyarrow", "pyarrow"),
    ("huggingface_hub", "huggingface_hub"),
    ("matplotlib", "matplotlib"),
    ("fastapi", "fastapi"),
    ("uvicorn", "uvicorn"),
    ("python_multipart", "python-multipart"),
    ("httpx", "httpx"),
    ("pytest", "pytest"),
]


@dataclass
class CheckResult:
    name: str
    ok: bool
    detail: str = ""


@dataclass
class EnvReport:
    generated_at_utc: str
    status: str = "UNKNOWN"
    python: dict[str, Any] = field(default_factory=dict)
    system: dict[str, Any] = field(default_factory=dict)
    packages: dict[str, str | None] = field(default_factory=dict)
    torch_cuda: dict[str, Any] = field(default_factory=dict)
    nvidia_smi: dict[str, Any] = field(default_factory=dict)
    git: dict[str, Any] = field(default_factory=dict)
    checks: list[CheckResult] = field(default_factory=list)


def _run(cmd: list[str]) -> tuple[int, str]:
    """Run a command, returning (returncode, stripped stdout or error text)."""
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=False)
    except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
        return 127, f"{type(exc).__name__}: {exc}"
    out = proc.stdout.strip() if proc.returncode == 0 else (proc.stderr.strip() or proc.stdout.strip())
    return proc.returncode, out


def _rel_to_repo(path: str | Path) -> str:
    """Express a path relative to the repo when possible (no home paths in reports).

    Symlinks are NOT followed: ``.venv/bin/python`` links to an interpreter
    outside the repo but should still be reported as ``.venv/bin/python``.
    """
    p = Path(os.path.abspath(path))
    try:
        return p.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return "<outside-repo>"


def collect_python() -> dict[str, Any]:
    return {
        "version": platform.python_version(),
        "implementation": platform.python_implementation(),
        "executable": _rel_to_repo(sys.executable),
        "venv_prefix": _rel_to_repo(sys.prefix),
        "in_venv": sys.prefix != sys.base_prefix,
    }


def collect_system() -> dict[str, Any]:
    info: dict[str, Any] = {
        "os": platform.system(),
        "kernel": platform.release(),
        "machine": platform.machine(),
    }
    os_release = Path("/etc/os-release")
    if os_release.exists():
        for line in os_release.read_text(encoding="utf-8").splitlines():
            if line.startswith("PRETTY_NAME="):
                info["distro"] = line.split("=", 1)[1].strip('"')
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                info["cpu"] = line.split(":", 1)[1].strip()
                break
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                kib = int(line.split()[1])
                info["ram_gib"] = round(kib / 1024 / 1024, 1)
                break
    info["logical_cpus"] = os.cpu_count()
    return info


def collect_packages(report: EnvReport) -> None:
    for module_name, label in REQUIRED_MODULES:
        try:
            mod = importlib.import_module(module_name)
            version = getattr(mod, "__version__", None)
            report.packages[label] = str(version) if version is not None else "unknown"
            report.checks.append(CheckResult(f"import {module_name}", True, str(version)))
        except Exception as exc:  # import errors of any kind are reported, not raised
            report.packages[label] = None
            report.checks.append(CheckResult(f"import {module_name}", False, f"{type(exc).__name__}: {exc}"))


def collect_nvidia_smi() -> dict[str, Any]:
    code, out = _run(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total,compute_cap",
            "--format=csv,noheader",
        ]
    )
    if code != 0:
        return {"available": False, "error": out}
    gpus = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 4:
            gpus.append(
                {"name": parts[0], "driver_version": parts[1], "memory_total": parts[2], "compute_cap": parts[3]}
            )
    code2, header = _run(["nvidia-smi"])
    cuda_driver = None
    if code2 == 0:
        for line in header.splitlines():
            if "CUDA Version" in line:
                cuda_driver = line.split("CUDA Version:")[1].strip().strip("|").strip()
                break
    return {"available": True, "gpus": gpus, "driver_cuda_version": cuda_driver}


def collect_torch_cuda(report: EnvReport, require_cuda: bool) -> None:
    try:
        import torch
    except Exception as exc:
        report.torch_cuda = {"error": f"torch import failed: {exc}"}
        report.checks.append(CheckResult("torch.cuda.is_available", False, "torch not importable"))
        return

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        available = torch.cuda.is_available()
    init_warnings = sorted({str(w.message).split(" (Triggered internally")[0] for w in caught})
    info: dict[str, Any] = {
        "torch_version": torch.__version__,
        "torch_built_cuda": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "cuda_available": available,
        "cuda_init_warnings": init_warnings,
        "device_count": torch.cuda.device_count() if available else 0,
        "devices": [],
    }
    if available:
        for idx in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(idx)
            info["devices"].append(
                {
                    "index": idx,
                    "name": props.name,
                    "capability": f"{props.major}.{props.minor}",
                    "total_memory_gib": round(props.total_memory / 1024**3, 2),
                    "multiprocessors": props.multi_processor_count,
                }
            )
    report.torch_cuda = info
    report.checks.append(
        CheckResult(
            "torch.cuda.is_available",
            available or not require_cuda,
            "True" if available
            else ("False (required)" if require_cuda else "False (not required)")
            + (f"; {init_warnings[0]}" if init_warnings else ""),
        )
    )
    if available:
        report.checks.append(_cuda_smoke(torch))


def _cuda_smoke(torch: Any) -> CheckResult:
    """Run matmul and conv2d fwd/bwd on GPU and compare against CPU."""
    try:
        gen = torch.Generator().manual_seed(42)
        a = torch.randn(512, 512, generator=gen)
        b = torch.randn(512, 512, generator=gen)
        ref = a @ b
        got = (a.cuda() @ b.cuda()).cpu()
        mm_err = (ref - got).abs().max().item()

        x = torch.randn(2, 3, 64, 64, generator=gen)
        conv = torch.nn.Conv2d(3, 8, kernel_size=3, padding=1)
        y_cpu = conv(x)
        conv_gpu = torch.nn.Conv2d(3, 8, kernel_size=3, padding=1).cuda()
        conv_gpu.load_state_dict(conv.state_dict())
        x_gpu = x.cuda().requires_grad_(True)
        y_gpu = conv_gpu(x_gpu)
        y_gpu.sum().backward()
        torch.cuda.synchronize()
        conv_err = (y_cpu - y_gpu.detach().cpu()).abs().max().item()
        grad_finite = bool(torch.isfinite(x_gpu.grad).all().item())

        # TF32 may be enabled for matmul/conv on Ampere+; tolerance reflects that.
        ok = mm_err < 0.5 and conv_err < 1e-2 and grad_finite
        detail = f"matmul max_abs_err={mm_err:.3e}; conv2d max_abs_err={conv_err:.3e}; grad_finite={grad_finite}"
        return CheckResult("cuda smoke (matmul + conv2d fwd/bwd vs CPU)", ok, detail)
    except Exception as exc:
        return CheckResult("cuda smoke (matmul + conv2d fwd/bwd vs CPU)", False, f"{type(exc).__name__}: {exc}")


def collect_git() -> dict[str, Any]:
    code, head = _run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"])
    # symbolic-ref also works on an unborn branch (no commits yet), unlike rev-parse.
    code_b, branch = _run(["git", "-C", str(REPO_ROOT), "symbolic-ref", "--short", "HEAD"])
    code_s, status = _run(["git", "-C", str(REPO_ROOT), "status", "--porcelain"])
    return {
        "head": head if code == 0 else None,
        "head_note": None if code == 0 else "no commits yet (unborn branch)",
        "branch": branch if code_b == 0 else None,
        "dirty": bool(status) if code_s == 0 else None,
    }


def render_markdown(report: EnvReport) -> str:
    lines = [
        "# Environment Report",
        "",
        f"- Generated (UTC): {report.generated_at_utc}",
        f"- Status: **{report.status}**",
        "- Generated by: `python -m src.cv.check_env`",
        "",
        "## Checks",
        "",
        "| Check | Result | Detail |",
        "|---|---|---|",
    ]
    for c in report.checks:
        lines.append(f"| {c.name} | {'PASS' if c.ok else 'FAIL'} | {c.detail} |")
    lines += ["", "## Python", ""]
    lines += [f"- {k}: {v}" for k, v in report.python.items()]
    lines += ["", "## System", ""]
    lines += [f"- {k}: {v}" for k, v in report.system.items()]
    lines += ["", "## Packages", "", "| Package | Version |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in report.packages.items()]
    lines += ["", "## PyTorch / CUDA", ""]
    for k, v in report.torch_cuda.items():
        if k == "devices":
            for d in v:
                lines.append(f"- device {d['index']}: {d}")
        else:
            lines.append(f"- {k}: {v}")
    lines += ["", "## nvidia-smi", ""]
    lines += [f"- {k}: {v}" for k, v in report.nvidia_smi.items()]
    lines += ["", "## Git", ""]
    lines += [f"- {k}: {v}" for k, v in report.git.items()]
    lines.append("")
    return "\n".join(lines)


def build_report(require_cuda: bool) -> EnvReport:
    report = EnvReport(generated_at_utc=dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    report.python = collect_python()
    report.system = collect_system()
    collect_packages(report)
    report.nvidia_smi = collect_nvidia_smi()
    collect_torch_cuda(report, require_cuda)
    report.git = collect_git()
    report.status = "PASS" if all(c.ok for c in report.checks) else "FAIL"
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "reports" / "env")
    parser.add_argument(
        "--require-cuda",
        action="store_true",
        help="Fail if CUDA is unavailable (no silent CPU fallback for GPU training).",
    )
    args = parser.parse_args(argv)

    report = build_report(require_cuda=args.require_cuda)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / "environment-report.json"
    md_path = args.out_dir / "environment-report.md"
    payload = asdict(report)
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")

    for c in report.checks:
        print(f"[{'PASS' if c.ok else 'FAIL'}] {c.name}: {c.detail}")
    print(f"STATUS: {report.status}")
    print(f"wrote {_rel_to_repo(json_path)} and {_rel_to_repo(md_path)}")
    return 0 if report.status == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
