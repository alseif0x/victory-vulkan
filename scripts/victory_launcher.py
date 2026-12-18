#!/usr/bin/env python3
"""Smart hardware-aware hybrid launcher (TUI + zenity GUI + CLI) for the native Vulkan backend.

Pure Python standard library (zero external dependencies).
Detects GPU vendor/model/VRAM/driver, Vulkan capabilities, CPU cores/threads,
system RAM, Proton/Wine runtime, and existing shader caches, then builds a
validated Wave 14+ Vulkan environment with one-click presets and quick tuning.
"""

from __future__ import annotations

import argparse
import dataclasses
import glob
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import termios
import time
import tty
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


LAUNCHER_VERSION = "1.1.0"

PRESET_ORDER = ("auto", "ultra", "balanced", "native", "performance")

PRESET_META: Dict[str, Dict[str, str]] = {
    "auto": {
        "label": "Auto (Hardware)",
        "short": "Recomendado segun tu GPU/CPU/RAM detectados",
        "desc": "Ajusta VRAM, hilos, RT y MVFG automaticamente a tu hardware.",
    },
    "ultra": {
        "label": "Ultra (RT + MVFG 3x)",
        "short": "Maxima fluidez 3x + Ray Tracing nativo (ideal >= 12 GiB RTX)",
        "desc": "RT nativo HW + MVFG 3x (56-60 FPS en RTX 4070 Ti), nitidez 0.35.",
    },
    "balanced": {
        "label": "Equilibrado (RT + MVFG 2x)",
        "short": "Calidad + fluidez 2x equilibrada (ideal 8-12 GiB RTX)",
        "desc": "RT nativo HW + MVFG 2x, presupuestos seguros y baja latencia.",
    },
    "native": {
        "label": "Nativo (RT sin FrameGen)",
        "short": "Frames 100% reales sin interpolacion (minima latencia)",
        "desc": "RT nativo HW con MVFG desactivado (1x) para depuracion o input puro.",
    },
    "performance": {
        "label": "Rendimiento (8 GiB / Seguro)",
        "short": "Sin RT + VRAM conservadora + 900p + MVFG 2x",
        "desc": "Libera >=512 MiB de VRAM desactivando BVH/RT; ideal para 6-8 GiB.",
    },
}

RESOLUTIONS = ("1280x720", "1600x900", "1920x1080", "2560x1440", "3840x2160")
MVFG_CHOICES = (1, 2, 3, 4)
SHARPEN_CHOICES = ("0.00", "0.25", "0.35", "0.50")

# Keys from F1 menu settings file that should never override structural paths/backend.
PROTECTED_MENU_KEYS = frozenset(
    {
        "VICTORY_BACKEND",
        "VICTORY_VK_BYPASS_D3D12",
        "VICTORY_HOME",
        "VICTORY_GAME_DIR",
        "VICTORY_CACHE_DIR",
        "VICTORY_DATA_DIR",
        "VICTORY_VK_CACHE_DIR",
        "VICTORY_NVIDIA_WORK",
        "VICTORY_LOG",
    }
)

DEFAULT_LOG_FILTER = (
    "warn,"
    "victory_gpu::host=info,"
    "victory_gpu::vulkan_bridge=info,"
    "victory_gpu::texback=info,"
    "victory_gpu::vk_mvfg=info,"
    "victory_gpu::vk_hud=info,"
    "victory_gpu::frame_times=info,"
    "victory_gpu::pipeline::library=info,"
    "victory_gpu::port=info,"
    "victory_gpu::port_cbv=info,"
    "victory_gpu::inplace=info,"
    "victory_gpu::heap_hooks=info,"
    "victory_gpu::stream_pace=info,"
    "victory_hle::modules::lifecycle=info,"
    "victory_hle::modules::bink=info,"
    "victory_hle::spatial_fallback=info"
)


@dataclass
class HardwareInfo:
    gpu_vendor: str = "unknown"  # nvidia | amd | intel | unknown
    gpu_name: str = "Unknown GPU"
    vram_mib: int = 8192
    vram_tier: str = "8 GiB"
    driver_version: str = ""
    compute_cap: Optional[float] = None
    vulkan_api: str = ""
    supports_ofa_mvfg: bool = False
    supports_hw_rt: bool = False
    cpu_model: str = "Unknown CPU"
    cpu_cores: int = 4
    cpu_threads: int = 8
    ram_gib: int = 16
    display_res: str = "1920x1080"
    has_gamemode: bool = False
    has_systemd_run: bool = False
    has_zenity: bool = False
    is_awesome_wm: bool = False


@dataclass
class LaunchPaths:
    base_dir: Path
    profile_dir: Path
    work_dir: Path
    cache_dir: Path
    vk_cache_dir: Path
    data_dir: Path
    prefix_dir: Path
    log_file: Path
    menu_settings_file: Path
    launcher_config_file: Path
    victory_exe: Optional[Path] = None
    title_exe: Optional[Path] = None
    proton_dir: Optional[Path] = None
    steam_root: Optional[Path] = None
    steam_runtime: Optional[Path] = None
    runner: str = "wine"  # wine | steam-runtime
    spv_cache_files: int = 0
    spv_cache_mb: float = 0.0


@dataclass
class UserConfig:
    preset: str = "auto"
    mvfg: Optional[int] = None
    resolution: Optional[str] = None
    fullscreen: Optional[bool] = None
    rt_enabled: Optional[bool] = None
    fps_hud: Optional[bool] = None
    prewarm: Optional[bool] = None
    sharpen: Optional[str] = None
    gamemode: Optional[bool] = None
    console: str = "series-s"
    runner: str = "auto"  # auto | wine | steam-runtime
    title_exe: Optional[str] = None
    victory_exe: Optional[str] = None
    proton_dir: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "UserConfig":
        cfg = cls()
        if not isinstance(data, dict):
            return cfg
        if data.get("preset") in PRESET_ORDER:
            cfg.preset = str(data["preset"])
        if data.get("mvfg") in MVFG_CHOICES:
            cfg.mvfg = int(data["mvfg"])
        res = data.get("resolution")
        if isinstance(res, str) and re.fullmatch(r"[1-9]\d{2,4}x[1-9]\d{2,4}", res):
            cfg.resolution = res
        for bool_field in ("fullscreen", "rt_enabled", "fps_hud", "prewarm", "gamemode"):
            val = data.get(bool_field)
            if isinstance(val, bool):
                setattr(cfg, bool_field, val)
        sharpen = data.get("sharpen")
        if isinstance(sharpen, (str, int, float)):
            try:
                fval = float(sharpen)
                if 0.0 <= fval <= 1.0:
                    cfg.sharpen = f"{fval:.2f}"
            except ValueError:
                pass
        if isinstance(data.get("console"), str) and data["console"].strip():
            cfg.console = data["console"].strip()
        if data.get("runner") in ("auto", "wine", "steam-runtime"):
            cfg.runner = str(data["runner"])
        for path_field in ("title_exe", "victory_exe", "proton_dir"):
            val = data.get(path_field)
            if isinstance(val, str) and val.strip():
                setattr(cfg, path_field, val.strip())
        return cfg


@dataclass
class ResolvedProfile:
    preset_id: str
    effective_preset: str
    vram_tier: str
    mvfg: int
    mvfg_min_fps: int
    resolution: str
    fullscreen: bool
    rt_enabled: bool
    fps_hud: bool
    prewarm: bool
    sharpen: str
    gamemode: bool
    console: str
    vram_budget_mb: int
    stream_budget_mb: int
    max_tex_mb: int
    vram_slab_mb: int
    rt_pool_mb: int
    max_mem_mb: int
    thin_threads: int
    wide_threads: int
    view_threads: int
    pipeline_workers: int
    rec_async: int
    dstorage_workers: Optional[int]
    memory_scope_uncapped: bool
    memory_high_gb: int
    memory_max_gb: int
    notes: List[str] = field(default_factory=list)


def _run_capture(cmd: Sequence[str], timeout: float = 3.0) -> Tuple[int, str]:
    try:
        proc = subprocess.run(
            list(cmd),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=timeout,
            check=False,
        )
        return proc.returncode, proc.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return 1, ""


def classify_vram_tier(vram_mib: int) -> str:
    if vram_mib >= 22000:
        return "24+ GiB"
    if vram_mib >= 15000:
        return "16 GiB"
    if vram_mib >= 11000:
        return "12 GiB"
    if vram_mib >= 7000:
        return "8 GiB"
    return "6 GiB"


def parse_nvidia_smi_line(line: str) -> Optional[Tuple[str, int, str, Optional[float]]]:
    """Parse `nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv,noheader`."""
    parts = [p.strip() for p in line.strip().split(",")]
    if len(parts) < 2 or not parts[0]:
        return None
    name = parts[0]
    m_vram = re.search(r"(\d+)", parts[1])
    vram_mib = int(m_vram.group(1)) if m_vram else 8192
    driver = parts[2] if len(parts) >= 3 else ""
    cc: Optional[float] = None
    if len(parts) >= 4:
        try:
            cc = float(parts[3])
        except ValueError:
            cc = None
    return name, vram_mib, driver, cc


def _detect_drm_gpu() -> Optional[Tuple[str, str, int]]:
    vendor_map = {"0x10de": "nvidia", "0x1002": "amd", "0x8086": "intel"}
    best: Optional[Tuple[str, str, int]] = None
    for card_path in sorted(glob.glob("/sys/class/drm/card[0-9]*/device")):
        vendor_file = Path(card_path) / "vendor"
        if not vendor_file.is_file():
            continue
        raw_vendor = vendor_file.read_text(encoding="utf-8", errors="ignore").strip().lower()
        vendor = vendor_map.get(raw_vendor, "unknown")
        vram_mib = 0
        vram_file = Path(card_path) / "mem_info_vram_total"
        if vram_file.is_file():
            try:
                vram_mib = int(vram_file.read_text(encoding="utf-8").strip()) // (1024 * 1024)
            except ValueError:
                vram_mib = 0
        name = f"{vendor.upper()} GPU"
        prod_file = Path(card_path) / "product_name"
        if prod_file.is_file():
            prod = prod_file.read_text(encoding="utf-8", errors="ignore").strip()
            if prod:
                name = prod
        if best is None or vram_mib > best[2]:
            best = (vendor, name, vram_mib)
    return best


def _detect_lspci_gpu_name(vendor: str) -> Optional[str]:
    if not shutil.which("lspci"):
        return None
    rc, out = _run_capture(["lspci"], timeout=2.0)
    if rc != 0 or not out:
        return None
    hints = {
        "nvidia": ("nvidia",),
        "amd": ("amd", "ati", "radeon"),
        "intel": ("intel", "arc"),
    }.get(vendor, ())
    for line in out.splitlines():
        low = line.lower()
        if "vga" not in low and "3d controller" not in low and "display controller" not in low:
            continue
        if hints and not any(h in low for h in hints):
            continue
        if ":" in line:
            parts = line.split(":", 2)
            if len(parts) == 3:
                return parts[2].strip()
    return None


def _detect_vulkan_summary() -> Tuple[str, Optional[str], Optional[bool], Optional[bool]]:
    """Return (api_version, device_name, has_ofa, has_rt) from vulkaninfo if available."""
    if not shutil.which("vulkaninfo"):
        return "", None, None, None
    rc, out = _run_capture(["vulkaninfo", "--summary"], timeout=4.0)
    if rc != 0 or not out:
        return "", None, None, None
    api_ver = ""
    dev_name: Optional[str] = None
    cur_api = ""
    for line in out.splitlines():
        s = line.strip()
        if s.startswith("apiVersion"):
            m = re.search(r"=\s*([0-9]+\.[0-9]+\.[0-9]+)", s)
            if m:
                cur_api = m.group(1)
        elif s.startswith("deviceName"):
            m = re.search(r"=\s*(.+)$", s)
            if m:
                cand = m.group(1).strip()
                if "llvmpipe" not in cand.lower() and "lavapipe" not in cand.lower():
                    dev_name = cand
                    api_ver = cur_api
                    break
    return api_ver, dev_name, None, None


def _detect_cpu() -> Tuple[str, int, int]:
    threads = os.cpu_count() or 8
    cores = max(1, threads // 2)
    model = platform.processor() or "Unknown CPU"

    try:
        cpuinfo = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore")
        for line in cpuinfo.splitlines():
            if line.lower().startswith("model name") and ":" in line:
                model = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass

    if shutil.which("lscpu"):
        rc, out = _run_capture(["lscpu"], timeout=2.0)
        if rc == 0 and out:
            per_socket = 0
            sockets = 1
            for line in out.splitlines():
                if line.startswith("Core(s) per socket:"):
                    try:
                        per_socket = int(line.split(":", 1)[1].strip())
                    except ValueError:
                        pass
                elif line.startswith("Socket(s):"):
                    try:
                        sockets = int(line.split(":", 1)[1].strip())
                    except ValueError:
                        pass
            if per_socket > 0:
                cores = per_socket * sockets
    return model, cores, threads


def _detect_ram_gib() -> int:
    try:
        meminfo = Path("/proc/meminfo").read_text(encoding="utf-8", errors="ignore")
        for line in meminfo.splitlines():
            if line.startswith("MemTotal:"):
                kb = int(line.split()[1])
                mib = kb // 1024
                return max(4, (mib + 512) // 1024)
    except (OSError, ValueError, IndexError):
        pass
    return 16


def _detect_display_resolution() -> str:
    if os.environ.get("DISPLAY") and shutil.which("xrandr"):
        rc, out = _run_capture(["xrandr", "--current"], timeout=2.0)
        if rc == 0 and out:
            m = re.search(r"(\d{3,4}x\d{3,4})\s+\d+\.\d+\*", out)
            if m:
                return m.group(1)
    return "1920x1080"


def _detect_awesome_wm() -> bool:
    if not os.environ.get("DISPLAY") or not shutil.which("wmctrl"):
        return False
    rc, out = _run_capture(["wmctrl", "-m"], timeout=1.5)
    return rc == 0 and any(line.strip() == "Name: awesome" for line in out.splitlines())


def detect_hardware() -> HardwareInfo:
    hw = HardwareInfo()
    hw.cpu_model, hw.cpu_cores, hw.cpu_threads = _detect_cpu()
    hw.ram_gib = _detect_ram_gib()
    hw.display_res = _detect_display_resolution()
    hw.has_gamemode = shutil.which("gamemoderun") is not None
    hw.has_systemd_run = shutil.which("systemd-run") is not None
    hw.has_zenity = shutil.which("zenity") is not None
    hw.is_awesome_wm = _detect_awesome_wm()

    vk_api, vk_dev, _, _ = _detect_vulkan_summary()
    hw.vulkan_api = vk_api

    if shutil.which("nvidia-smi"):
        rc, out = _run_capture(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version,compute_cap",
                "--format=csv,noheader",
            ],
            timeout=3.0,
        )
        if rc == 0 and out:
            parsed = parse_nvidia_smi_line(out.splitlines()[0])
            if parsed:
                name, vram_mib, driver, cc = parsed
                hw.gpu_vendor = "nvidia"
                hw.gpu_name = name
                hw.vram_mib = vram_mib
                hw.driver_version = driver
                hw.compute_cap = cc
                # NVIDIA Turing (7.5) / Ampere (8.x) / Ada (8.9) / Blackwell (12.0+) expose OFA & HW RT on RTX.
                hw.supports_ofa_mvfg = (cc is not None and cc >= 7.5) or ("RTX" in name.upper())
                hw.supports_hw_rt = "RTX" in name.upper() or (cc is not None and cc >= 7.5)

    if hw.gpu_vendor == "unknown":
        drm = _detect_drm_gpu()
        if drm:
            vendor, name, vram_mib = drm
            hw.gpu_vendor = vendor
            lspci_name = _detect_lspci_gpu_name(vendor)
            hw.gpu_name = vk_dev or lspci_name or name
            if vram_mib > 0:
                hw.vram_mib = vram_mib
            if vendor == "amd":
                # RDNA2/3/4 (RX 6000/7000/9000) support VK_KHR_ray_tracing_pipeline.
                hw.supports_hw_rt = bool(re.search(r"RX\s*[6789]\d{3}|RDNA", hw.gpu_name, re.I))
            elif vendor == "intel":
                hw.supports_hw_rt = "ARC" in hw.gpu_name.upper()
        elif vk_dev:
            hw.gpu_name = vk_dev

    hw.vram_tier = classify_vram_tier(hw.vram_mib)
    return hw


def _vram_budgets_for_tier(vram_mib: int) -> Tuple[int, int, int, int, int, int]:
    """Return (vram_budget, stream_budget, max_tex, slab, rt_pool, max_mem) in MiB."""
    if vram_mib >= 22000:
        return (20000, 3072, 8192, 4096, 1536, 16384)
    if vram_mib >= 15000:
        return (14000, 2730, 6144, 3072, 1024, 12288)
    if vram_mib >= 11000:
        return (10000, 2730, 4096, 2048, 768, 10240)
    if vram_mib >= 7000:
        return (6400, 2048, 2560, 1280, 512, 8192)
    return (4800, 1536, 1792, 1024, 0, 6144)


def resolve_profile(
    hw: HardwareInfo,
    cfg: UserConfig,
    menu_settings: Optional[Dict[str, str]] = None,
    env: Optional[Dict[str, str]] = None,
) -> ResolvedProfile:
    """Resolve hardware budgets + preset + F1 menu + user overrides + explicit env vars."""
    menu_settings = menu_settings or {}
    env = env or {}
    notes: List[str] = []

    preset = cfg.preset if cfg.preset in PRESET_ORDER else "auto"
    vram_budget, stream_budget, max_tex, slab, rt_pool, max_mem = _vram_budgets_for_tier(hw.vram_mib)

    # CPU & RAM tuning (Wave 13/14 verified thresholds).
    thin_threads = 4
    wide_threads = 4
    view_threads = 3
    pipeline_workers = 3
    rec_async = 1 if (hw.cpu_cores >= 8 and hw.cpu_threads >= 16) else 0
    # 32 GiB physical DIMMs typically report 30-31 GiB usable in /proc/meminfo.
    dstorage_workers: Optional[int] = (
        10 if (hw.cpu_cores >= 8 and hw.cpu_threads >= 16 and hw.ram_gib >= 29) else None
    )
    if hw.cpu_threads <= 8:
        thin_threads = 3
        wide_threads = 3
        view_threads = 2

    memory_scope_uncapped = hw.ram_gib >= 46
    if hw.ram_gib >= 29:
        mem_high, mem_max = 26, 28
    elif hw.ram_gib >= 22:
        mem_high, mem_max = 20, 22
    else:
        mem_high, mem_max = max(10, hw.ram_gib - 4), max(12, hw.ram_gib - 2)

    # Preset base settings.
    effective_preset = preset
    if preset == "auto":
        if hw.vram_mib >= 11000 and hw.supports_ofa_mvfg:
            effective_preset = "ultra"
            mvfg = 3
            mvfg_min_fps = 14
            rt_enabled = True
            resolution = "1920x1080"
        elif hw.vram_mib >= 7000 and hw.supports_ofa_mvfg:
            effective_preset = "balanced"
            mvfg = 2
            mvfg_min_fps = 11
            rt_enabled = True
            resolution = "1920x1080"
        elif hw.vram_mib >= 7000:
            effective_preset = "native"
            mvfg = 1
            mvfg_min_fps = 11
            rt_enabled = hw.supports_hw_rt
            resolution = "1920x1080"
        else:
            effective_preset = "performance"
            mvfg = 2 if hw.supports_ofa_mvfg else 1
            mvfg_min_fps = 10
            rt_enabled = False
            resolution = "1600x900"
    elif preset == "ultra":
        mvfg = 3 if hw.supports_ofa_mvfg else 1
        mvfg_min_fps = 14 if hw.vram_mib >= 11000 else 11
        rt_enabled = True
        resolution = "1920x1080"
        if not hw.supports_ofa_mvfg:
            notes.append("MVFG 3x requiere NVIDIA Optical Flow (VK_NV_optical_flow); usando 1x.")
        elif hw.vram_mib < 11000:
            notes.append("Aviso: Ultra (MVFG 3x) en GPU de 8 GiB puede acercarse al limite de VRAM.")
    elif preset == "balanced":
        mvfg = 2 if hw.supports_ofa_mvfg else 1
        mvfg_min_fps = 11
        rt_enabled = True
        resolution = "1920x1080"
        if not hw.supports_ofa_mvfg:
            notes.append("MVFG 2x requiere NVIDIA Optical Flow; usando 1x.")
    elif preset == "native":
        mvfg = 1
        mvfg_min_fps = 11
        rt_enabled = True
        resolution = "1920x1080"
    else:  # performance
        mvfg = 2 if hw.supports_ofa_mvfg else 1
        mvfg_min_fps = 10
        rt_enabled = False
        resolution = "1600x900"
        vram_budget = min(vram_budget, 5600)
        max_tex = min(max_tex, 2048)
        slab = min(slab, 1024)
        rt_pool = 0

    fullscreen = True
    fps_hud = True
    prewarm = True
    sharpen = "0.35"
    gamemode = hw.has_gamemode

    # Apply F1 menu saved file ONLY for keys not overridden by UserConfig or CLI env.
    if menu_settings:
        if "VICTORY_VK_FRAMEGEN" in menu_settings:
            try:
                v = int(menu_settings["VICTORY_VK_FRAMEGEN"])
                if v in MVFG_CHOICES:
                    mvfg = v
            except ValueError:
                pass
        if "VICTORY_RESOLUTION" in menu_settings and re.fullmatch(
            r"[1-9]\d{2,4}x[1-9]\d{2,4}", menu_settings["VICTORY_RESOLUTION"]
        ):
            resolution = menu_settings["VICTORY_RESOLUTION"]
        if "VICTORY_FULLSCREEN" in menu_settings:
            fullscreen = menu_settings["VICTORY_FULLSCREEN"] != "0"
        if "VICTORY_BVH_NO_HIT" in menu_settings:
            rt_enabled = menu_settings["VICTORY_BVH_NO_HIT"] == "0"
        if "VICTORY_FPS_LINE" in menu_settings:
            fps_hud = menu_settings["VICTORY_FPS_LINE"] != "0"
        if "VICTORY_VK_SHARPEN" in menu_settings:
            sharpen = menu_settings["VICTORY_VK_SHARPEN"]

    # Apply explicit user launcher overrides.
    if cfg.mvfg is not None:
        mvfg = cfg.mvfg
    if cfg.resolution is not None:
        resolution = cfg.resolution
    if cfg.fullscreen is not None:
        fullscreen = cfg.fullscreen
    if cfg.rt_enabled is not None:
        rt_enabled = cfg.rt_enabled
    if cfg.fps_hud is not None:
        fps_hud = cfg.fps_hud
    if cfg.prewarm is not None:
        prewarm = cfg.prewarm
    if cfg.sharpen is not None:
        sharpen = cfg.sharpen
    if cfg.gamemode is not None:
        gamemode = cfg.gamemode

    # Explicit environment overrides win over everything.
    if "VICTORY_VK_FRAMEGEN" in env:
        try:
            mvfg = int(env["VICTORY_VK_FRAMEGEN"])
        except ValueError:
            pass
    if "VICTORY_VK_MVFG_MIN_FPS" in env:
        try:
            mvfg_min_fps = int(env["VICTORY_VK_MVFG_MIN_FPS"])
        except ValueError:
            pass
    if "VICTORY_RESOLUTION" in env and env["VICTORY_RESOLUTION"]:
        resolution = env["VICTORY_RESOLUTION"]
    if "VICTORY_FULLSCREEN" in env:
        fullscreen = env["VICTORY_FULLSCREEN"] != "0"
    if "VICTORY_BVH_NO_HIT" in env:
        rt_enabled = env["VICTORY_BVH_NO_HIT"] == "0"
    if "VICTORY_FPS_LINE" in env:
        fps_hud = env["VICTORY_FPS_LINE"] != "0"
    if "VICTORY_VK_PREWARM" in env:
        prewarm = env["VICTORY_VK_PREWARM"] != "0"
    if "VICTORY_VK_SHARPEN" in env:
        sharpen = env["VICTORY_VK_SHARPEN"]

    if not rt_enabled:
        rt_pool = 0
    elif rt_pool == 0:
        rt_pool = 512

    return ResolvedProfile(
        preset_id=preset,
        effective_preset=effective_preset,
        vram_tier=hw.vram_tier,
        mvfg=mvfg,
        mvfg_min_fps=mvfg_min_fps,
        resolution=resolution,
        fullscreen=fullscreen,
        rt_enabled=rt_enabled,
        fps_hud=fps_hud,
        prewarm=prewarm,
        sharpen=sharpen,
        gamemode=gamemode,
        console=cfg.console,
        vram_budget_mb=vram_budget,
        stream_budget_mb=stream_budget,
        max_tex_mb=max_tex,
        vram_slab_mb=slab,
        rt_pool_mb=rt_pool,
        max_mem_mb=max_mem,
        thin_threads=thin_threads,
        wide_threads=wide_threads,
        view_threads=view_threads,
        pipeline_workers=pipeline_workers,
        rec_async=rec_async,
        dstorage_workers=dstorage_workers,
        memory_scope_uncapped=memory_scope_uncapped,
        memory_high_gb=mem_high,
        memory_max_gb=mem_max,
        notes=notes,
    )


def read_menu_settings(path: Path) -> Dict[str, str]:
    result: Dict[str, str] = {}
    if not path.is_file():
        return result
    try:
        for raw_line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip()
            if not k or not v or k in PROTECTED_MENU_KEYS:
                continue
            if re.fullmatch(r"VICTORY_[A-Z0-9_]+", k):
                result[k] = v
    except OSError:
        pass
    return result


def load_user_config(path: Path) -> UserConfig:
    if not path.is_file():
        return UserConfig()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return UserConfig.from_dict(data)
    except (OSError, json.JSONDecodeError):
        return UserConfig()


def save_user_config(path: Path, cfg: UserConfig) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(cfg.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def to_wine_path(path: Path) -> str:
    resolved = str(path.resolve())
    return "Z:" + resolved.replace("/", "\\")


def _sort_version_key(name: str) -> Tuple[int, ...]:
    nums = [int(n) for n in re.findall(r"\d+", name)]
    return tuple(nums) if nums else (0,)


def find_steam_root() -> Optional[Path]:
    env_root = os.environ.get("STEAM_COMPAT_CLIENT_INSTALL_PATH")
    candidates = []
    if env_root:
        candidates.append(Path(env_root))
    home = Path.home()
    candidates.extend(
        [
            home / ".local/share/Steam",
            home / ".steam/steam",
            home / ".steam/root",
        ]
    )
    for c in candidates:
        if c.is_dir():
            return c
    return None


def find_proton_dir(profile_dir: Path, override: Optional[str] = None) -> Optional[Path]:
    for cand_str in (
        override,
        os.environ.get("PROTON_DIR"),
        os.environ.get("VICTORY_PROTON_DIR"),
    ):
        if cand_str:
            p = Path(cand_str).expanduser()
            if (p / "files/bin/wine").is_file() or (p / "proton").is_file():
                return p

    local_proton = profile_dir / "Proton-VIctory"
    if (local_proton / "files/bin/wine").is_file() or (local_proton / "proton").is_file():
        return local_proton

    home = Path.home()
    compat_dirs = [
        home / ".steam/root/compatibilitytools.d",
        home / ".local/share/Steam/compatibilitytools.d",
    ]
    ge_candidates: List[Path] = []
    other_candidates: List[Path] = []
    seen: set[Path] = set()
    for d in compat_dirs:
        if not d.is_dir():
            continue
        for entry in d.iterdir():
            if not entry.is_dir():
                continue
            real = entry.resolve()
            if real in seen:
                continue
            seen.add(real)
            if not ((entry / "files/bin/wine").is_file() or (entry / "proton").is_file()):
                continue
            if "ge-proton" in entry.name.lower():
                ge_candidates.append(entry)
            else:
                other_candidates.append(entry)

    if ge_candidates:
        ge_candidates.sort(key=lambda p: _sort_version_key(p.name), reverse=True)
        return ge_candidates[0]

    common_dirs = [
        home / ".steam/steam/steamapps/common",
        home / ".local/share/Steam/steamapps/common",
    ]
    for common in common_dirs:
        if not common.is_dir():
            continue
        for preferred in ("Proton 11.0", "Proton - Experimental", "Proton 10.0", "Proton 9.0"):
            p = common / preferred
            if (p / "files/bin/wine").is_file() or (p / "proton").is_file():
                return p

    if other_candidates:
        return other_candidates[0]
    return None


def find_victory_exe(
    base_dir: Path, profile_dir: Path, repo_root: Optional[Path], override: Optional[str] = None
) -> Optional[Path]:
    candidates: List[Path] = []
    for cand_str in (override, os.environ.get("VICTORY_EXE"), os.environ.get("VICTORY_BROADSIDE_EXE")):
        if cand_str and not cand_str.upper().startswith("Z:"):
            candidates.append(Path(cand_str).expanduser())

    candidates.extend(
        [
            profile_dir / "bin-broadside-vulkan/victory.exe",
            base_dir / "rtx-profile/bin-broadside-vulkan/victory.exe",
            base_dir / "Launcher/rtx-profile/bin-broadside-vulkan/victory.exe",
            base_dir / "victory.exe",
        ]
    )
    if repo_root:
        candidates.extend(
            [
                repo_root / "target/x86_64-pc-windows-msvc/release/victory.exe",
                repo_root / "target/x86_64-pc-windows-gnu/release/victory.exe",
                repo_root / "target/release/victory.exe",
            ]
        )
    for c in candidates:
        if c.is_file():
            return c.resolve()
    return None


def find_title_exe(base_dir: Path, override: Optional[str] = None) -> Optional[Path]:
    for cand_str in (override, os.environ.get("VICTORY_TITLE_EXE")):
        if cand_str:
            p = Path(cand_str).expanduser()
            if p.is_file():
                return p.resolve()

    search_dirs: List[Path] = []
    if os.environ.get("VICTORY_GAME_DIR_LINUX"):
        search_dirs.append(Path(os.environ["VICTORY_GAME_DIR_LINUX"]).expanduser())
    search_dirs.extend(
        [
            base_dir / "Game",
            base_dir.parent / "Game",
            base_dir,
        ]
    )

    skip_prefixes = ("victory", "crash", "unins", "setup", "redist", "dxsetup", "vc_redist")
    candidates: List[Tuple[int, int, Path]] = []
    seen: set[Path] = set()
    for d in search_dirs:
        if not d.is_dir():
            continue
        for entry in d.iterdir():
            if not entry.is_file() or entry.suffix.lower() != ".exe":
                continue
            low = entry.name.lower()
            if any(low.startswith(pref) for pref in skip_prefixes):
                continue
            real = entry.resolve()
            if real in seen:
                continue
            seen.add(real)
            try:
                size = real.stat().st_size
            except OSError:
                continue
            if size < 1 * 1024 * 1024:
                continue
            priority = 2 if "master" in low else 1
            candidates.append((priority, size, real))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return candidates[0][2]


def _measure_spv_cache(vk_cache_dir: Path) -> Tuple[int, float]:
    if not vk_cache_dir.is_dir():
        return 0, 0.0
    count = 0
    total_bytes = 0
    try:
        with os.scandir(vk_cache_dir) as it:
            for entry in it:
                if entry.is_file():
                    count += 1
                    try:
                        total_bytes += entry.stat().st_size
                    except OSError:
                        pass
    except OSError:
        return 0, 0.0
    return count, round(total_bytes / (1024 * 1024), 1)


def discover_paths(
    base_dir: Path,
    repo_root: Optional[Path] = None,
    cfg: Optional[UserConfig] = None,
    work_dir_override: Optional[str] = None,
) -> LaunchPaths:
    cfg = cfg or UserConfig()
    base = base_dir.resolve()

    # Locate rtx-profile directory cleanly for both Launcher/ and root/ layouts.
    if (base / "rtx-profile").is_dir():
        profile_dir = base / "rtx-profile"
        root_dir = base.parent if base.name == "Launcher" else base
    elif (base / "Launcher/rtx-profile").is_dir():
        profile_dir = base / "Launcher/rtx-profile"
        root_dir = base
    else:
        profile_dir = base / "rtx-profile"
        root_dir = base

    # Work directory discovery: preserve existing vk-spv-cache layout on both PCs!
    if work_dir_override:
        work_dir = Path(work_dir_override).expanduser().resolve()
    elif os.environ.get("VICTORY_BROADSIDE_WORK"):
        work_dir = Path(os.environ["VICTORY_BROADSIDE_WORK"]).expanduser().resolve()
    elif (profile_dir / "broadside-rt/vk-spv-cache").is_dir() or (profile_dir / "broadside-rt").is_dir():
        work_dir = profile_dir / "broadside-rt"
    else:
        work_dir = profile_dir

    vk_cache_dir = work_dir / "vk-spv-cache"
    cache_dir = work_dir / "cache"

    if os.environ.get("VICTORY_DATA_DIR_LINUX"):
        data_dir = Path(os.environ["VICTORY_DATA_DIR_LINUX"]).expanduser()
    elif (profile_dir / "nvidia/data").is_dir() and work_dir == profile_dir / "broadside-rt":
        data_dir = profile_dir / "nvidia/data"
    elif (work_dir / "data").is_dir():
        data_dir = work_dir / "data"
    elif (profile_dir / "data").is_dir():
        data_dir = profile_dir / "data"
    else:
        data_dir = work_dir / "data"

    if os.environ.get("STEAM_COMPAT_DATA_PATH"):
        prefix_dir = Path(os.environ["STEAM_COMPAT_DATA_PATH"]).expanduser()
    elif (profile_dir / "compatdata").exists():
        prefix_dir = profile_dir / "compatdata"
    elif (root_dir / "proton-prefix").is_dir():
        prefix_dir = root_dir / "proton-prefix"
    else:
        prefix_dir = root_dir / "proton-prefix"

    log_file = work_dir / "ultima-partida-vk-native.log"
    menu_settings_file = work_dir / "victory-vk-settings.txt"
    launcher_config_file = work_dir / "victory-launcher.json"

    steam_root = find_steam_root()
    steam_runtime: Optional[Path] = None
    if steam_root:
        cand_rt = steam_root / "steamapps/common/SteamLinuxRuntime_4/_v2-entry-point"
        if cand_rt.is_file():
            steam_runtime = cand_rt

    proton_dir = find_proton_dir(profile_dir, cfg.proton_dir)
    victory_exe = find_victory_exe(base, profile_dir, repo_root, cfg.victory_exe)
    title_exe = find_title_exe(base, cfg.title_exe)

    # Choose runner automatically:
    # - Prefer direct Proton wine (`files/bin/wine`) for instant boot, zero container locale lag,
    #   and clean VK_NV_optical_flow + gamemode pass-through.
    # - Fall back to steam-runtime only if explicitly requested or if `files/bin/wine` is absent.
    if cfg.runner in ("wine", "steam-runtime"):
        runner = cfg.runner
    elif proton_dir is not None and (proton_dir / "files/bin/wine").is_file():
        runner = "wine"
    elif proton_dir is not None and steam_runtime is not None and (proton_dir / "proton").is_file():
        runner = "steam-runtime"
    else:
        runner = "wine"

    spv_count, spv_mb = _measure_spv_cache(vk_cache_dir)

    return LaunchPaths(
        base_dir=base,
        profile_dir=profile_dir,
        work_dir=work_dir,
        cache_dir=cache_dir,
        vk_cache_dir=vk_cache_dir,
        data_dir=data_dir,
        prefix_dir=prefix_dir,
        log_file=log_file,
        menu_settings_file=menu_settings_file,
        launcher_config_file=launcher_config_file,
        victory_exe=victory_exe,
        title_exe=title_exe,
        proton_dir=proton_dir,
        steam_root=steam_root,
        steam_runtime=steam_runtime,
        runner=runner,
        spv_cache_files=spv_count,
        spv_cache_mb=spv_mb,
    )


def build_launch_env(
    hw: HardwareInfo,
    paths: LaunchPaths,
    prof: ResolvedProfile,
    base_env: Optional[Dict[str, str]] = None,
) -> Dict[str, str]:
    """Construct complete Wave 14+ native Vulkan launch environment."""
    env = dict(base_env if base_env is not None else os.environ)

    # Wine / Proton runtime environment
    pfx_dir = paths.prefix_dir / "pfx" if (paths.prefix_dir / "pfx").is_dir() else paths.prefix_dir
    env["WINEPREFIX"] = str(pfx_dir)
    env.setdefault("WINEDEBUG", "-all")
    env.setdefault("WINEDLLOVERRIDES", "d3dcompiler_47=n;d3d12,d3d12core,dxgi=n,b")
    env.setdefault("WINEESYNC", "1")
    env.setdefault("WINEFSYNC", "1")
    env.setdefault("VKD3D_CONFIG", "no_descriptor_heap,pipeline_library_app_cache")
    env.setdefault("VKD3D_DISABLE_EXTENSIONS", "VK_NV_raw_access_chains")

    if paths.steam_root:
        env.setdefault("STEAM_COMPAT_CLIENT_INSTALL_PATH", str(paths.steam_root))
    env["STEAM_COMPAT_DATA_PATH"] = str(paths.prefix_dir)
    env.setdefault("STEAM_COMPAT_INSTALL_PATH", str(paths.base_dir))
    env.setdefault("SteamAppId", env.get("VICTORY_STEAM_APPID", "4236658154"))

    bwrap = paths.profile_dir / "bwrap-sin-red.sh"
    if paths.runner == "steam-runtime" and bwrap.is_file():
        env.setdefault("PRESSURE_VESSEL_BWRAP", str(bwrap))

    # Reuse read-only NVIDIA GLCache (Steam + Fossilize) when present.
    game_nvidia = paths.profile_dir / "cache-linux-v3/nvidia"
    if hw.gpu_vendor == "nvidia" and game_nvidia.is_dir():
        gl_parts: List[str] = []
        for toc in sorted(game_nvidia.glob("GLCache/*/*/victory_*.toc")):
            bin_file = toc.with_suffix(".bin")
            if toc.stat().st_size > 0 and bin_file.is_file() and bin_file.stat().st_size > 0:
                part = toc.stem
                if part not in gl_parts:
                    gl_parts.append(part)
        if gl_parts:
            existing = env.get("__GL_SHADER_DISK_CACHE_READ_ONLY_APP_NAME", "")
            for p_name in existing.split(";"):
                if p_name and p_name not in gl_parts:
                    gl_parts.insert(0, p_name)
            env.setdefault("__GL_SHADER_DISK_CACHE_PATH", str(game_nvidia))
            env["__GL_SHADER_DISK_CACHE_READ_ONLY_APP_NAME"] = ";".join(gl_parts)
            env.setdefault("__GL_SHADER_DISK_CACHE_APP_NAME", "victory_broadside")
            env.setdefault("__GL_SHADER_DISK_CACHE_SIZE", "4294967296")

    # Core Wave 7-14 validated host/memory/streaming tuning (never clobber explicit caller overrides).
    core_defaults: Dict[str, str] = {
        "VICTORY_THIN": "1",
        "VICTORY_JOIN_PARTS": "32",
        "VICTORY_RELAY": "2",
        "VICTORY_RELAY_COPY": "1",
        "VICTORY_WIDE_BACK": "1",
        "VICTORY_WIDE_CHUNK": "32",
        "VICTORY_CARD_REHASH_RUNS": "1",
        "VICTORY_JOIN_COPIES": "1",
        "VICTORY_CARD_STEPS": "2",
        "VICTORY_CARD_AWAKE": "1",
        "VICTORY_PLACED_FILLS": "1",
        "VICTORY_SCRATCH_WB": "1",
        "VICTORY_SUBMIT_PRIORITY": "2",
        "VICTORY_HELPER_PRIORITY": "1",
        "VICTORY_CARD_BUFFERS_MIN_KB": "64",
        "VICTORY_INDIRECT_WINDOW": "1",
        "VICTORY_INDIRECT_BATCH": "2",
        "VICTORY_UPLOAD_AHEAD": "1",
        "VICTORY_SHOW_AFTER": "1",
        "VICTORY_MAP_THREADS": "1",
        "VICTORY_MAP_RUNS": "1",
        "VICTORY_RANGE_LOCK": "1",
        "VICTORY_HEAP": "mi",
        "VICTORY_TEXSPK_PASS_MS": "40",
        "VICTORY_PASSES_HOT": "1",
        "VICTORY_GPU_DETILE": "0",
        "VICTORY_WC_NO_BACK": "1",
        "VICTORY_WC_NO_BACK_MIN_KB": "1024",
        "VICTORY_SOFT_VIEWS": "copies",
        "VICTORY_TEXTURE_POOL": "1",
        "VICTORY_RIPE_BLOCKS": "0",
        "VICTORY_TEXTURE_NO_WAIT": "1",
        "VICTORY_TEXTURE_CATCHUP": "1",
        "VICTORY_TEXTURE_STAGE_MS": "40",
        "VICTORY_LEVELS_ON_DEMAND": "0",
        "VICTORY_PRELUDE_UPLOADS": "1",
        "VICTORY_SHOW_NEW_LATER": "1",
        "VICTORY_POOL_SMALL": "1",
        "VICTORY_TABLED_REREAD": "1",
        "VICTORY_QUEUE_HOST_TEXTURES": "0",
        "VICTORY_HEAP_SYNC_FIRST": "1",
        "VICTORY_SYNC_IN_PLACE": "1",
        "VICTORY_SPANS_QUICK": "1",
        "VICTORY_SYNC_FINE": "1",
        "VICTORY_HEAP_SYNC_AT_SUBMIT": "1",
        "VICTORY_AMBIENT": "0.8",
        "VICTORY_AMBIENT_AIR": "1.5",
        "VICTORY_AMBIENT_SPECULAR": "1",
        "VICTORY_AMBIENT_SPECULAR_ALPHA": "0",
        "VICTORY_WATER_LIGHT": "0",
        "VICTORY_EARLY_DEPTH": "1",
        "VICTORY_LEAVE_OUT": "02384a60fda6f2d0,731a39171b568298",
        "VICTORY_PIPELINE_BOOK": "1",
        "VICTORY_PIPELINE_NOW_FIRST": "1",
        "VICTORY_PIPELINE_SAMPLER_TABLE": "1",
        "VICTORY_PIPELINE_WAIT_ONCE": "1",
        "VICTORY_PIPELINE_WAIT_BACKLOG": "64",
        "VICTORY_PIPELINE_WAIT_MS": "60",
        "VICTORY_PIPELINE_PIECES": "0",
        "VICTORY_TEXTURE_LOOK_ONCE": "1",
        "VICTORY_TEXTURE_READ_AHEAD": "1",
        "VICTORY_STAGING_NO_ZERO": "1",
        "VICTORY_SEND_COPIED_FIND": "1",
        "VICTORY_FILES_BUFFERED": "1",
        "VICTORY_DSTORAGE_PRIORITY": "0",
        "VICTORY_DSTORAGE_STAGING_MB": "512",
        "VICTORY_MEMORY_FRESH": "1",
        "VICTORY_MEMORY_ARENAS_AHEAD": "1",
        "VICTORY_MEMORY_QUIET": "1",
        "VICTORY_MEMORY_LAND_SENT": "1",
        "VICTORY_MEMORY_ASK_RUNS": "1",
        "VICTORY_MEMORY_LEAN": "1",
        "VICTORY_MEMORY_DIRTY": "1",
        "VICTORY_KEEP_GUARD_LOCK": "1",
        "VICTORY_GUARD_LATER": "1",
        "VICTORY_GUARD_HOT": "12",
        "VICTORY_FAULT_UNLOCKED": "1",
        "VICTORY_MEMORY_BUFFER_FAULTS": "1",
        "VICTORY_MEMORY_FAULT_PAGES": "40000",
        "VICTORY_REFRESH_PROBE_US": "300",
        "VICTORY_DECLARE_ACROSS_LISTS": "1",
        "VICTORY_REFRESH_PROBE_TEXTURES": "1",
        "VICTORY_REFRESH_SPLIT": "1",
        "VICTORY_WAIT_SPLIT": "1",
        "VICTORY_REFRESH_SET": "1",
        "VICTORY_TITLE_WRITE_RANGE": "1",
        "VICTORY_UNDER_PARTS": "1",
        "VICTORY_SEND_THREAD": "1",
        "VICTORY_SUBMIT_SPLIT": "1",
        "VICTORY_OFF_LINE": "1",
        "VICTORY_HEAP_HOOKS": "1",
        "VICTORY_STREAM_PACE": "1",
        "VICTORY_PORT_CONSTANTS": "1",
        "VICTORY_INPLACE": "1",
        "VICTORY_INPLACE_MB": "512",
        "VICTORY_ASK_HOLD_ALL": "0",
        "VICTORY_VK_PIPELINED": "1",
        "VICTORY_VK_ALLOW_RAW_MEM": "1",
        "VICTORY_VK_WIDE_CELL_MB": "4",
        "VICTORY_VK_SKIP_SW_BVH": "1",
        "VICTORY_SAMPLED_MARKS": "ps",
        "VICTORY_SHADER_REPLACE": "0",
        "VICTORY_VK_GPU_DETILE": "0",
        "VICTORY_VK_VRAM_HEAPFEED": "0",
        "VICTORY_VK_GPU_ONLY_BUF_COPY": "0",
        "VICTORY_TEXTURE_AT_CACHE": "1",
        "VICTORY_VK_HOST_IMAGE_COPY": "1",
        "VICTORY_VK_LOW_LATENCY": "1",
        "VICTORY_VK_MVFG_ASYNC_PACER": "1",
        "VICTORY_VK_SPARSE_WC_MB": "0",
        "VICTORY_MEMORY_CARD_MB": "0",
        "VICTORY_CARD_ROOM_FOR_TARGETS_MB": "512",
        "VICTORY_CARD_ROOM_FOR_TARGETS_SETTLE_MS": "20000",
        "VICTORY_TEXTURE_ROOM_PERCENT": "94" if hw.vram_mib >= 11000 else "92",
        "VICTORY_SLOT_EVICT": "1",
        "VICTORY_SLOT_EVICT_PERCENT": "94" if hw.vram_mib >= 11000 else "92",
        "VICTORY_SLOT_EVICT_LOW_PERCENT": "86" if hw.vram_mib >= 11000 else "84",
        "VICTORY_SLOT_EVICT_MB": "128",
        "VICTORY_ALLOCATOR_TRIM": "1",
        "VICTORY_ALLOCATOR_TRIM_S": "15",
        "VICTORY_BUDGET_PACK": "1",
        "VICTORY_VIEW_LIMIT": "999999",
        "VICTORY_DLSS": "0",
        "VICTORY_DLSS_RR": "0",
        "VICTORY_FRAMEGEN": "0",
        "VICTORY_FSR_FRAMEGEN": "0",
        "VICTORY_LOG": DEFAULT_LOG_FILTER,
    }
    for k, v in core_defaults.items():
        env.setdefault(k, v)

    # Structural native Vulkan backend & paths (always authoritative).
    env["VICTORY_BACKEND"] = "vulkan"
    env["VICTORY_VK_BYPASS_D3D12"] = "1"
    env["VICTORY_HOME"] = to_wine_path(paths.work_dir)
    env["VICTORY_CACHE_DIR"] = to_wine_path(paths.cache_dir)
    env["VICTORY_VK_CACHE_DIR"] = to_wine_path(paths.vk_cache_dir)
    env["VICTORY_DATA_DIR"] = to_wine_path(paths.data_dir)
    env["VICTORY_MENU_FILE"] = to_wine_path(paths.menu_settings_file)
    if paths.title_exe:
        env["VICTORY_GAME_DIR"] = to_wine_path(paths.title_exe.parent)

    # Profile-selected settings (resolved with preset + F1 + launcher + env precedence).
    env["VICTORY_RESOLUTION"] = prof.resolution
    env["VICTORY_FULLSCREEN"] = "1" if prof.fullscreen else "0"
    env["VICTORY_FPS_LINE"] = "1" if prof.fps_hud else "0"
    env["VICTORY_VK_PREWARM"] = "1" if prof.prewarm else "0"
    env["VICTORY_VK_SHARPEN"] = prof.sharpen
    env["VICTORY_VK_FRAMEGEN"] = str(prof.mvfg)
    env["VICTORY_VK_MVFG_MIN_FPS"] = str(prof.mvfg_min_fps)
    env["VICTORY_CONSOLE"] = prof.console
    env["VICTORY_MENU_CONSOLE"] = prof.console

    if prof.rt_enabled:
        env["VICTORY_BVH_NO_HIT"] = "0"
        env.setdefault("VICTORY_BVH_BUILDER", "1")
        env.setdefault("VICTORY_RT_NATIVE", "1")
        env.setdefault("VICTORY_RT_HW", "native-card")
        env["VICTORY_VK_RT_POOL_MB"] = str(prof.rt_pool_mb)
    else:
        env["VICTORY_BVH_NO_HIT"] = "1"
        env.pop("VICTORY_VK_RT_POOL_MB", None)

    env.setdefault("VICTORY_VRAM_BUDGET_MB", str(prof.vram_budget_mb))
    env.setdefault("VICTORY_STREAM_BUDGET_MB", str(prof.stream_budget_mb))
    env.setdefault("VICTORY_VK_MAX_TEX_MB", str(prof.max_tex_mb))
    env.setdefault("VICTORY_VK_VRAM_SLAB_MB", str(prof.vram_slab_mb))
    env.setdefault("VICTORY_VK_MAX_MEM_MB", str(prof.max_mem_mb))

    env.setdefault("VICTORY_THIN_THREADS", str(prof.thin_threads))
    env.setdefault("VICTORY_WIDE_THREADS", str(prof.wide_threads))
    env.setdefault("VICTORY_VIEW_THREADS", str(prof.view_threads))
    env.setdefault("VICTORY_PIPELINE_WORKERS", str(prof.pipeline_workers))
    env.setdefault("VICTORY_VK_REC_ASYNC", str(prof.rec_async))
    if prof.dstorage_workers is not None:
        env.setdefault("VICTORY_DSTORAGE_WORKERS", str(prof.dstorage_workers))
    env.setdefault("VICTORY_MEMORY_SCOPE", "1" if prof.memory_scope_uncapped else "0")

    # Warm library checkpoint interval if host-pipelines.bin >= 64 MiB.
    for lib_name in ("host-pipelines.bin", "host-pipelines.next"):
        lib_path = paths.cache_dir / "pipelines" / lib_name
        try:
            if lib_path.is_file() and lib_path.stat().st_size >= 64 * 1024 * 1024:
                env.setdefault("VICTORY_LIBRARY_SAVE_S", "600")
                break
        except OSError:
            pass

    return env


def build_commands(
    hw: HardwareInfo,
    paths: LaunchPaths,
    prof: ResolvedProfile,
    extra_args: Sequence[str] = (),
) -> Tuple[Optional[List[str]], List[str]]:
    """Build (prewarm_cmd, run_cmd) for the selected runner."""
    assert paths.victory_exe is not None
    assert paths.title_exe is not None
    assert paths.proton_dir is not None

    victory_str = str(paths.victory_exe)
    title_win = to_wine_path(paths.title_exe)

    if paths.runner == "steam-runtime" and paths.steam_runtime is not None:
        base_exec = [
            str(paths.steam_runtime),
            "--verb=waitforexitandrun",
            "--",
            str(paths.proton_dir / "proton"),
            "waitforexitandrun",
        ]
    else:
        wine_bin = paths.proton_dir / "files/bin/wine"
        if wine_bin.is_file():
            base_exec = [str(wine_bin)]
        elif (paths.proton_dir / "proton").is_file():
            base_exec = [str(paths.proton_dir / "proton"), "run"]
        else:
            base_exec = ["wine"]

    prewarm_cmd: Optional[List[str]] = None
    if prof.prewarm:
        prewarm_cmd = [*base_exec, victory_str, "vk-warm"]

    run_cmd = [
        *base_exec,
        victory_str,
        "run",
        title_win,
        "--console",
        prof.console,
        "--execute",
        *extra_args,
    ]

    if prof.gamemode and hw.has_gamemode and paths.runner != "steam-runtime":
        run_cmd = ["gamemoderun", *run_cmd]

    if shutil.which("flock"):
        lock_file = str(paths.cache_dir / ".sesion.lock")
        run_cmd = ["flock", "--nonblock", "--conflict-exit-code", "75", "--close", lock_file, *run_cmd]

    if not prof.memory_scope_uncapped and hw.has_systemd_run:
        run_cmd = [
            "systemd-run",
            "--user",
            "--scope",
            "--collect",
            "--quiet",
            f"--unit=victory-vulkan-{os.getpid()}",
            f"-p",
            f"MemoryHigh={prof.memory_high_gb}G",
            f"-p",
            f"MemoryMax={prof.memory_max_gb}G",
            "--",
            *run_cmd,
        ]

    return prewarm_cmd, run_cmd


def _color(text: str, code: str) -> str:
    if not sys.stdout.isatty() or os.environ.get("NO_COLOR"):
        return text
    return f"\033[{code}m{text}\033[0m"


def format_summary_lines(hw: HardwareInfo, paths: LaunchPaths, prof: ResolvedProfile) -> List[str]:
    rt_label = f"ON (pool {prof.rt_pool_mb} MiB)" if prof.rt_enabled else "OFF (ahorro VRAM)"
    mvfg_label = f"{prof.mvfg}x (min {prof.mvfg_min_fps} FPS)" if prof.mvfg > 1 else "OFF (1x nativo)"
    preset_label = (
        f"{prof.preset_id} -> {prof.effective_preset}"
        if prof.preset_id == "auto"
        else prof.preset_id
    )
    lines = [
        "======================================================================",
        f"  Broadside Native Vulkan Smart Launcher v{LAUNCHER_VERSION}",
        "======================================================================",
        "  Hardware detectado:",
        f"    GPU:       {hw.gpu_name} ({hw.vram_mib} MiB -> tier {hw.vram_tier})"
        + (f" | drv {hw.driver_version}" if hw.driver_version else ""),
        f"    Vulkan:    {hw.vulkan_api or 'n/a'} | OFA MVFG: {'si' if hw.supports_ofa_mvfg else 'no'} | HW RT: {'si' if hw.supports_hw_rt else 'no'}",
        f"    CPU/RAM:   {hw.cpu_cores}C/{hw.cpu_threads}T ({hw.cpu_model[:42]}) | {hw.ram_gib} GiB RAM",
        "  Rutas y Runtime:",
        f"    Proton:    {paths.proton_dir.name if paths.proton_dir else 'NO ENCONTRADO'} (runner={paths.runner})",
        f"    Runtime:   {paths.victory_exe or 'NO ENCONTRADO'}",
        f"    Binario:   {paths.title_exe or 'NO ENCONTRADO'}",
        f"    SPV Cache: {paths.vk_cache_dir} ({paths.spv_cache_files} ficheros, {paths.spv_cache_mb:.1f} MiB)",
        "  Perfil activo:",
        f"    Preset:    {preset_label} | Consola: {prof.console}",
        f"    Video:     {prof.resolution} | {'Fullscreen' if prof.fullscreen else 'Ventana'} | CAS {prof.sharpen}",
        f"    Render:    MVFG {mvfg_label} | RT {rt_label} | HUD {'ON' if prof.fps_hud else 'OFF'} | Prewarm {'ON' if prof.prewarm else 'OFF'}",
        f"    VRAM MiB:  budget={prof.vram_budget_mb} stream={prof.stream_budget_mb} max_tex={prof.max_tex_mb} slab={prof.vram_slab_mb}",
        f"    Hilos:     thin={prof.thin_threads} wide={prof.wide_threads} view={prof.view_threads} rec_async={prof.rec_async}"
        + (f" dstorage={prof.dstorage_workers}" if prof.dstorage_workers else ""),
    ]
    for note in prof.notes:
        lines.append(f"    [!] {note}")
    lines.append("======================================================================")
    return lines


@dataclass
class DepStatus:
    name: str
    category: str  # required | recommended | build
    present: bool
    detail: str
    packages: Dict[str, List[str]] = field(default_factory=dict)
    auto_action: Optional[str] = None  # pkg | ge-proton | copy-dxil-spirv | rustup-gnu | manual


@dataclass
class DependencyReport:
    distro: str
    pkg_manager: str  # apt | pacman | dnf | zypper | unknown
    items: List[DepStatus] = field(default_factory=list)
    dxil_spirv_source: Optional[str] = None

    def missing(self, categories: Sequence[str] = ("required",)) -> List[DepStatus]:
        return [d for d in self.items if not d.present and d.category in categories]

    def missing_packages(self, categories: Sequence[str] = ("required", "recommended")) -> List[str]:
        pkgs: List[str] = []
        for d in self.missing(categories):
            if d.auto_action != "pkg":
                continue
            for p in d.packages.get(self.pkg_manager, []):
                if p not in pkgs:
                    pkgs.append(p)
        return pkgs


SYSTEM_DEP_CATALOG: Tuple[Dict[str, Any], ...] = (
    {
        "name": "libvulkan",
        "category": "required",
        "packages": {
            "apt": ["libvulkan1"],
            "pacman": ["vulkan-icd-loader"],
            "dnf": ["vulkan-loader"],
            "zypper": ["libvulkan1"],
        },
        "desc": "Loader Vulkan del sistema (libvulkan.so.1)",
    },
    {
        "name": "flock",
        "category": "required",
        "binary": "flock",
        "packages": {
            "apt": ["util-linux"],
            "pacman": ["util-linux"],
            "dnf": ["util-linux"],
            "zypper": ["util-linux"],
        },
        "desc": "Bloqueo de instancia unica (util-linux)",
    },
    {
        "name": "lspci",
        "category": "required",
        "binary": "lspci",
        "packages": {
            "apt": ["pciutils"],
            "pacman": ["pciutils"],
            "dnf": ["pciutils"],
            "zypper": ["pciutils"],
        },
        "desc": "Deteccion PCI de GPU (pciutils)",
    },
    {
        "name": "vulkaninfo",
        "category": "recommended",
        "binary": "vulkaninfo",
        "packages": {
            "apt": ["vulkan-tools"],
            "pacman": ["vulkan-tools"],
            "dnf": ["vulkan-tools"],
            "zypper": ["vulkan-tools"],
        },
        "desc": "Inspeccion de API y extensiones Vulkan (vulkan-tools)",
    },
    {
        "name": "zenity",
        "category": "recommended",
        "binary": "zenity",
        "packages": {
            "apt": ["zenity"],
            "pacman": ["zenity"],
            "dnf": ["zenity"],
            "zypper": ["zenity"],
        },
        "desc": "Interfaz grafica de escritorio (zenity)",
    },
    {
        "name": "gamemode",
        "category": "recommended",
        "binary": "gamemoderun",
        "packages": {
            "apt": ["gamemode"],
            "pacman": ["gamemode"],
            "dnf": ["gamemode"],
            "zypper": ["gamemoded"],
        },
        "desc": "Optimizador de gobernador CPU / I/O (gamemoderun)",
    },
    {
        "name": "xrandr",
        "category": "recommended",
        "binary": "xrandr",
        "packages": {
            "apt": ["x11-xserver-utils"],
            "pacman": ["xorg-xrandr"],
            "dnf": ["xrandr"],
            "zypper": ["xrandr"],
        },
        "desc": "Deteccion de resolucion de pantalla",
    },
    # Build dependencies (for compiling victory.exe & dxil-spirv from source)
    {
        "name": "cmake",
        "category": "build",
        "binary": "cmake",
        "packages": {
            "apt": ["cmake"],
            "pacman": ["cmake"],
            "dnf": ["cmake"],
            "zypper": ["cmake"],
        },
        "desc": "Compilacion de dxil-spirv (cmake)",
    },
    {
        "name": "ninja",
        "category": "build",
        "binary": "ninja",
        "packages": {
            "apt": ["ninja-build"],
            "pacman": ["ninja"],
            "dnf": ["ninja-build"],
            "zypper": ["ninja"],
        },
        "desc": "Generador rapido de compilacion (ninja)",
    },
    {
        "name": "git",
        "category": "build",
        "binary": "git",
        "packages": {
            "apt": ["git"],
            "pacman": ["git"],
            "dnf": ["git"],
            "zypper": ["git"],
        },
        "desc": "Control de versiones (git)",
    },
    {
        "name": "mingw-w64",
        "category": "build",
        "binary": "x86_64-w64-mingw32-gcc",
        "packages": {
            "apt": ["mingw-w64"],
            "pacman": ["mingw-w64-gcc"],
            "dnf": ["mingw64-gcc-c++"],
            "zypper": ["mingw64-cross-gcc-c++"],
        },
        "desc": "Toolchain cruzada Windows x64 (MinGW-w64)",
    },
)


def detect_distro(os_release_text: Optional[str] = None) -> Tuple[str, str]:
    """Return (pretty_distro_name, pkg_manager)."""
    pretty = platform.system()
    if os_release_text is None:
        try:
            os_release_text = Path("/etc/os-release").read_text(encoding="utf-8", errors="ignore")
        except OSError:
            os_release_text = ""
    for line in os_release_text.splitlines():
        if line.startswith("PRETTY_NAME="):
            pretty = line.split("=", 1)[1].strip().strip('"')
            break

    for pm, binary in (("apt", "apt-get"), ("pacman", "pacman"), ("dnf", "dnf"), ("zypper", "zypper")):
        if shutil.which(binary):
            return pretty, pm
    return pretty, "unknown"


def _has_libvulkan() -> bool:
    for pattern in (
        "/usr/lib/x86_64-linux-gnu/libvulkan.so.1*",
        "/usr/lib64/libvulkan.so.1*",
        "/usr/lib/libvulkan.so.1*",
    ):
        if glob.glob(pattern):
            return True
    if shutil.which("ldconfig"):
        rc, out = _run_capture(["ldconfig", "-p"], timeout=2.0)
        if rc == 0 and "libvulkan.so.1" in out:
            return True
    return False


def _find_hw_vulkan_icds() -> List[str]:
    found: List[str] = []
    for d in ("/usr/share/vulkan/icd.d", "/etc/vulkan/icd.d"):
        p = Path(d)
        if not p.is_dir():
            continue
        for f in sorted(p.glob("*.json")):
            low = f.name.lower()
            if "lvp" in low or "virtio" in low or "gfxstream" in low:
                continue
            if f.name not in found:
                found.append(f.name)
    return found


def _find_dxil_spirv_dll_source(repo_root: Optional[Path]) -> Optional[Path]:
    candidates: List[Path] = []
    if os.environ.get("DXIL_SPIRV_BUILD_DIR"):
        candidates.append(Path(os.environ["DXIL_SPIRV_BUILD_DIR"]) / "dxil-spirv-c-shared.dll")
    if repo_root:
        candidates.extend(
            [
                repo_root / "third_party/dxil-spirv/build-win64/dxil-spirv-c-shared.dll",
                repo_root.parent / "victory-vulkan/third_party/dxil-spirv/build-win64/dxil-spirv-c-shared.dll",
            ]
        )
    for c in candidates:
        if c.is_file():
            return c.resolve()
    return None


def build_pkg_install_command(
    pkg_manager: str,
    packages: Sequence[str],
    non_interactive: bool = False,
    use_pkexec: bool = False,
) -> Optional[List[str]]:
    if not packages or pkg_manager == "unknown":
        return None
    elev = ["pkexec"] if (use_pkexec and shutil.which("pkexec")) else (["sudo"] if os.geteuid() != 0 else [])
    if pkg_manager == "apt":
        cmd = ["apt-get", "install", "-y", *packages] if non_interactive else ["apt-get", "install", *packages]
        return [*elev, *cmd]
    if pkg_manager == "pacman":
        flags = ["-S", "--needed", "--noconfirm"] if non_interactive else ["-S", "--needed"]
        return [*elev, "pacman", *flags, *packages]
    if pkg_manager == "dnf":
        flags = ["install", "-y"] if non_interactive else ["install"]
        return [*elev, "dnf", *flags, *packages]
    if pkg_manager == "zypper":
        flags = ["--non-interactive", "install"] if non_interactive else ["install"]
        return [*elev, "zypper", *flags, *packages]
    return None


def check_dependencies(
    hw: HardwareInfo,
    paths: LaunchPaths,
    repo_root: Optional[Path] = None,
    include_build: bool = False,
) -> DependencyReport:
    distro, pkg_mgr = detect_distro()
    items: List[DepStatus] = []

    for spec in SYSTEM_DEP_CATALOG:
        cat = str(spec["category"])
        if cat == "build" and not include_build:
            continue
        name = str(spec["name"])
        if name == "libvulkan":
            present = _has_libvulkan()
            detail = "libvulkan.so.1 disponible" if present else f"FALTA ({spec['desc']})"
        else:
            binary = str(spec["binary"])
            found = shutil.which(binary)
            present = found is not None
            detail = found if found else f"FALTA ({spec['desc']})"
        items.append(
            DepStatus(
                name=name,
                category=cat,
                present=present,
                detail=detail,
                packages=dict(spec["packages"]),
                auto_action="pkg" if not present else None,
            )
        )

    # Hardware Vulkan ICD check
    icds = _find_hw_vulkan_icds()
    items.append(
        DepStatus(
            name="vulkan_icd",
            category="required",
            present=len(icds) > 0,
            detail=", ".join(icds[:4]) if icds else "No hay ICD Vulkan hardware (instala drivers NVIDIA/Mesa Vulkan)",
            auto_action="manual" if not icds else None,
        )
    )

    # Proton / GE-Proton runtime check (auto-installable!)
    items.append(
        DepStatus(
            name="proton",
            category="required",
            present=paths.proton_dir is not None,
            detail=str(paths.proton_dir) if paths.proton_dir else "No encontrado (auto-instalable: descarga GE-Proton)",
            auto_action="ge-proton" if paths.proton_dir is None else None,
        )
    )

    # dxil-spirv-c-shared.dll alongside victory.exe
    dxil_src = _find_dxil_spirv_dll_source(repo_root)
    if paths.victory_exe is not None:
        dll_path = paths.victory_exe.parent / "dxil-spirv-c-shared.dll"
        dll_ok = dll_path.is_file()
        if dll_ok:
            dll_detail = str(dll_path)
            dll_action = None
        elif dxil_src is not None:
            dll_detail = f"Falta junto a victory.exe (se puede copiar desde {dxil_src})"
            dll_action = "copy-dxil-spirv"
        else:
            dll_detail = "Falta dxil-spirv-c-shared.dll junto a victory.exe (compila third_party/dxil-spirv)"
            dll_action = "manual"
        items.append(
            DepStatus(
                name="dxil_spirv_dll",
                category="required",
                present=dll_ok,
                detail=dll_detail,
                auto_action=dll_action,
            )
        )

        # DXC runtime DLLs alongside victory.exe
        dxc_ok = (paths.victory_exe.parent / "dxcompiler.dll").is_file() and (
            paths.victory_exe.parent / "dxil.dll"
        ).is_file()
        items.append(
            DepStatus(
                name="dxc_dlls",
                category="recommended",
                present=dxc_ok,
                detail="dxcompiler.dll + dxil.dll presentes"
                if dxc_ok
                else "Faltan dxcompiler.dll / dxil.dll junto a victory.exe (ver scripts/get-dxc.ps1)",
                auto_action="manual" if not dxc_ok else None,
            )
        )

    if include_build:
        has_cargo = shutil.which("cargo") is not None
        items.append(
            DepStatus(
                name="rust_cargo",
                category="build",
                present=has_cargo,
                detail=shutil.which("cargo") or "Falta toolchain Rust (instala via https://rustup.rs)",
                auto_action="manual" if not has_cargo else None,
            )
        )
        has_gnu_target = False
        if shutil.which("rustup"):
            rc, out = _run_capture(["rustup", "target", "list", "--installed"], timeout=3.0)
            has_gnu_target = rc == 0 and "x86_64-pc-windows-gnu" in out.splitlines()
        items.append(
            DepStatus(
                name="rust_win_gnu",
                category="build",
                present=has_gnu_target,
                detail="target x86_64-pc-windows-gnu instalado"
                if has_gnu_target
                else "Falta target Rust x86_64-pc-windows-gnu",
                auto_action="rustup-gnu" if (not has_gnu_target and shutil.which("rustup")) else "manual",
            )
        )

    return DependencyReport(
        distro=distro,
        pkg_manager=pkg_mgr,
        items=items,
        dxil_spirv_source=str(dxil_src) if dxil_src else None,
    )


def _safe_extract_tar(archive: tarfile.TarFile, dest: Path) -> None:
    dest_resolved = dest.resolve()
    for member in archive.getmembers():
        member_path = (dest_resolved / member.name).resolve()
        if not str(member_path).startswith(str(dest_resolved)):
            raise ValueError(f"Unsafe tar member path: {member.name}")
    archive.extractall(dest_resolved)


def install_ge_proton(target_dir: Optional[Path] = None, dry_run: bool = False) -> Tuple[bool, str]:
    """Download and extract the latest GE-Proton release into Steam compatibilitytools.d."""
    if target_dir is None:
        home = Path.home()
        if (home / ".steam/root").is_dir():
            target_dir = home / ".steam/root/compatibilitytools.d"
        else:
            target_dir = home / ".local/share/Steam/compatibilitytools.d"

    api_url = "https://api.github.com/repos/GloriousEggroll/proton-ge-custom/releases/latest"
    if dry_run:
        return True, f"[dry-run] Descargaria ultimo GE-Proton desde {api_url} en {target_dir}"

    try:
        req = urllib.request.Request(api_url, headers={"User-Agent": f"victory-launcher/{LAUNCHER_VERSION}"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            release = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        return False, f"No se pudo consultar GitHub Releases de GE-Proton: {exc}"

    tar_url: Optional[str] = None
    tar_name = ""
    for asset in release.get("assets", []):
        name = str(asset.get("name", ""))
        if name.endswith(".tar.gz") and "GE-Proton" in name:
            tar_url = str(asset.get("browser_download_url", ""))
            tar_name = name
            break
    if not tar_url:
        return False, "No se encontro asset .tar.gz en el ultimo release de GE-Proton."

    target_dir.mkdir(parents=True, exist_ok=True)
    print(f"[deps] Descargando {tar_name} -> {target_dir} ...")
    try:
        with tempfile.TemporaryDirectory() as tmp:
            archive_path = Path(tmp) / tar_name
            req = urllib.request.Request(tar_url, headers={"User-Agent": f"victory-launcher/{LAUNCHER_VERSION}"})
            with urllib.request.urlopen(req, timeout=120) as resp, open(archive_path, "wb") as out_fp:
                shutil.copyfileobj(resp, out_fp)
            print(f"[deps] Extrayendo {tar_name} ...")
            with tarfile.open(archive_path, "r:gz") as tf:
                _safe_extract_tar(tf, target_dir)
    except (OSError, tarfile.TarError, urllib.error.URLError, ValueError) as exc:
        return False, f"Fallo al descargar/extraer GE-Proton: {exc}"

    return True, f"GE-Proton instalado en {target_dir} ({tar_name})"


def print_dependency_report(report: DependencyReport, as_json: bool = False) -> int:
    missing_req = report.missing(("required",))
    missing_rec = report.missing(("recommended",))
    missing_bld = report.missing(("build",))
    all_pkgs = report.missing_packages(("required", "recommended", "build"))
    pkg_cmd = build_pkg_install_command(report.pkg_manager, all_pkgs, non_interactive=True)

    if as_json:
        print(
            json.dumps(
                {
                    "distro": report.distro,
                    "pkg_manager": report.pkg_manager,
                    "all_required_ok": len(missing_req) == 0,
                    "missing_required": [d.name for d in missing_req],
                    "missing_recommended": [d.name for d in missing_rec],
                    "missing_build": [d.name for d in missing_bld],
                    "suggested_pkg_cmd": pkg_cmd,
                    "items": [dataclasses.asdict(d) for d in report.items],
                },
                indent=2,
            )
        )
        return 0 if not missing_req else 1

    print(f"Sistema: {report.distro} (gestor: {report.pkg_manager})")
    for item in report.items:
        if item.present:
            tag = _color("OK  ", "32;1")
        elif item.category == "required":
            tag = _color("FAIL", "31;1")
        else:
            tag = _color("WARN", "33;1")
        print(f"  [{tag}] {item.name:<16} ({item.category:<11}) {item.detail}")

    if missing_req or missing_rec or missing_bld:
        print("\nAcciones disponibles (--install-deps):")
        if pkg_cmd:
            print(f"  Paquetes: {' '.join(pkg_cmd)}")
        if any(d.auto_action == "ge-proton" for d in missing_req):
            print("  Proton  : Descargar e instalar ultimo GE-Proton automaticamente (sin sudo)")
        if any(d.auto_action == "copy-dxil-spirv" for d in missing_req) and report.dxil_spirv_source:
            print(f"  Vulkan  : Copiar {report.dxil_spirv_source} junto a victory.exe")
        if any(d.auto_action == "rustup-gnu" for d in missing_bld):
            print("  Rust    : rustup target add x86_64-pc-windows-gnu")
    else:
        print(_color("\nTodas las dependencias comprobadas estan instaladas.", "32;1"))
    return 0 if not missing_req else 1


def install_dependencies(
    report: DependencyReport,
    paths: LaunchPaths,
    include_recommended: bool = True,
    include_build: bool = False,
    dry_run: bool = False,
    assume_yes: bool = False,
    use_gui: bool = False,
) -> int:
    """Install missing system packages, GE-Proton, dxil-spirv DLL, and optional Rust target."""
    cats: List[str] = ["required"]
    if include_recommended:
        cats.append("recommended")
    if include_build:
        cats.append("build")

    missing_items = report.missing(cats)
    if not missing_items:
        print("No faltan dependencias para las categorias seleccionadas.")
        return 0

    pkgs = report.missing_packages(cats)
    pkg_cmd = build_pkg_install_command(
        report.pkg_manager, pkgs, non_interactive=True, use_pkexec=use_gui
    )
    need_proton = any(d.auto_action == "ge-proton" for d in missing_items)
    need_dxil_copy = (
        any(d.auto_action == "copy-dxil-spirv" for d in missing_items)
        and report.dxil_spirv_source is not None
        and paths.victory_exe is not None
    )
    need_rustup_gnu = any(d.auto_action == "rustup-gnu" for d in missing_items)
    manual_items = [d for d in missing_items if d.auto_action == "manual"]

    plan: List[str] = []
    if pkg_cmd:
        plan.append(f"Instalar paquetes del sistema ({report.pkg_manager}): {' '.join(pkg_cmd)}")
    if need_proton:
        plan.append("Descargar e instalar ultimo GE-Proton en Steam compatibilitytools.d")
    if need_dxil_copy and paths.victory_exe is not None:
        plan.append(f"Copiar {report.dxil_spirv_source} -> {paths.victory_exe.parent / 'dxil-spirv-c-shared.dll'}")
    if need_rustup_gnu:
        plan.append("Ejecutar: rustup target add x86_64-pc-windows-gnu")

    if not plan:
        print("Las dependencias faltantes requieren intervencion manual:")
        for d in manual_items:
            print(f"  - {d.name}: {d.detail}")
        return 1

    if dry_run:
        print("[dry-run] Plan de instalacion de dependencias:")
        for step in plan:
            print(f"  * {step}")
        for d in manual_items:
            print(f"  ! [manual] {d.name}: {d.detail}")
        return 0

    if not assume_yes:
        summary = "\n".join(f"• {s}" for s in plan)
        if use_gui and shutil.which("zenity"):
            proc = subprocess.run(
                [
                    "zenity",
                    "--question",
                    "--width=620",
                    "--title=Instalar dependencias faltantes",
                    f"--text=Se ejecutaran las siguientes acciones:\n\n{summary}\n\n¿Continuar?",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
            if proc.returncode != 0:
                return 0
        else:
            print("Plan de instalacion de dependencias:")
            for step in plan:
                print(f"  * {step}")
            ans = input("¿Proceder con la instalacion? [s/N]: ").strip().lower()
            if ans not in ("s", "si", "y", "yes"):
                print("Instalacion cancelada por el usuario.")
                return 0

    overall_rc = 0
    if pkg_cmd:
        if report.pkg_manager == "apt":
            elev = ["pkexec"] if (use_gui and shutil.which("pkexec")) else (["sudo"] if os.geteuid() != 0 else [])
            subprocess.run([*elev, "apt-get", "update"], check=False)
        print(f"[deps] Ejecutando: {' '.join(pkg_cmd)}")
        rc = subprocess.run(pkg_cmd, check=False).returncode
        if rc != 0:
            print(f"[deps] ERROR: fallo la instalacion de paquetes (codigo {rc}).", file=sys.stderr)
            overall_rc = rc

    if need_dxil_copy and report.dxil_spirv_source and paths.victory_exe is not None:
        dst = paths.victory_exe.parent / "dxil-spirv-c-shared.dll"
        shutil.copy2(report.dxil_spirv_source, dst)
        print(f"[deps] Copiado {dst}")

    if need_proton:
        ok, msg = install_ge_proton(dry_run=False)
        print(f"[deps] {msg}")
        if not ok:
            overall_rc = 1

    if need_rustup_gnu:
        rc = subprocess.run(["rustup", "target", "add", "x86_64-pc-windows-gnu"], check=False).returncode
        if rc != 0:
            overall_rc = rc

    for d in manual_items:
        print(f"[deps] Pendiente manual -> {d.name}: {d.detail}")

    return overall_rc


def run_doctor(
    hw: HardwareInfo,
    paths: LaunchPaths,
    prof: ResolvedProfile,
    as_json: bool = False,
    repo_root: Optional[Path] = None,
) -> int:
    deps = check_dependencies(hw, paths, repo_root=repo_root, include_build=False)
    checks: List[Dict[str, Any]] = []

    def add(name: str, ok: bool, detail: str, fatal: bool = False) -> None:
        checks.append({"check": name, "ok": ok, "fatal": fatal, "detail": detail})

    add("gpu", hw.gpu_vendor != "unknown", f"{hw.gpu_name} ({hw.vram_mib} MiB, tier {hw.vram_tier})")
    add("ofa_mvfg", hw.supports_ofa_mvfg, "NVIDIA Optical Flow disponible" if hw.supports_ofa_mvfg else "No NVIDIA OFA (solo 1x nativo)")
    add("victory_exe", paths.victory_exe is not None, str(paths.victory_exe or "No encontrado"), fatal=True)
    add("title_exe", paths.title_exe is not None, str(paths.title_exe or "No encontrado"), fatal=True)
    add(
        "spv_cache",
        paths.spv_cache_files > 0,
        f"{paths.spv_cache_files} ficheros ({paths.spv_cache_mb:.1f} MiB) en {paths.vk_cache_dir}",
    )
    add("systemd_run", hw.has_systemd_run, "disponible" if hw.has_systemd_run else "no instalado")
    for dep in deps.items:
        add(dep.name, dep.present, dep.detail, fatal=(dep.category == "required"))

    healthy = all(c["ok"] or not c["fatal"] for c in checks)
    if as_json:
        payload = {
            "healthy": healthy,
            "distro": deps.distro,
            "pkg_manager": deps.pkg_manager,
            "hardware": dataclasses.asdict(hw),
            "profile": dataclasses.asdict(prof),
            "checks": checks,
            "missing_required_deps": [d.name for d in deps.missing(("required",))],
            "missing_recommended_deps": [d.name for d in deps.missing(("recommended",))],
        }
        print(json.dumps(payload, indent=2))
        return 0 if healthy else 1

    for line in format_summary_lines(hw, paths, prof):
        print(line)
    print(f"\nDiagnostico (--doctor) | {deps.distro} ({deps.pkg_manager}):")
    for c in checks:
        tag = _color("OK  ", "32;1") if c["ok"] else (_color("FAIL", "31;1") if c["fatal"] else _color("WARN", "33;1"))
        print(f"  [{tag}] {c['check']:<16} {c['detail']}")
    if deps.missing(("required", "recommended")):
        print(_color("\nTip: ejecuta con '--install-deps' (o '--install-deps --dry-run') para instalar lo que falta.", "36"))
    return 0 if healthy else 1


def _read_key() -> str:
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        ch = sys.stdin.read(1)
        if ch == "\x1b":
            nxt = sys.stdin.read(2)
            return ch + nxt
        return ch
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def _cycle(value: Any, choices: Sequence[Any]) -> Any:
    try:
        idx = list(choices).index(value)
        return choices[(idx + 1) % len(choices)]
    except ValueError:
        return choices[0]


def run_tui(
    hw: HardwareInfo,
    paths: LaunchPaths,
    cfg: UserConfig,
    menu_settings: Dict[str, str],
    repo_root: Optional[Path] = None,
) -> Tuple[bool, UserConfig]:
    """Interactive terminal menu. Returns (should_launch, updated_cfg)."""
    status_msg = ""
    while True:
        prof = resolve_profile(hw, cfg, menu_settings, os.environ)
        dep_report = check_dependencies(hw, paths, repo_root=repo_root, include_build=False)
        miss_req = dep_report.missing(("required",))
        miss_rec = dep_report.missing(("recommended",))
        sys.stdout.write("\033[2J\033[H")
        print(_color(f" Broadside Native Vulkan Smart Launcher v{LAUNCHER_VERSION} ", "1;36"))
        print(
            f" GPU: {_color(hw.gpu_name, '1')} ({hw.vram_mib} MiB -> {hw.vram_tier}) | "
            f"CPU: {hw.cpu_cores}C/{hw.cpu_threads}T | RAM: {hw.ram_gib} GiB"
        )
        print(
            f" Proton: {paths.proton_dir.name if paths.proton_dir else _color('NO ENCONTRADO', '31;1')} "
            f"[{paths.runner}] | SPV Cache: {paths.spv_cache_files} ficheros ({paths.spv_cache_mb:.1f} MiB)"
        )
        if miss_req:
            names = ", ".join(d.name for d in miss_req)
            print(_color(f" [!] FALTAN dependencias obligatorias: {names} -> pulsa [i] para instalar", "31;1"))
        elif miss_rec:
            names = ", ".join(d.name for d in miss_rec)
            print(_color(f" [i] Dependencias recomendadas ausentes: {names} (pulsa [i] para instalar)", "33"))
        print("-" * 74)
        print(_color(" Presets (teclas 1-5):", "1;33"))
        for idx, pid in enumerate(PRESET_ORDER, start=1):
            meta = PRESET_META[pid]
            active = cfg.preset == pid
            mark = _color("[*]", "32;1") if active else "[ ]"
            rec = _color(" <- AUTO", "36") if pid == "auto" else ""
            print(f"   {idx}. {mark} {meta['label']:<28} {meta['short']}{rec}")

        print("-" * 74)
        print(_color(" Ajustes rapidos (pulsa la tecla para alternar):", "1;33"))
        print(
            f"   [m] MVFG FrameGen : {_color(f'{prof.mvfg}x' if prof.mvfg > 1 else '1x (OFF)', '1;32')}   "
            f"   [r] Resolucion   : {_color(prof.resolution, '1')}"
        )
        print(
            f"   [t] Ray Tracing   : {_color('ON' if prof.rt_enabled else 'OFF', '1;32' if prof.rt_enabled else '1;33')}         "
            f"   [f] Pantalla     : {_color('Fullscreen' if prof.fullscreen else 'Ventana', '1')}"
        )
        print(
            f"   [h] HUD FPS       : {_color('ON' if prof.fps_hud else 'OFF', '1')}         "
            f"   [w] Prewarm      : {_color('ON' if prof.prewarm else 'OFF', '1')}"
        )
        print(
            f"   [c] Nitidez CAS   : {_color(prof.sharpen, '1')}       "
            f"   [g] GameMode     : {_color('ON' if prof.gamemode else 'OFF', '1')}"
        )
        print("-" * 74)
        print(
            f" Presupuesto efectivo: VRAM={prof.vram_budget_mb} MiB | TEX={prof.max_tex_mb} MiB | "
            f"SLAB={prof.vram_slab_mb} MiB | RT={prof.rt_pool_mb} MiB | REC_ASYNC={prof.rec_async}"
        )
        for note in prof.notes:
            print(_color(f" [!] {note}", "33"))
        if status_msg:
            print(_color(f" >> {status_msg}", "32"))
            status_msg = ""
        print("-" * 74)
        print(
            f" {_color('[Enter]', '1;32')} Lanzar  "
            f"{_color('[s]', '1;36')} Guardar  "
            f"{_color('[i]', '1;33')} Dependencias  "
            f"{_color('[x]', '1')} Reset  "
            f"{_color('[d]', '1')} Doctor  "
            f"{_color('[q]', '1;31')} Salir"
        )
        sys.stdout.flush()

        key = _read_key()
        if key in ("\r", "\n"):
            print()
            return True, cfg
        if key in ("q", "Q", "\x03"):
            print()
            return False, cfg
        if key in ("1", "2", "3", "4", "5"):
            chosen = PRESET_ORDER[int(key) - 1]
            cfg.preset = chosen
            # Clear quick overrides when switching preset so preset takes clean effect.
            cfg.mvfg = None
            cfg.resolution = None
            cfg.rt_enabled = None
            status_msg = f"Preset cambiado a '{PRESET_META[chosen]['label']}'."
        elif key in ("m", "M"):
            cfg.mvfg = int(_cycle(prof.mvfg, MVFG_CHOICES))
            status_msg = f"MVFG ajustado a {cfg.mvfg}x."
        elif key in ("r", "R"):
            cfg.resolution = str(_cycle(prof.resolution, RESOLUTIONS))
            status_msg = f"Resolucion ajustada a {cfg.resolution}."
        elif key in ("t", "T"):
            cfg.rt_enabled = not prof.rt_enabled
            status_msg = f"Ray Tracing {'activado' if cfg.rt_enabled else 'desactivado'}."
        elif key in ("f", "F"):
            cfg.fullscreen = not prof.fullscreen
            status_msg = f"Pantalla: {'Fullscreen' if cfg.fullscreen else 'Ventana'}."
        elif key in ("h", "H"):
            cfg.fps_hud = not prof.fps_hud
            status_msg = f"HUD FPS {'activado' if cfg.fps_hud else 'desactivado'}."
        elif key in ("w", "W"):
            cfg.prewarm = not prof.prewarm
            status_msg = f"Prewarm (vk-warm) {'activado' if cfg.prewarm else 'desactivado'}."
        elif key in ("c", "C"):
            cfg.sharpen = str(_cycle(prof.sharpen, SHARPEN_CHOICES))
            status_msg = f"Nitidez CAS ajustada a {cfg.sharpen}."
        elif key in ("g", "G"):
            cfg.gamemode = not prof.gamemode
            status_msg = f"GameMode {'activado' if cfg.gamemode else 'desactivado'}."
        elif key in ("x", "X"):
            cfg = UserConfig(preset=cfg.preset, console=cfg.console, runner=cfg.runner)
            status_msg = "Overrides reiniciados al preset activo."
        elif key in ("s", "S"):
            save_user_config(paths.launcher_config_file, cfg)
            status_msg = f"Configuracion guardada en {paths.launcher_config_file.name}."
        elif key in ("i", "I"):
            sys.stdout.write("\033[2J\033[H")
            print_dependency_report(dep_report, as_json=False)
            if dep_report.missing(("required", "recommended")):
                print()
                install_dependencies(dep_report, paths, include_recommended=True, assume_yes=False, use_gui=False)
                hw = detect_hardware()
                paths = discover_paths(paths.base_dir, repo_root=repo_root, cfg=cfg)
            print("\nPulsa cualquier tecla para volver al menu...")
            _read_key()
            status_msg = "Comprobacion de dependencias actualizada."
        elif key in ("d", "D"):
            sys.stdout.write("\033[2J\033[H")
            run_doctor(hw, paths, prof, as_json=False, repo_root=repo_root)
            print("\nPulsa cualquier tecla para volver al menu...")
            _read_key()


def run_zenity_gui(
    hw: HardwareInfo,
    paths: LaunchPaths,
    cfg: UserConfig,
    menu_settings: Dict[str, str],
    repo_root: Optional[Path] = None,
) -> Tuple[bool, UserConfig]:
    """Desktop GUI selector via zenity. Returns (should_launch, updated_cfg)."""
    if not hw.has_zenity:
        print("ERROR: zenity no esta instalado; usa el modo terminal o --preset.", file=sys.stderr)
        return False, cfg

    while True:
        prof = resolve_profile(hw, cfg, menu_settings, os.environ)
        dep_report = check_dependencies(hw, paths, repo_root=repo_root, include_build=False)
        miss_req = dep_report.missing(("required",))
        dep_line = (
            f"\n[!] Faltan dependencias obligatorias: {', '.join(d.name for d in miss_req)}"
            if miss_req
            else ""
        )
        header = (
            f"Hardware: {hw.gpu_name} ({hw.vram_mib} MiB -> {hw.vram_tier}) | "
            f"{hw.cpu_cores}C/{hw.cpu_threads}T | {hw.ram_gib} GiB RAM\n"
            f"Proton: {paths.proton_dir.name if paths.proton_dir else 'NO ENCONTRADO'} | "
            f"Cache SPV: {paths.spv_cache_files} ficheros ({paths.spv_cache_mb:.1f} MiB)\n"
            f"Actual: {prof.resolution}, MVFG {prof.mvfg}x, RT {'ON' if prof.rt_enabled else 'OFF'}, "
            f"{'Fullscreen' if prof.fullscreen else 'Ventana'}{dep_line}"
        )

        cmd = [
            "zenity",
            "--list",
            "--radiolist",
            "--width=820",
            "--height=480",
            f"--title=Broadside Native Vulkan Launcher v{LAUNCHER_VERSION}",
            f"--text={header}",
            "--ok-label=Lanzar",
            "--cancel-label=Salir",
            "--extra-button=Personalizar...",
            "--extra-button=Dependencias...",
            "--extra-button=Guardar defecto",
            "--column=Sel",
            "--column=ID",
            "--column=Preset",
            "--column=Descripcion",
            "--hide-column=2",
            "--print-column=2",
        ]
        for pid in PRESET_ORDER:
            meta = PRESET_META[pid]
            cmd.extend(["TRUE" if cfg.preset == pid else "FALSE", pid, meta["label"], meta["short"]])

        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, check=False)
        out = proc.stdout.strip()

        if out == "Personalizar...":
            cfg = _zenity_customize(hw, cfg, menu_settings)
            continue
        if out == "Dependencias...":
            if dep_report.missing(("required", "recommended")):
                install_dependencies(dep_report, paths, include_recommended=True, assume_yes=False, use_gui=True)
                hw = detect_hardware()
                paths = discover_paths(paths.base_dir, repo_root=repo_root, cfg=cfg)
            else:
                subprocess.run(
                    [
                        "zenity",
                        "--info",
                        "--width=440",
                        "--title=Dependencias OK",
                        f"--text=Todas las dependencias estan instaladas ({dep_report.distro}).",
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=False,
                )
            continue
        if out == "Guardar defecto":
            save_user_config(paths.launcher_config_file, cfg)
            subprocess.run(
                [
                    "zenity",
                    "--info",
                    "--width=420",
                    "--title=Configuracion guardada",
                    f"--text=Guardado en:\n{paths.launcher_config_file}",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
            continue
        if proc.returncode != 0 or not out:
            return False, cfg
        if out in PRESET_ORDER:
            if out != cfg.preset:
                cfg.preset = out
                cfg.mvfg = None
                cfg.resolution = None
                cfg.rt_enabled = None
            if miss_req:
                install_dependencies(dep_report, paths, include_recommended=False, assume_yes=False, use_gui=True)
            return True, cfg
        return False, cfg


def _zenity_customize(
    hw: HardwareInfo, cfg: UserConfig, menu_settings: Dict[str, str]
) -> UserConfig:
    prof = resolve_profile(hw, cfg, menu_settings, os.environ)
    cmd = [
        "zenity",
        "--forms",
        "--width=480",
        "--title=Personalizar ajustes Vulkan",
        "--text=Deja en blanco para mantener el valor actual.",
        f"--add-combo=MVFG (actual {prof.mvfg}x)",
        "--combo-values=1|2|3|4",
        f"--add-combo=Resolucion (actual {prof.resolution})",
        "--combo-values=" + "|".join(RESOLUTIONS),
        f"--add-combo=Ray Tracing (actual {'ON' if prof.rt_enabled else 'OFF'})",
        "--combo-values=ON|OFF",
        f"--add-combo=Pantalla (actual {'Fullscreen' if prof.fullscreen else 'Ventana'})",
        "--combo-values=Fullscreen|Ventana",
        f"--add-combo=HUD FPS (actual {'ON' if prof.fps_hud else 'OFF'})",
        "--combo-values=ON|OFF",
        f"--add-combo=Prewarm vk-warm (actual {'ON' if prof.prewarm else 'OFF'})",
        "--combo-values=ON|OFF",
        f"--add-combo=Nitidez CAS (actual {prof.sharpen})",
        "--combo-values=" + "|".join(SHARPEN_CHOICES),
        "--separator=|",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, check=False)
    if proc.returncode != 0 or not proc.stdout.strip():
        return cfg
    parts = proc.stdout.strip().split("|")
    if len(parts) >= 1 and parts[0] in ("1", "2", "3", "4"):
        cfg.mvfg = int(parts[0])
    if len(parts) >= 2 and parts[1] in RESOLUTIONS:
        cfg.resolution = parts[1]
    if len(parts) >= 3 and parts[2] in ("ON", "OFF"):
        cfg.rt_enabled = parts[2] == "ON"
    if len(parts) >= 4 and parts[3] in ("Fullscreen", "Ventana"):
        cfg.fullscreen = parts[3] == "Fullscreen"
    if len(parts) >= 5 and parts[4] in ("ON", "OFF"):
        cfg.fps_hud = parts[4] == "ON"
    if len(parts) >= 6 and parts[5] in ("ON", "OFF"):
        cfg.prewarm = parts[5] == "ON"
    if len(parts) >= 7 and parts[6] in SHARPEN_CHOICES:
        cfg.sharpen = parts[6]
    return cfg


def _prepare_runtime_dirs(paths: LaunchPaths) -> None:
    # NEVER wipe vk_cache_dir; only ensure directories exist.
    paths.work_dir.mkdir(parents=True, exist_ok=True)
    paths.cache_dir.mkdir(parents=True, exist_ok=True)
    paths.vk_cache_dir.mkdir(parents=True, exist_ok=True)
    paths.data_dir.mkdir(parents=True, exist_ok=True)
    paths.prefix_dir.mkdir(parents=True, exist_ok=True)


def _execute_launch(
    hw: HardwareInfo,
    paths: LaunchPaths,
    prof: ResolvedProfile,
    env: Dict[str, str],
    extra_args: Sequence[str] = (),
) -> int:
    if not paths.proton_dir:
        print("ERROR: No se encontro Proton/Wine. Especifica --proton /ruta/a/Proton.", file=sys.stderr)
        return 1
    if not paths.victory_exe:
        print("ERROR: No se encontro victory.exe. Especifica --victory-exe /ruta/a/victory.exe.", file=sys.stderr)
        return 1
    if not paths.title_exe:
        print("ERROR: No se encontro el ejecutable del titulo. Especifica --title-exe /ruta/al/exe.", file=sys.stderr)
        return 1

    _prepare_runtime_dirs(paths)
    prewarm_cmd, run_cmd = build_commands(hw, paths, prof, extra_args)

    banner = "\n".join(format_summary_lines(hw, paths, prof)) + "\n"
    print(banner, end="")

    with open(paths.log_file, "w", encoding="utf-8") as log_fp:
        log_fp.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}]\n")
        log_fp.write(banner)
        log_fp.flush()

        # Convenience symlink at root if Launcher/ layout is used.
        if paths.base_dir.name == "Launcher":
            link_path = paths.base_dir.parent / "ultima-partida-vk-native.log"
            try:
                if link_path.is_symlink() or link_path.exists():
                    link_path.unlink()
                link_path.symlink_to(paths.log_file)
            except OSError:
                pass

        cwd = str(paths.work_dir)
        if prewarm_cmd:
            msg = "[launcher] Ejecutando prewarm de shaders (vk-warm)...\n"
            sys.stdout.write(msg)
            log_fp.write(msg)
            log_fp.flush()
            subprocess.run(
                prewarm_cmd,
                cwd=cwd,
                env=env,
                stdout=log_fp,
                stderr=subprocess.STDOUT,
                check=False,
            )

        msg = f"[launcher] Lanzando ({paths.runner}) -> log: {paths.log_file}\n"
        sys.stdout.write(msg)
        log_fp.write(msg)
        log_fp.flush()

        proc = subprocess.Popen(
            run_cmd,
            cwd=cwd,
            env=env,
            stdout=log_fp,
            stderr=subprocess.STDOUT,
        )
        try:
            return proc.wait()
        except KeyboardInterrupt:
            stop_msg = "\n[launcher] Interrumpido por el usuario; deteniendo sesion...\n"
            sys.stdout.write(stop_msg)
            log_fp.write(stop_msg)
            log_fp.flush()
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            return 130


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="victory-launcher",
        description="Launcher inteligente con autodeteccion de hardware para Broadside Native Vulkan.",
    )
    p.add_argument("--preset", choices=PRESET_ORDER, help="Preseleccionar preset sin editar el menu.")
    p.add_argument("--quick", "-q", action="store_true", help="Lanzar directamente sin mostrar TUI/GUI.")
    p.add_argument("--gui", action="store_true", help="Forzar selector grafico con zenity.")
    p.add_argument("--tui", action="store_true", help="Forzar menu interactivo en terminal.")
    p.add_argument("--dry-run", action="store_true", help="Mostrar hardware, preset, entorno y comandos sin lanzar.")
    p.add_argument("--doctor", action="store_true", help="Ejecutar diagnostico completo de hardware, rutas y dependencias.")
    p.add_argument("--check-deps", action="store_true", help="Comprobar dependencias del sistema, Vulkan, Proton y DLLs.")
    p.add_argument("--install-deps", action="store_true", help="Instalar dependencias faltantes (paquetes, GE-Proton, dxil-spirv DLL).")
    p.add_argument("--install-build-deps", action="store_true", help="Instalar tambien herramientas de compilacion (cmake, mingw-w64, target Rust).")
    p.add_argument("--yes", "-y", action="store_true", help="Confirmar automaticamente al ejecutar --install-deps.")
    p.add_argument("--json", action="store_true", help="Salida estructurada en JSON (con --dry-run, --doctor o --check-deps).")
    p.add_argument("--list-presets", action="store_true", help="Listar presets disponibles y salir.")
    p.add_argument("--save", action="store_true", help="Guardar las opciones elegidas como configuracion por defecto.")

    # Quick tuning overrides
    p.add_argument("--mvfg", type=int, choices=MVFG_CHOICES, help="Multiplicador MVFG Optical Flow (1=OFF, 2, 3, 4).")
    p.add_argument("--res", "--resolution", dest="resolution", help="Resolucion (ej. 1920x1080, 1600x900, 2560x1440).")
    p.add_argument("--fullscreen", dest="fullscreen", action="store_true", default=None, help="Forzar pantalla completa.")
    p.add_argument("--windowed", dest="fullscreen", action="store_false", help="Forzar modo ventana.")
    p.add_argument("--rt", dest="rt_enabled", action="store_true", default=None, help="Activar Ray Tracing nativo.")
    p.add_argument("--no-rt", dest="rt_enabled", action="store_false", help="Desactivar Ray Tracing (ahorra VRAM).")
    p.add_argument("--hud", dest="fps_hud", action="store_true", default=None, help="Activar HUD FPS en pantalla.")
    p.add_argument("--no-hud", dest="fps_hud", action="store_false", help="Desactivar HUD FPS.")
    p.add_argument("--prewarm", dest="prewarm", action="store_true", default=None, help="Activar vk-warm antes de arrancar.")
    p.add_argument("--no-prewarm", dest="prewarm", action="store_false", help="Omitir vk-warm.")
    p.add_argument("--sharpen", help="Fuerza nitidez CAS (0.00 - 1.00, por defecto 0.35).")
    p.add_argument("--gamemode", dest="gamemode", action="store_true", default=None, help="Usar gamemoderun si existe.")
    p.add_argument("--no-gamemode", dest="gamemode", action="store_false", help="No usar gamemoderun.")
    p.add_argument("--console", default=None, help="Perfil de consola objetivo (por defecto series-s).")
    p.add_argument("--runner", choices=("auto", "wine", "steam-runtime"), default=None, help="Modo de ejecucion Proton.")

    # Explicit path overrides
    p.add_argument("--base-dir", help="Directorio base del launcher/juego (por defecto: directorio actual o del script).")
    p.add_argument("--work-dir", help="Directorio de trabajo (contiene vk-spv-cache/ y cache/).")
    p.add_argument("--victory-exe", help="Ruta a victory.exe.")
    p.add_argument("--title-exe", help="Ruta al binario del titulo.")
    p.add_argument("--proton", dest="proton_dir", help="Ruta al directorio de Proton/GE-Proton.")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args, extra_args = parser.parse_known_args(argv)

    if args.list_presets:
        for pid in PRESET_ORDER:
            meta = PRESET_META[pid]
            print(f"{pid:<12} | {meta['label']:<26} | {meta['short']}")
        return 0

    script_path = Path(__file__).resolve()
    repo_root: Optional[Path] = None
    if (script_path.parent.parent / "Cargo.toml").is_file():
        repo_root = script_path.parent.parent

    if args.base_dir:
        base_dir = Path(args.base_dir).expanduser().resolve()
    elif os.environ.get("VICTORY_LAUNCHER_BASE_DIR"):
        base_dir = Path(os.environ["VICTORY_LAUNCHER_BASE_DIR"]).expanduser().resolve()
    else:
        base_dir = Path.cwd().resolve()

    hw = detect_hardware()
    initial_paths = discover_paths(base_dir, repo_root=repo_root, work_dir_override=args.work_dir)
    cfg = load_user_config(initial_paths.launcher_config_file)

    # Apply CLI overrides onto loaded config.
    if args.preset is not None:
        if args.preset != cfg.preset:
            cfg.preset = args.preset
            cfg.mvfg = None
            cfg.resolution = None
            cfg.rt_enabled = None
    if args.mvfg is not None:
        cfg.mvfg = args.mvfg
    if args.resolution is not None:
        cfg.resolution = args.resolution
    if args.fullscreen is not None:
        cfg.fullscreen = args.fullscreen
    if args.rt_enabled is not None:
        cfg.rt_enabled = args.rt_enabled
    if args.fps_hud is not None:
        cfg.fps_hud = args.fps_hud
    if args.prewarm is not None:
        cfg.prewarm = args.prewarm
    if args.sharpen is not None:
        cfg.sharpen = args.sharpen
    if args.gamemode is not None:
        cfg.gamemode = args.gamemode
    if args.console is not None:
        cfg.console = args.console
    if args.runner is not None:
        cfg.runner = args.runner
    if args.victory_exe is not None:
        cfg.victory_exe = args.victory_exe
    if args.title_exe is not None:
        cfg.title_exe = args.title_exe
    if args.proton_dir is not None:
        cfg.proton_dir = args.proton_dir

    paths = discover_paths(base_dir, repo_root=repo_root, cfg=cfg, work_dir_override=args.work_dir)
    menu_settings = read_menu_settings(paths.menu_settings_file)

    if args.save:
        save_user_config(paths.launcher_config_file, cfg)

    prof = resolve_profile(hw, cfg, menu_settings, os.environ)

    if args.check_deps:
        dep_report = check_dependencies(hw, paths, repo_root=repo_root, include_build=args.install_build_deps)
        return print_dependency_report(dep_report, as_json=args.json)

    if args.install_deps or args.install_build_deps:
        dep_report = check_dependencies(hw, paths, repo_root=repo_root, include_build=args.install_build_deps)
        return install_dependencies(
            dep_report,
            paths,
            include_recommended=True,
            include_build=args.install_build_deps,
            dry_run=args.dry_run,
            assume_yes=args.yes,
            use_gui=args.gui,
        )

    if args.doctor:
        return run_doctor(hw, paths, prof, as_json=args.json, repo_root=repo_root)

    if args.dry_run:
        env = build_launch_env(hw, paths, prof)
        prewarm_cmd: Optional[List[str]] = None
        run_cmd: List[str] = []
        if paths.victory_exe and paths.title_exe and paths.proton_dir:
            prewarm_cmd, run_cmd = build_commands(hw, paths, prof, extra_args)
        victory_env = {k: v for k, v in sorted(env.items()) if k.startswith("VICTORY_")}
        if args.json:
            print(
                json.dumps(
                    {
                        "hardware": dataclasses.asdict(hw),
                        "profile": dataclasses.asdict(prof),
                        "paths": {
                            k: str(v) if isinstance(v, Path) else v
                            for k, v in dataclasses.asdict(paths).items()
                        },
                        "prewarm_cmd": prewarm_cmd,
                        "run_cmd": run_cmd,
                        "victory_env": victory_env,
                    },
                    indent=2,
                )
            )
            return 0
        for line in format_summary_lines(hw, paths, prof):
            print(line)
        print("\n[dry-run] Comandos:")
        print(f"  prewarm: {' '.join(prewarm_cmd) if prewarm_cmd else '(desactivado o faltan binarios)'}")
        print(f"  launch : {' '.join(run_cmd) if run_cmd else '(faltan binarios)'}")
        print("\n[dry-run] Variables clave:")
        for k in (
            "VICTORY_BACKEND",
            "VICTORY_VK_BYPASS_D3D12",
            "VICTORY_RESOLUTION",
            "VICTORY_FULLSCREEN",
            "VICTORY_VK_FRAMEGEN",
            "VICTORY_VK_MVFG_MIN_FPS",
            "VICTORY_BVH_NO_HIT",
            "VICTORY_VK_RT_POOL_MB",
            "VICTORY_VRAM_BUDGET_MB",
            "VICTORY_STREAM_BUDGET_MB",
            "VICTORY_VK_MAX_TEX_MB",
            "VICTORY_VK_VRAM_SLAB_MB",
            "VICTORY_VK_REC_ASYNC",
            "VICTORY_DSTORAGE_WORKERS",
            "VICTORY_FPS_LINE",
            "VICTORY_VK_PREWARM",
            "VICTORY_VK_CACHE_DIR",
        ):
            if k in victory_env:
                print(f"  {k}={victory_env[k]}")
        return 0

    # Decide interactive vs direct launch:
    # - Direct launch if --quick or explicit --preset without --tui/--gui.
    interactive = not args.quick and (args.tui or args.gui or args.preset is None)
    if interactive:
        use_gui = args.gui or (
            not args.tui
            and not sys.stdin.isatty()
            and bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
            and hw.has_zenity
        )
        if use_gui:
            should_launch, cfg = run_zenity_gui(hw, paths, cfg, menu_settings, repo_root=repo_root)
        elif sys.stdin.isatty():
            should_launch, cfg = run_tui(hw, paths, cfg, menu_settings, repo_root=repo_root)
        else:
            should_launch = True
        if not should_launch:
            return 0
        paths = discover_paths(base_dir, repo_root=repo_root, cfg=cfg, work_dir_override=args.work_dir)
        prof = resolve_profile(hw, cfg, menu_settings, os.environ)

    env = build_launch_env(hw, paths, prof)
    return _execute_launch(hw, paths, prof, env, extra_args)


if __name__ == "__main__":
    raise SystemExit(main())
