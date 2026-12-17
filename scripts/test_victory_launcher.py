#!/usr/bin/env python3
"""Unit tests for scripts/victory_launcher.py."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import victory_launcher as vl  # noqa: E402


class VictoryLauncherTests(unittest.TestCase):
    def _hw(
        self,
        vendor: str = "nvidia",
        name: str = "NVIDIA GeForce RTX 4070 Ti",
        vram_mib: int = 12282,
        cc: float | None = 8.9,
        cores: int = 8,
        threads: int = 16,
        ram_gib: int = 64,
    ) -> vl.HardwareInfo:
        return vl.HardwareInfo(
            gpu_vendor=vendor,
            gpu_name=name,
            vram_mib=vram_mib,
            vram_tier=vl.classify_vram_tier(vram_mib),
            driver_version="620.73.04" if vendor == "nvidia" else "26.2.4",
            compute_cap=cc,
            vulkan_api="1.4.357",
            supports_ofa_mvfg=(vendor == "nvidia" and (cc or 0.0) >= 7.5),
            supports_hw_rt=(vendor == "nvidia" and "RTX" in name) or (vendor == "amd" and "RX 7" in name),
            cpu_model="Test CPU",
            cpu_cores=cores,
            cpu_threads=threads,
            ram_gib=ram_gib,
            has_gamemode=True,
            has_systemd_run=True,
            has_zenity=True,
        )

    def test_parse_nvidia_smi_line(self) -> None:
        parsed = vl.parse_nvidia_smi_line("NVIDIA GeForce RTX 3070 Ti, 8192 MiB, 620.73.04, 8.6")
        self.assertEqual(parsed, ("NVIDIA GeForce RTX 3070 Ti", 8192, "620.73.04", 8.6))
        self.assertIsNone(vl.parse_nvidia_smi_line(""))

    def test_vram_tier_classification(self) -> None:
        self.assertEqual(vl.classify_vram_tier(24576), "24+ GiB")
        self.assertEqual(vl.classify_vram_tier(16384), "16 GiB")
        self.assertEqual(vl.classify_vram_tier(12282), "12 GiB")
        self.assertEqual(vl.classify_vram_tier(8192), "8 GiB")
        self.assertEqual(vl.classify_vram_tier(6144), "6 GiB")

    def test_auto_preset_12gb_4070ti(self) -> None:
        hw = self._hw(vram_mib=12282, cores=8, threads=16, ram_gib=64)
        prof = vl.resolve_profile(hw, vl.UserConfig(preset="auto"))
        self.assertEqual(prof.effective_preset, "ultra")
        self.assertEqual(prof.mvfg, 3)
        self.assertEqual(prof.mvfg_min_fps, 14)
        self.assertTrue(prof.rt_enabled)
        self.assertEqual(prof.vram_budget_mb, 10000)
        self.assertEqual(prof.max_tex_mb, 4096)
        self.assertEqual(prof.vram_slab_mb, 2048)
        self.assertEqual(prof.rt_pool_mb, 768)
        self.assertEqual(prof.rec_async, 1)
        self.assertEqual(prof.dstorage_workers, 10)
        self.assertTrue(prof.memory_scope_uncapped)

    def test_auto_preset_8gb_3070ti(self) -> None:
        hw = self._hw(
            name="NVIDIA GeForce RTX 3070 Ti",
            vram_mib=8192,
            cc=8.6,
            cores=6,
            threads=12,
            ram_gib=30,
        )
        prof = vl.resolve_profile(hw, vl.UserConfig(preset="auto"))
        self.assertEqual(prof.effective_preset, "balanced")
        self.assertEqual(prof.mvfg, 2)
        self.assertEqual(prof.mvfg_min_fps, 11)
        self.assertTrue(prof.rt_enabled)
        self.assertEqual(prof.vram_budget_mb, 6400)
        self.assertEqual(prof.max_tex_mb, 2560)
        self.assertEqual(prof.rec_async, 0)
        self.assertIsNone(prof.dstorage_workers)
        self.assertFalse(prof.memory_scope_uncapped)
        self.assertEqual((prof.memory_high_gb, prof.memory_max_gb), (26, 28))

    def test_auto_preset_amd_non_ofa(self) -> None:
        hw = self._hw(
            vendor="amd",
            name="AMD Radeon RX 7900 XTX",
            vram_mib=24576,
            cc=None,
            cores=8,
            threads=16,
            ram_gib=32,
        )
        prof = vl.resolve_profile(hw, vl.UserConfig(preset="auto"))
        self.assertEqual(prof.effective_preset, "native")
        self.assertEqual(prof.mvfg, 1)
        self.assertTrue(prof.rt_enabled)
        self.assertEqual(prof.vram_budget_mb, 20000)

    def test_performance_preset_disables_rt_and_caps_vram(self) -> None:
        hw = self._hw(vram_mib=8192, cc=8.6, cores=6, threads=12, ram_gib=16)
        prof = vl.resolve_profile(hw, vl.UserConfig(preset="performance"))
        self.assertFalse(prof.rt_enabled)
        self.assertEqual(prof.rt_pool_mb, 0)
        self.assertEqual(prof.resolution, "1600x900")
        self.assertLessEqual(prof.vram_budget_mb, 5600)
        self.assertEqual(prof.mvfg, 2)

    def test_precedence_env_over_user_over_f1_menu_over_preset(self) -> None:
        hw = self._hw(vram_mib=12282)
        f1_menu = {
            "VICTORY_VK_FRAMEGEN": "2",
            "VICTORY_RESOLUTION": "1600x900",
            "VICTORY_FPS_LINE": "0",
        }
        cfg = vl.UserConfig(preset="ultra", resolution="2560x1440")
        env = {"VICTORY_VK_FRAMEGEN": "1"}
        prof = vl.resolve_profile(hw, cfg, menu_settings=f1_menu, env=env)
        self.assertEqual(prof.mvfg, 1)  # explicit env beats everything
        self.assertEqual(prof.resolution, "2560x1440")  # user cfg beats F1 menu
        self.assertFalse(prof.fps_hud)  # F1 menu beats preset default

    def test_discover_nested_vs_flat_layout_and_config_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            launcher = root / "Launcher"
            nested = launcher / "rtx-profile/broadside-rt"
            (nested / "vk-spv-cache").mkdir(parents=True)
            (nested / "vk-spv-cache/a.spv").write_bytes(b"1234")
            (launcher / "rtx-profile/bin-broadside-vulkan").mkdir(parents=True)
            (launcher / "rtx-profile/bin-broadside-vulkan/victory.exe").write_bytes(b"MZ")
            (root / "Game").mkdir()
            (root / "Game/title_master.exe").write_bytes(b"0" * (2 * 1024 * 1024))

            paths = vl.discover_paths(launcher)
            self.assertEqual(paths.work_dir, nested.resolve())
            self.assertEqual(paths.spv_cache_files, 1)
            self.assertEqual(paths.title_exe.name, "title_master.exe")
            self.assertEqual(paths.victory_exe.name, "victory.exe")

            cfg = vl.UserConfig(preset="balanced", mvfg=2, resolution="1920x1080", rt_enabled=True, fps_hud=True)
            vl.save_user_config(paths.launcher_config_file, cfg)
            loaded = vl.load_user_config(paths.launcher_config_file)
            self.assertEqual(loaded.preset, "balanced")
            self.assertEqual(loaded.mvfg, 2)
            self.assertEqual(loaded.resolution, "1920x1080")
            self.assertTrue((nested / "vk-spv-cache/a.spv").is_file())

    def test_cli_dry_run_and_list_presets_smoke(self) -> None:
        script = Path(__file__).resolve().parent / "victory_launcher.py"
        p_list = subprocess.run(
            [sys.executable, str(script), "--list-presets"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=True,
        )
        for preset in vl.PRESET_ORDER:
            self.assertIn(preset, p_list.stdout)

        p_dry = subprocess.run(
            [sys.executable, str(script), "--preset", "balanced", "--dry-run", "--json"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=True,
        )
        payload = json.loads(p_dry.stdout)
        self.assertEqual(payload["profile"]["preset_id"], "balanced")
        self.assertEqual(payload["victory_env"]["VICTORY_BACKEND"], "vulkan")
        self.assertEqual(payload["victory_env"]["VICTORY_VK_BYPASS_D3D12"], "1")

        p_deps = subprocess.run(
            [sys.executable, str(script), "--check-deps", "--json"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        dep_payload = json.loads(p_deps.stdout)
        self.assertIn("distro", dep_payload)
        self.assertIn("pkg_manager", dep_payload)
        self.assertIn("items", dep_payload)

    def test_build_pkg_install_command_all_distros(self) -> None:
        self.assertIn("apt-get", vl.build_pkg_install_command("apt", ["vulkan-tools", "zenity"], True))
        self.assertIn("pacman", vl.build_pkg_install_command("pacman", ["vulkan-tools"], True))
        self.assertIn("dnf", vl.build_pkg_install_command("dnf", ["vulkan-tools"], True))
        self.assertIn("zypper", vl.build_pkg_install_command("zypper", ["vulkan-tools"], True))
        self.assertIsNone(vl.build_pkg_install_command("unknown", ["vulkan-tools"], True))
        self.assertIsNone(vl.build_pkg_install_command("apt", [], True))

    def test_dependency_report_and_dry_run_install_plan(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bin_dir = root / "bin"
            bin_dir.mkdir()
            victory = bin_dir / "victory.exe"
            victory.write_bytes(b"MZ")
            src_dll = root / "dxil-spirv-c-shared.dll"
            src_dll.write_bytes(b"DLL")

            paths = vl.LaunchPaths(
                base_dir=root,
                profile_dir=root,
                work_dir=root,
                cache_dir=root / "cache",
                vk_cache_dir=root / "vk-spv-cache",
                data_dir=root / "data",
                prefix_dir=root / "pfx",
                log_file=root / "run.log",
                menu_settings_file=root / "menu.txt",
                launcher_config_file=root / "launcher.json",
                victory_exe=victory,
                proton_dir=None,
            )
            report = vl.DependencyReport(
                distro="Ubuntu 26.04 LTS",
                pkg_manager="apt",
                dxil_spirv_source=str(src_dll),
                items=[
                    vl.DepStatus("vulkaninfo", "recommended", False, "missing", {"apt": ["vulkan-tools"]}, "pkg"),
                    vl.DepStatus("proton", "required", False, "missing", {}, "ge-proton"),
                    vl.DepStatus("dxil_spirv_dll", "required", False, "missing", {}, "copy-dxil-spirv"),
                ],
            )
            self.assertEqual(report.missing_packages(("required", "recommended")), ["vulkan-tools"])
            self.assertEqual(
                vl.install_dependencies(report, paths, include_recommended=True, dry_run=True),
                0,
            )
            # Dry-run must never copy files.
            self.assertFalse((bin_dir / "dxil-spirv-c-shared.dll").exists())

            ok, msg = vl.install_ge_proton(target_dir=root / "compat", dry_run=True)
            self.assertTrue(ok)
            self.assertIn("[dry-run]", msg)


if __name__ == "__main__":
    unittest.main()
