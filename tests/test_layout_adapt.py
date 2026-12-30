import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from autofdx.config import build_default_config
from autofdx.layout_adapt import LayoutAdapter, save_layout_profile_from_config


class LayoutProfileTests(unittest.TestCase):
    def test_pool_ring_calibration_is_preserved_by_unrelated_saves(self):
        config = build_default_config()
        config["like_pool_fitted_width"] = 0.16
        circle = [0.8, 0.1, 0.85, 0.18]
        config["calibration_rects"]["like_pool"] = circle
        with TemporaryDirectory() as directory:
            root = Path(directory)
            profiles = root / "profiles"
            profiles.mkdir()
            old_rect = [0.79, 0.07, 0.88, 0.20]
            old_profile = {"calibration_rects": {"like_pool": old_rect}}
            for name in ("16x9", "16x10"):
                (profiles / f"{name}.json").write_text(json.dumps(old_profile), encoding="utf-8")
            with patch.multiple(
                "autofdx.layout_adapt", LAYOUT_DIR=profiles, TEMPLATE_LAYOUT_DIR=root / "templates",
                PROJECT_ROOT=root, ensure_layout_profiles=lambda: None,
            ):
                layout = LayoutAdapter(None)
                save_layout_profile_from_config(config, 1280, 800, item_key="like_pool")
                save_layout_profile_from_config(config, 1280, 720, item_key="start")
                config.pop("like_pool_fitted_width")
                config["calibration_rects"]["like_pool"] = old_rect
                save_layout_profile_from_config(config, 1280, 800, item_key="finish")
                layout.reload()
                self.assertIsNone(layout.like_pool_fitted_width(1280, 720))
                self.assertEqual(layout.rect("like_pool", 1280, 720), old_rect)
                self.assertEqual(layout.like_pool_fitted_width(1280, 800), 0.16)
                self.assertEqual(layout.rect("like_pool", 1280, 800), circle)

    def test_explicit_bar_center_affects_runtime_in_its_own_profile(self):
        config = build_default_config()
        sens = [0.1, 0.7, 0.3, 0.71]
        old_bar = [0.1, 0.73, 0.3, 0.74]
        original = {"calibration_rects": {"sensitive_progress_bar": sens, "bar_female": old_bar}}
        config["calibration_rects"]["bar_female"] = [0.1, 0.795, 0.3, 0.805]
        config["bar_calibrated_centers"] = {"bar_female": 0.8}
        with TemporaryDirectory() as directory:
            root = Path(directory)
            profiles = root / "profiles"
            profiles.mkdir()
            for name in ("16x9", "16x10"):
                (profiles / f"{name}.json").write_text(json.dumps(original), encoding="utf-8")
            with patch.multiple(
                "autofdx.layout_adapt", LAYOUT_DIR=profiles, TEMPLATE_LAYOUT_DIR=root / "templates",
                PROJECT_ROOT=root, ensure_layout_profiles=lambda: None,
            ):
                layout = LayoutAdapter(None)
                self.assertEqual(layout.rect("bar_female", 1280, 800), old_bar)
                save_layout_profile_from_config(config, 1280, 800, item_key="bar_female")
                save_layout_profile_from_config(config, 1280, 720, item_key="start")
                layout.reload()
                self.assertEqual(layout.rect("bar_female", 1280, 720), old_bar)
                actual = layout.rect("bar_female", 1280, 800)
                for actual_v, expected_v in zip(actual, (0.1, 0.795, 0.3, 0.805)):
                    self.assertAlmostEqual(actual_v, expected_v)

    def test_scroll_hexagon_stays_with_its_profile_and_can_be_cleared(self):
        config = build_default_config()
        outline = [[0.5, 0.1], [0.9, 0.3], [0.9, 0.7], [0.5, 0.9], [0.1, 0.7], [0.1, 0.3]]
        config["scroll_region_outline"] = outline
        sizes = ((1280, 720), (1280, 800))
        with TemporaryDirectory() as directory:
            root = Path(directory)
            profiles = root / "profiles"
            profiles.mkdir()
            old_rect = [0.7, 0.8, 0.85, 0.95]
            old_profile = {"calibration_rects": {"scroll_area": old_rect}, "scroll_region": old_rect}
            profile_9 = profiles / "16x9.json"
            profile_10 = profiles / "16x10.json"
            for path in (profile_9, profile_10):
                path.write_text(json.dumps(old_profile), encoding="utf-8")
            with patch.multiple(
                "autofdx.layout_adapt", LAYOUT_DIR=profiles, TEMPLATE_LAYOUT_DIR=root / "templates",
                PROJECT_ROOT=root, ensure_layout_profiles=lambda: None,
            ):
                layout = LayoutAdapter(None)
                save_layout_profile_from_config(config, *sizes[1], item_key="scroll_area")
                save_layout_profile_from_config(config, *sizes[0], item_key="start")
                layout.reload()
                self.assertEqual(layout.scroll_region(*sizes[0]), old_rect)
                self.assertEqual(layout.rect("scroll_area", *sizes[0]), old_rect)
                self.assertIsNone(layout.scroll_region_outline(*sizes[0], fallback=outline))
                self.assertEqual(layout.scroll_region_outline(*sizes[1]), outline)
                config.pop("scroll_region_outline")
                save_layout_profile_from_config(config, *sizes[1], item_key="finish")
                layout.reload()
                self.assertEqual(layout.scroll_region_outline(*sizes[1]), outline)
                save_layout_profile_from_config(config, *sizes[1], item_key="scroll_area")
                layout.reload()
                self.assertIsNone(layout.scroll_region_outline(*sizes[1]))

    def test_saving_calibration_preserves_other_buttons_in_each_aspect(self):
        config = build_default_config()
        fields = ("calibration_done", "calibration_rects", "template_regions", "custom_templates")
        for key in ("start", "finish", "cum2"):
            config["calibration_done"][key] = True
            config["calibration_rects"][key] = config["template_regions"][key] = [0.1, 0.1, 0.2, 0.2]
            config["custom_templates"][key] = f"assets/templates/custom_{key}.png"

        with TemporaryDirectory() as directory:
            root = Path(directory)
            profiles = root / "profiles"
            templates = root / "templates"
            live = root / "assets" / "templates"
            profiles.mkdir()
            live.mkdir(parents=True)
            for key in ("start", "finish", "cum2"):
                (live / f"custom_{key}.png").write_bytes(f"live:{key}".encode())
            for aspect in ("16x9", "16x10"):
                target_dir = templates / aspect
                target_dir.mkdir(parents=True)
                marker = 0.6 if aspect == "16x9" else 0.8
                rect = [marker - 0.1, marker - 0.1, marker, marker]
                profile = {
                    "calibration_done": {"start": False, "finish": True},
                    "calibration_rects": {"start": rect, "finish": rect},
                    "template_regions": {"start": rect, "finish": rect},
                    "custom_templates": {"start": f"{aspect}:start", "finish": f"{aspect}:finish"},
                }
                (profiles / f"{aspect}.json").write_text(json.dumps(profile), encoding="utf-8")
                for key in ("start", "finish"):
                    (target_dir / f"custom_{key}.png").write_bytes(f"{aspect}:{key}".encode())

            with patch.multiple(
                "autofdx.layout_adapt", LAYOUT_DIR=profiles, TEMPLATE_LAYOUT_DIR=templates,
                PROJECT_ROOT=root, ensure_layout_profiles=lambda: None,
            ):
                for key, aspect, height in (("start", "16x10", 800), ("finish", "16x9", 720), ("cum2", "16x10", 800)):
                    with self.subTest(key=key, aspect=aspect):
                        profile_path = profiles / f"{aspect}.json"
                        other_path = profiles / ("16x9.json" if aspect == "16x10" else "16x10.json")
                        previous = json.loads(profile_path.read_text(encoding="utf-8"))
                        other_before = other_path.read_bytes()
                        preserved = {"start", "finish"} - {key}
                        target = templates / aspect
                        old_templates = {k: (target / f"custom_{k}.png").read_bytes() for k in preserved}
                        saved_aspect = save_layout_profile_from_config(config, 1280, height, item_key=key)
                        self.assertEqual(saved_aspect, aspect)
                        updated = json.loads(profile_path.read_text(encoding="utf-8"))
                        self.assertEqual(other_path.read_bytes(), other_before)
                        for field in fields:
                            self.assertEqual(updated[field][key], config[field][key])
                            for k in preserved:
                                self.assertEqual(updated[field][k], previous[field][k])
                        self.assertEqual((target / f"custom_{key}.png").read_bytes(), f"live:{key}".encode())
                        for k, contents in old_templates.items():
                            self.assertEqual((target / f"custom_{k}.png").read_bytes(), contents)
