"""
用两套实测标定做分辨率和比例自适应。

- 16:9：原作者标定，基准窗口 2560×1440
- 16:10：用户重新标定，基准窗口 2560×1600

当前窗口比例落在两者之间时，按宽高比在两套归一化坐标之间插值。
比例落在区间外时，使用更接近的那一套。
同一比例下分辨率变化时，归一化坐标不变，模板按窗口宽度相对 2560 缩放。

女/男进度条与适配后的敏感条左右对齐；新标定使用各比例下保存的纵向中心，
旧档案没有独立中心时沿用作者 16:9 标定给出的间距。
"""

import json
import shutil
from pathlib import Path

from .config import DATA_DIR, PROJECT_ROOT

ASPECT_16_9 = 16.0 / 9.0
ASPECT_16_10 = 16.0 / 10.0
PROFILE_WIDTH = 2560
LAYOUT_DIR = DATA_DIR / "layouts"
TEMPLATE_LAYOUT_DIR = PROJECT_ROOT / "assets" / "layouts"

PROFILE_KEYS = (
    "calibration_done",
    "calibration_rects",
    "template_regions",
    "custom_templates",
    "like_points",
    "like_pool_fitted_width",
    "experiment_points",
    "experiment_reset_points",
    "body_part_points",
    "scroll_region",
    "scroll_region_outline",
    "bar_regions",
    "bar_calibrated_centers",
    "pull_new_experiment_scroll_action",
)

SOURCE_16_9 = PROJECT_ROOT / "16：9" / "data" / "user_config.json"
SOURCE_16_9_TEMPLATES = PROJECT_ROOT / "16：9" / "assets" / "templates"
SOURCE_16_10 = PROJECT_ROOT / "16：10" / "data" / "user_config.json"
SOURCE_16_10_TEMPLATES = PROJECT_ROOT / "16：10" / "assets" / "templates"


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _profile_payload(config, width, height):
    payload = {"width": int(width), "height": int(height)}
    for key in PROFILE_KEYS:
        if key in config:
            payload[key] = json.loads(json.dumps(config[key]))
    return payload


def ensure_layout_profiles():
    """首次运行时，把作者 16:9 和用户 16:10 标定整理成 ASCII 路径的布局档案。"""
    LAYOUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, src_json, src_tpl, width, height in (
        ("16x9", SOURCE_16_9, SOURCE_16_9_TEMPLATES, 2560, 1440),
        ("16x10", SOURCE_16_10, SOURCE_16_10_TEMPLATES, 2560, 1600),
    ):
        dest_json = LAYOUT_DIR / f"{name}.json"
        dest_tpl = TEMPLATE_LAYOUT_DIR / name
        dest_tpl.mkdir(parents=True, exist_ok=True)
        if (not dest_json.exists()) and src_json.exists():
            payload = _profile_payload(_read_json(src_json), width, height)
            dest_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        if src_tpl.exists():
            for png in src_tpl.glob("custom_*.png"):
                target = dest_tpl / png.name
                if not target.exists():
                    shutil.copy2(png, target)


def save_layout_profile_from_config(config, width, height, *, item_key):
    """用户在当前窗口完成标定后，写入更接近的那一套布局档案。"""
    ensure_layout_profiles()
    aspect = float(width) / float(max(1, height))
    name = "16x10" if abs(aspect - ASPECT_16_10) <= abs(aspect - ASPECT_16_9) else "16x9"
    profile_path = LAYOUT_DIR / f"{name}.json"
    payload = _profile_payload(config, width, height)
    untouched = set()
    if profile_path.exists():
        # 全局配置可能来自上一次使用的窗口比例，保留本布局独立标定的项。
        untouched = {
            "start", "finish", "scroll_area", "sensitive_progress_bar", "bar_female", "bar_male", "like_pool",
        } - {item_key}
        existing = _read_json(profile_path)
        for field in ("calibration_done", "calibration_rects", "template_regions", "custom_templates"):
            old_entries = existing.get(field) or {}
            entries = payload.setdefault(field, {})
            for key in untouched:
                if key in old_entries:
                    entries[key] = old_entries[key]
                else:
                    entries.pop(key, None)
        if "scroll_area" in untouched:
            for field in ("scroll_region", "scroll_region_outline"):
                if field in existing:
                    payload[field] = existing[field]
                else:
                    payload.pop(field, None)
        if "like_pool" in untouched:
            if "like_pool_fitted_width" in existing:
                payload["like_pool_fitted_width"] = existing["like_pool_fitted_width"]
            else:
                payload.pop("like_pool_fitted_width", None)
        if "bar_calibrated_centers" in payload or "bar_calibrated_centers" in existing:
            centers = payload.setdefault("bar_calibrated_centers", {})
            previous_centers = existing.get("bar_calibrated_centers") or {}
            for key in {"bar_female", "bar_male"} - {item_key}:
                if key in previous_centers:
                    centers[key] = previous_centers[key]
                else:
                    centers.pop(key, None)
        if "bar_regions" in existing:
            regions = payload.setdefault("bar_regions", {})
            for key, slot in (("bar_female", "bar1"), ("bar_male", "bar2")):
                if key in untouched and slot in existing["bar_regions"]:
                    regions[slot] = existing["bar_regions"][slot]

    profile_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    dest_tpl = TEMPLATE_LAYOUT_DIR / name
    dest_tpl.mkdir(parents=True, exist_ok=True)
    live_tpl = PROJECT_ROOT / "assets" / "templates"
    for png in live_tpl.glob("custom_*.png"):
        if png.stem.removeprefix("custom_") not in untouched:
            shutil.copy2(png, dest_tpl / png.name)
    return name


def _lerp(a, b, t):
    return float(a) + (float(b) - float(a)) * float(t)


def _lerp_rect(a, b, t):
    return [_lerp(a[i], b[i], t) for i in range(4)]


def _lerp_point(a, b, t):
    return [_lerp(a[0], b[0], t), _lerp(a[1], b[1], t)]


def _valid_rect(rect):
    return isinstance(rect, (list, tuple)) and len(rect) == 4


def _valid_point(point):
    return isinstance(point, (list, tuple)) and len(point) == 2


class LayoutAdapter:
    def __init__(self, window_service):
        self.window_service = window_service
        ensure_layout_profiles()
        self.profile_16_9 = self._load_profile("16x9", 2560, 1440)
        self.profile_16_10 = self._load_profile("16x10", 2560, 1600)

    def _load_profile(self, name, width, height):
        path = LAYOUT_DIR / f"{name}.json"
        if not path.exists():
            return {"width": width, "height": height}
        data = _read_json(path)
        data.setdefault("width", width)
        data.setdefault("height", height)
        return data

    def reload(self):
        self.profile_16_9 = self._load_profile("16x9", 2560, 1440)
        self.profile_16_10 = self._load_profile("16x10", 2560, 1600)

    def window_size(self):
        _left, _top, width, height = self.window_service.get_window_region()
        return max(1, int(width)), max(1, int(height))

    def blend_weight(self, width=None, height=None):
        if width is None or height is None:
            width, height = self.window_size()
        aspect = float(width) / float(height)
        t = (ASPECT_16_9 - aspect) / (ASPECT_16_9 - ASPECT_16_10)
        return max(0.0, min(1.0, t))

    def resolution_scale(self, width=None, height=None):
        if width is None or height is None:
            width, _height = self.window_size()
        return float(width) / float(PROFILE_WIDTH)

    def _pick_rect(self, profile, key):
        rects = profile.get("calibration_rects") or {}
        rect = rects.get(key)
        if _valid_rect(rect):
            return [float(v) for v in rect]
        regions = profile.get("template_regions") or {}
        rect = regions.get(key)
        if _valid_rect(rect):
            return [float(v) for v in rect]
        return None

    def rect(self, key, width=None, height=None):
        if width is None or height is None:
            width, height = self.window_size()
        if key in ("bar_female", "bar_male"):
            return self._adapted_bar(key, width, height)
        r9 = self._pick_rect(self.profile_16_9, key)
        r10 = self._pick_rect(self.profile_16_10, key)
        if r9 is None:
            return r10
        if r10 is None:
            return r9
        return _lerp_rect(r9, r10, self.blend_weight(width, height))

    def _adapted_bar(self, key, width, height):
        sens = self.rect("sensitive_progress_bar", width, height)
        author_sens = self._pick_rect(self.profile_16_9, "sensitive_progress_bar")
        author_bar = self._pick_rect(self.profile_16_9, key)
        def custom_center(profile):
            value = (profile.get("bar_calibrated_centers") or {}).get(key)
            return value if isinstance(value, (int, float)) and 0 <= value <= 1 else None

        c9, c10 = (custom_center(p) for p in (self.profile_16_9, self.profile_16_10))
        if sens is not None and (c9 is not None or c10 is not None):
            delta = 0.0
            if author_sens is not None and author_bar is not None:
                delta = (author_bar[1] + author_bar[3] - author_sens[1] - author_sens[3]) / 2
            fallback_y = (sens[1] + sens[3]) / 2 + delta
            center = _lerp(c9 if c9 is not None else fallback_y, c10 if c10 is not None else fallback_y,
                           self.blend_weight(width, height))
            bar_h = sens[3] - sens[1]
            top = max(0.0, min(1.0 - bar_h, center - bar_h / 2))
            return [sens[0], top, sens[2], top + bar_h]
        if sens is None or author_sens is None or author_bar is None:
            return self._pick_rect(self.profile_16_10, key) or author_bar
        return [
            sens[0],
            sens[1] + (author_bar[1] - author_sens[1]),
            sens[2],
            sens[3] + (author_bar[3] - author_sens[3]),
        ]

    def template_region(self, key, width=None, height=None):
        return self.rect(key, width, height)

    def points(self, field, width=None, height=None):
        if width is None or height is None:
            width, height = self.window_size()
        p9 = self.profile_16_9.get(field) or []
        p10 = self.profile_16_10.get(field) or []
        if not p9:
            return json.loads(json.dumps(p10))
        if not p10 or len(p9) != len(p10):
            return json.loads(json.dumps(p10 or p9))
        t = self.blend_weight(width, height)
        out = []
        for a, b in zip(p9, p10):
            if _valid_point(a) and _valid_point(b):
                out.append(_lerp_point(a, b, t))
            else:
                out.append(b if _valid_point(b) else a)
        return out

    def scroll_region(self, width=None, height=None):
        if width is None or height is None:
            width, height = self.window_size()
        r9 = self.profile_16_9.get("scroll_region")
        r10 = self.profile_16_10.get("scroll_region")
        if _valid_rect(r9) and _valid_rect(r10):
            return _lerp_rect(r9, r10, self.blend_weight(width, height))
        if _valid_rect(r10):
            return [float(v) for v in r10]
        if _valid_rect(r9):
            return [float(v) for v in r9]
        return None

    def like_pool_fitted_width(self, width=None, height=None):
        """精修环宽随布局保存；只对有精修结果的布局固定使用几何圆心。"""
        first, second = self.profile_16_9, self.profile_16_10
        if self.blend_weight(width, height) >= 0.5:
            first, second = second, first
        for profile in (first, second):
            if self._pick_rect(profile, "like_pool") is not None:
                rw = profile.get("like_pool_fitted_width")
                return float(rw) if isinstance(rw, (int, float)) and 0.05 <= rw <= 0.45 else None
        return None

    def scroll_region_outline(self, width=None, height=None, *, fallback=None):
        """轮廓顶点相对于调速区域外接框；优先取最接近的、有调速框的布局。"""
        first, second = self.profile_16_9, self.profile_16_10
        if self.blend_weight(width, height) >= 0.5:
            first, second = second, first
        outline = fallback
        for profile in (first, second):
            if _valid_rect(profile.get("scroll_region")):
                # 若该布局只保存了矩形，不借用另一个布局的六边形。
                outline = profile.get("scroll_region_outline")
                break
        if isinstance(outline, list) and len(outline) == 6 and all(
            _valid_point(point) and all(isinstance(v, (int, float)) and 0 <= v <= 1 for v in point)
            for point in outline
        ):
            return outline
        return None

    def pull_scroll_action(self, width=None, height=None):
        if width is None or height is None:
            width, height = self.window_size()
        a9 = self.profile_16_9.get("pull_new_experiment_scroll_action") or {}
        a10 = self.profile_16_10.get("pull_new_experiment_scroll_action") or {}
        t = self.blend_weight(width, height)
        if "x" in a9 and "x" in a10 and "y" in a9 and "y" in a10:
            x = _lerp(a9["x"], a10["x"], t)
            y = _lerp(a9["y"], a10["y"], t)
        else:
            src = a10 or a9
            x = float(src.get("x", 0.5))
            y = float(src.get("y", 0.5))
        dist = a10.get("distance_down", a10.get("distance", a9.get("distance_down", a9.get("distance", 0))))
        return {"x": x, "y": y, "distance_down": dist}

    def template_path(self, template_name, width=None, height=None):
        if width is None or height is None:
            width, height = self.window_size()
        primary = "16x10" if self.blend_weight(width, height) >= 0.5 else "16x9"
        secondary = "16x9" if primary == "16x10" else "16x10"
        for name in (primary, secondary):
            path = TEMPLATE_LAYOUT_DIR / name / f"custom_{template_name}.png"
            if path.exists():
                return str(path)
        return None

    def match_scales(self, base_scales, width=None, height=None):
        scale0 = self.resolution_scale(width, height)
        scales = []
        for item in base_scales:
            try:
                scales.append(float(item) * scale0)
            except Exception:
                continue
        if not scales:
            scales = [scale0]
        return scales

    def search_margin(self, base_margin, width=None, height=None):
        scaled = int(round(float(base_margin) * self.resolution_scale(width, height)))
        return max(8, scaled)
