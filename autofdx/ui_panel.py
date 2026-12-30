"""Presentation and navigation for the floating control panel."""

from pathlib import Path
import tkinter as tk
from tkinter import font, ttk
from typing import NamedTuple

from PIL import Image, ImageTk

from .config import APP_VERSION, CALIBRATION_ITEMS, EXPERIMENT_RESET_TEMPLATE, PLAYER_LIST_TEMPLATES
from .ui_theme import (
    ACCENT, AMBER, BG_APP, BG_CARD, BG_SUBCARD, BORDER, FG_MUTED, FONT,
    button, label,
)

CALIBRATION_GROUPS = (
    ("主流程", (
        "start", "finish", "cum2", "cum_single", "sensitive_progress_bar",
        "bar_female", "bar_male", "scroll_area", "special_action_button",
    )),
    ("实验切换", (
        EXPERIMENT_RESET_TEMPLATE, "experiment_selected_flag", "recover_stamina_button", "experiment_switch",
        "body_part_switch", "pull_new_experiment_scroll",
    )),
    ("游戏界面", ("game_pause_menu", "game_settings", *PLAYER_LIST_TEMPLATES)),
    ("自动补充体力", ("stamina_insufficient_icon", "stamina_supplement_button", "use_gel_confirm")),
    ("点赞", ("like_pool", "like1", "like2", "like3", "like4", "like5", "like6")),
)
CALIBRATION_LABELS = dict(CALIBRATION_ITEMS)
_THUMB_SIZE = (44, 30)


class _TemplatePreview(NamedTuple):
    stamp: tuple[Path, int, int]
    original: Image.Image | None
    thumbnail: ImageTk.PhotoImage | None


def _surface(parent, **kwargs):
    return tk.Frame(parent, bg=BG_CARD, highlightbackground=BORDER, highlightthickness=1, **kwargs)


def _shorten(text, max_width, text_font):
    if text_font.measure(text) <= max_width:
        return text
    low, high = 0, len(text)
    while low < high:
        middle = (low + high + 1) // 2
        if text_font.measure(text[:middle] + "…") <= max_width:
            low = middle
        else:
            high = middle - 1
    return text[:low].rstrip() + "…"


class ScrollPanel(tk.Frame):
    def __init__(self, parent):
        super().__init__(parent, bg=BG_CARD)
        self.viewport = tk.Frame(self, bg=BG_CARD)
        self.viewport.pack(fill="both", expand=True)
        self.canvas = tk.Canvas(self.viewport, bg=BG_CARD, highlightthickness=0, width=1, height=1, yscrollincrement=36)
        self.scrollbar = ttk.Scrollbar(self.viewport, orient="vertical", command=self.canvas.yview,
                                       style="Panel.Vertical.TScrollbar")
        self.canvas.configure(yscrollcommand=self.scrollbar.set)
        self.scrollbar.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)
        self.body = tk.Frame(self.canvas, bg=BG_CARD)
        self._window = self.canvas.create_window((0, 0), window=self.body, anchor="nw")
        self.canvas.bind("<Configure>", self._size_content)
        self.body.bind("<Configure>", self._scroll_bounds)
        self._wheel_delta = 0

    def _size_content(self, event):
        self.canvas.itemconfigure(self._window, width=event.width)

    def _scroll_bounds(self, _event):
        self.canvas.configure(scrollregion=self.canvas.bbox(self._window))

    def reset_scroll(self):
        self._wheel_delta = 0
        self.canvas.yview_moveto(0)

    def on_wheel(self, event):
        self._wheel_delta += event.delta
        steps = int(self._wheel_delta / 120)
        if steps:
            self._wheel_delta -= steps * 120
            self.canvas.yview_scroll(-steps, "units")
        return "break"

    def reveal(self, widget):
        if not widget.winfo_ismapped():
            return
        top = widget.winfo_rooty() - self.body.winfo_rooty()
        bottom = top + widget.winfo_height()
        visible_top = self.canvas.canvasy(0)
        visible_height = self.canvas.winfo_height()
        content_height = max(1, self.body.winfo_height())
        if top < visible_top:
            self.canvas.yview_moveto(max(0, top - 24) / content_height)
        elif bottom > visible_top + visible_height:
            self.canvas.yview_moveto(max(0, bottom - visible_height + 24) / content_height)


class CalibrationPage(ScrollPanel):
    def __init__(self, parent, on_item):
        super().__init__(parent)
        self._only_pending = False
        self._done = None
        self._columns = 2
        self._tile_font = font.Font(root=parent, family=FONT, size=10)
        self._title_widths = {key: self._tile_font.measure(s) for key, s in CALIBRATION_LABELS.items()}
        self._min_tile = max(self._title_widths.values()) + 34
        self._previews = {}
        self._preview_window = self._preview_photo = self._preview_job = self._preview_key = None
        self._scroll_fraction = None
        self.canvas.configure(yscrollcommand=self._scroll_changed)
        self.canvas.bind("<Configure>", self._on_width, add="+")
        self.bind("<Unmap>", lambda _event: self.hide_template_preview(), add="+")

        toolbar = tk.Frame(self, bg=BG_CARD)
        toolbar.pack(fill="x", before=self.viewport, padx=12, pady=(10, 4))
        header = tk.Frame(toolbar, bg=BG_CARD)
        header.pack(fill="x", pady=(0, 4))
        label(header, "自定义标定", size=12, bold=True).pack(side="left")
        self._progress_text = label(header, fg=ACCENT, size=9)
        self._progress_text.pack(side="right")
        self._progress = tk.Canvas(toolbar, bg=BG_SUBCARD, width=1, height=4, highlightthickness=0)
        self._fill = self._progress.create_rectangle(0, 0, 0, 4, fill=ACCENT, width=0)
        self._progress.bind("<Configure>", lambda _event: self._draw_progress())
        self._progress.pack(fill="x", pady=(2, 6))
        filters = tk.Frame(toolbar, bg=BG_CARD)
        filters.pack(fill="x")
        self._filter_all = button(filters, "全部", lambda: self._set_filter(False), "FilterSelected.TButton")
        self._filter_pending = button(filters, "待标定 / 待解锁", lambda: self._set_filter(True), "Filter.TButton")
        self._filter_all.pack(side="left", padx=(0, 5))
        self._filter_pending.pack(side="left")
        self._empty = label(self.body, "所有项目均已标定", fg=ACCENT)
        self._groups = []
        self.items = {}
        self._rows = {}
        self._thumbnails = {}
        for title, keys in CALIBRATION_GROUPS:
            group = tk.Frame(self.body, bg=BG_CARD)
            heading = tk.Frame(group, bg=BG_CARD)
            heading.pack(fill="x", pady=(5, 3))
            label(heading, title, size=9, bold=True, fg=FG_MUTED).pack(side="left")
            count = label(heading, size=9, fg=FG_MUTED)
            count.pack(side="right")
            grid = tk.Frame(group, bg=BG_CARD)
            grid.pack(fill="x")
            for key in keys:
                row = tk.Frame(grid, bg=BG_SUBCARD)
                tile = button(row, CALIBRATION_LABELS[key], lambda k=key: on_item(k), "Tile.TButton")
                tile.pack(fill="both", expand=True)
                tile.bind("<FocusIn>", lambda event: self.reveal(event.widget), add="+")
                thumb = tk.Label(row, bg=BG_SUBCARD, bd=0, highlightthickness=0, padx=0, pady=0,
                                 cursor="hand2")
                thumb.bind("<Enter>", lambda _event, k=key: self._schedule_template_preview(k))
                thumb.bind("<Leave>", lambda _event: self.hide_template_preview())
                thumb.bind("<Button-1>", lambda _event, control=tile: self._invoke_tile(control))
                self.items[key] = tile
                self._rows[key] = row
                self._thumbnails[key] = thumb
            self._groups.append((group, grid, count, keys))

    def _on_width(self, event):
        self._fit_columns(event.width)

    def _fit_columns(self, width):
        columns = min(3, max(1, (width - 24) // self._min_tile))
        if columns != self._columns:
            self._columns = columns
            self._layout_tiles()

    def _set_filter(self, only_pending):
        if only_pending == self._only_pending:
            return
        self._only_pending = only_pending
        self._filter_all.configure(style="Filter.TButton" if only_pending else "FilterSelected.TButton")
        self._filter_pending.configure(style="FilterSelected.TButton" if only_pending else "Filter.TButton")
        self._layout_tiles()
        self.reset_scroll()

    def refresh(self, done_map, template_paths=None):
        done = {key for key, _ in CALIBRATION_ITEMS if done_map.get(key)}
        if template_paths is not None:
            self._refresh_thumbnails(done, template_paths)
        if self._done == done:
            return
        self._done = done
        self._progress_text.configure(text=f"{len(done)} / {len(CALIBRATION_ITEMS)} 项已标定")
        self._draw_progress()
        for key, tile in self.items.items():
            locked = key in ("bar_female", "bar_male") and "sensitive_progress_bar" not in done
            status = "先标定敏感进度条" if locked else ("✓ 已标定" if key in done else "· 待标定")
            tile.configure(text=f"{CALIBRATION_LABELS[key]}\n{status}",
                           style="TileDone.TButton" if key in done and not locked else "Tile.TButton")
            tile.state(["disabled"] if locked else ["!disabled"])
        self._layout_tiles()

    def _refresh_thumbnails(self, done, paths):
        changed = False
        for key in set(self._previews) | (done & paths.keys()):
            info = None
            if key in done and key in paths:
                try:
                    path = Path(paths[key])
                    stat = path.stat()
                    info = (path, stat.st_mtime_ns, stat.st_size)
                except (OSError, ValueError):
                    pass
            previous = self._previews.get(key)
            if (previous.stamp if previous else None) == info:
                continue
            changed = True
            if self._preview_key == key:
                self.hide_template_preview()
            thumb = self._thumbnails[key]
            original = photo = None
            if info is not None:
                try:
                    with Image.open(info[0]) as source:
                        original = source.convert("RGBA")
                    resized = original.copy()
                    resized.thumbnail(_THUMB_SIZE, Image.Resampling.LANCZOS)
                    photo = ImageTk.PhotoImage(resized, master=self)
                except (OSError, ValueError, Image.DecompressionBombError):
                    pass
                self._previews[key] = _TemplatePreview(info, original, photo)
            else:
                self._previews.pop(key, None)
            thumb.configure(image=photo if photo is not None else "")
            if photo is None:
                thumb.pack_forget()
            else:
                thumb.pack(side="right", before=self.items[key], padx=(3, 5))
        if changed:
            self._min_tile = max(
                title_width + 34 + (self._previews[key].thumbnail.width() + 8
                                    if key in self._previews and self._previews[key].thumbnail else 0)
                for key, title_width in self._title_widths.items()
            )
            self._fit_columns(self.canvas.winfo_width())

    def _invoke_tile(self, tile):
        self.hide_template_preview()
        tile.invoke()

    def _scroll_changed(self, first, last):
        fraction = (first, last)
        if fraction != self._scroll_fraction:
            self._scroll_fraction = fraction
            self.hide_template_preview()
        self.scrollbar.set(first, last)

    def hide_template_preview(self):
        if self._preview_job is not None:
            self.after_cancel(self._preview_job)
            self._preview_job = None
        if self._preview_window is not None:
            self._preview_window.destroy()
            self._preview_window = None
        self._preview_photo = self._preview_key = None

    def _schedule_template_preview(self, key):
        self.hide_template_preview()
        if key in self._previews and self._previews[key].thumbnail is not None:
            self._preview_key = key
            self._preview_job = self.after(250, self._show_template_preview, key)

    def _show_template_preview(self, key):
        self._preview_job = None
        thumb = self._thumbnails[key]
        preview = self._previews.get(key)
        if key != self._preview_key or preview is None or preview.original is None or not thumb.winfo_ismapped():
            return
        sx, sy = self.winfo_vrootx(), self.winfo_vrooty()
        sw, sh = self.winfo_vrootwidth(), self.winfo_vrootheight()
        original = preview.original
        scale = min(4.0, min(480, max(1, sw - 30)) / original.width,
                    min(320, max(1, sh - 56)) / original.height)
        size = max(1, round(original.width * scale)), max(1, round(original.height * scale))
        image = original.resize(size, Image.Resampling.NEAREST if scale >= 1 else Image.Resampling.LANCZOS)
        popup = self._preview_window = tk.Toplevel(self)
        popup.withdraw()
        popup.overrideredirect(True)
        popup.transient(self.winfo_toplevel())
        popup.attributes("-topmost", True)
        card = _surface(popup, padx=7, pady=6)
        card.pack()
        label(card, f"{CALIBRATION_LABELS[key]} · {original.width}×{original.height}",
              size=9, fg=FG_MUTED).pack(anchor="w", pady=(0, 4))
        self._preview_photo = ImageTk.PhotoImage(image, master=popup)
        tk.Label(card, image=self._preview_photo, bg=BG_APP, bd=0).pack()
        popup.update_idletasks()
        if self._preview_window is not popup:
            return
        w, h = popup.winfo_reqwidth(), popup.winfo_reqheight()
        tx, ty = thumb.winfo_rootx(), thumb.winfo_rooty()
        x, y = tx + thumb.winfo_width() + 7, ty
        if x + w > sx + sw:
            x = tx - w - 7
        if x < sx:
            x = max(sx, min(tx, sx + sw - w))
            y = ty + thumb.winfo_height() + 7
            if y + h > sy + sh:
                y = ty - h - 7
        y = max(sy, min(y, sy + sh - h))
        popup.geometry(f"+{x}+{y}")
        popup.deiconify()

    def _draw_progress(self):
        fill_width = int(self._progress.winfo_width() * len(self._done or ()) / len(CALIBRATION_ITEMS))
        self._progress.coords(self._fill, 0, 0, fill_width, 4)

    def _layout_tiles(self):
        if self._done is None:
            return
        self.hide_template_preview()
        self._empty.pack_forget()
        visible_groups = 0
        for group, grid, count, keys in self._groups:
            group.pack_forget()
            for key in keys:
                self._rows[key].grid_forget()
            visible_keys = [key for key in keys if not self._only_pending or key not in self._done]
            if not visible_keys:
                continue
            group.pack(fill="x", padx=12, pady=(0, 5))
            visible_groups += 1
            count.configure(text=f"{sum(key in self._done for key in keys)} / {len(keys)}")
            for col in range(3):
                grid.columnconfigure(col, weight=int(col < self._columns), uniform="tiles" if col < self._columns else "")
            for i, key in enumerate(visible_keys):
                row, col = divmod(i, self._columns)
                self._rows[key].grid(row=row, column=col, sticky="nsew", padx=(0, 5), pady=(0, 5))
        if not visible_groups:
            self._empty.pack(fill="x", pady=24)


class SettingsPage(ScrollPanel):
    def __init__(self, parent):
        super().__init__(parent)
        self.descriptions = []
        self.canvas.bind("<Configure>", self._rewrap, add="+")
        self.header = tk.Frame(self, bg=BG_CARD)
        self.header.pack(fill="x", before=self.viewport, padx=12, pady=(8, 3))
        label(self.header, "设置", size=12, bold=True).pack(side="left")

    def add_updates(self, on_check):
        control = button(self.header, "检查更新", on_check, "Filter.TButton")
        control.pack(side="right")
        label(self.header, APP_VERSION, size=9, fg=FG_MUTED).pack(side="right", padx=(4, 8))
        return control

    def section(self, title):
        label(self.body, title, size=9, bold=True, fg=ACCENT).pack(anchor="w", padx=12, pady=(9, 3))

    def option(self, text, hint, variable, command):
        row = tk.Frame(self.body, bg=BG_CARD)
        row.pack(fill="x", padx=12, pady=(0, 3))
        control = ttk.Checkbutton(row, text=f"  {text}", variable=variable, command=command,
                                  style="Switch.TCheckbutton", cursor="hand2")
        control.pack(anchor="w")
        control.bind("<FocusIn>", lambda _event: self.reveal(row), add="+")
        description = label(row, hint, size=9, fg=FG_MUTED, justify="left")
        description.pack(anchor="w", padx=(37, 0), pady=(0, 4))
        self.descriptions.append(description)
        return control

    def _rewrap(self, event):
        for description in self.descriptions:
            description.configure(wraplength=max(1, event.width - 68))


class ControlPanel:
    def __init__(self, root, *, pause, exit_app, restart_app, toggle_pin, select_page, trigger_item,
                 force_like, force_like_var, preview=None):
        self.root = root
        self.page = None
        self.frame = tk.Frame(root, bg=BG_APP, padx=12, pady=8,
                              highlightbackground=BORDER, highlightthickness=1)
        self.frame.pack(fill="both", expand=True)

        title = tk.Frame(self.frame, bg=BG_APP)
        title.pack(fill="x", pady=(0, 7))
        mark = label(title, "◈", fg=ACCENT, size=16)
        mark.pack(side="left", padx=(1, 7))
        brand = label(title, "autoFDX", size=13, bold=True)
        brand.pack(side="left")
        subtitle = label(title, "悬浮控制台", size=9, fg=FG_MUTED)
        subtitle.pack(side="left", padx=(8, 0))
        self.drag_widgets = (title, mark, brand, subtitle)
        button(title, "✕", exit_app, "Close.TButton", width=2).pack(side="right")
        self.pin_button = button(title, "置顶中", toggle_pin, "Quiet.TButton", width=7)
        self.pin_button.pack(side="right", padx=(0, 6))
        self.restart_button = button(title, "重启", restart_app, "Quiet.TButton")
        self.restart_button.pack(side="right", padx=(0, 6))
        self.title = title

        status = _surface(self.frame, padx=10, pady=6)
        status.pack(fill="x", pady=(0, 8))
        top = tk.Frame(status, bg=BG_CARD)
        top.pack(fill="x")
        self.run_badge = label(top, size=9, bold=True, padx=6, pady=2)
        self.run_badge.pack(side="left")
        self.scene_label = label(top, size=9, fg=FG_MUTED, anchor="w", width=1)
        self.scene_label.pack(side="left", padx=(8, 3), fill="x", expand=True)
        self.details_button = button(top, "详情", self._show_details, "Filter.TButton")
        self.details_button.pack(side="right")
        line = tk.Frame(status, bg=BG_CARD)
        line.pack(fill="x", pady=(4, 0))
        label(line, "当前流程", size=9, fg=FG_MUTED).pack(side="left", padx=(0, 8))
        self.flow_label = label(line, size=10, anchor="w", width=1)
        self.flow_label.pack(side="left", fill="x", expand=True)
        self.status = status
        self._flow_font = font.Font(root=root, family=FONT, size=10)
        self._scene_font = font.Font(root=root, family=FONT, size=9)
        self._flow_text = ""
        self._scene_text = ""
        self._detail_text = tk.StringVar(master=root)
        self._detail_window = None
        self._paused = None
        self.flow_label.bind("<Configure>", lambda _event: self._draw_status_lines(), add="+")
        self.scene_label.bind("<Configure>", lambda _event: self._draw_status_lines(), add="+")

        actions = tk.Frame(self.frame, bg=BG_APP)
        actions.pack(fill="x")
        for col, weight in enumerate((2, 1, 1)):
            actions.columnconfigure(col, weight=weight, uniform="actions")
        self.pause_button = button(actions, "继续运行  ·  F1", pause, "Primary.TButton")
        self.calibration_button = button(actions, "自定义标定", lambda: select_page("calibration"))
        self.settings_button = button(actions, "设置", lambda: select_page("settings"))
        self.pause_button.grid(row=0, column=0, sticky="ew", padx=(0, 6))
        self.calibration_button.grid(row=0, column=1, sticky="ew", padx=(0, 6))
        self.settings_button.grid(row=0, column=2, sticky="ew")
        self.actions = actions

        footer = tk.Frame(self.frame, bg=BG_APP)
        footer.pack(fill="x", pady=(3, 0))
        self.force_like = ttk.Checkbutton(footer, text="  下次结束后点赞  ·  F3", variable=force_like_var,
                                          command=force_like, style="Quick.TCheckbutton", cursor="hand2")
        self.force_like.pack(side="left")
        self.preview_button = button(footer, "标定预览  ·  F12", preview, "Quiet.TButton")
        self.preview_button.pack(side="right", padx=(4, 0))
        self.footer = footer

        self.drawer = _surface(self.frame)
        self.calibration = CalibrationPage(self.drawer, trigger_item)
        self.settings = SettingsPage(self.drawer)
        self.pages = {"calibration": self.calibration, "settings": self.settings}
        self.grip_row = tk.Frame(self.frame, bg=BG_APP)
        self.grip_row.pack(side="bottom", fill="x")
        self.grip = tk.Canvas(self.grip_row, width=17, height=10, bg=BG_APP, highlightthickness=0)
        self.grip.pack(side="right")
        for offset in (0, 4, 8):
            self.grip.create_line(5 + offset, 9, 14, offset, fill="#7f93aa")
        self.root.bind("<MouseWheel>", self._on_wheel, add="+")

    def set_pin(self, pinned):
        self.pin_button.configure(text="置顶中" if pinned else "置顶",
                                  style="Selected.TButton" if pinned else "Quiet.TButton")
        for widget in self.drag_widgets:
            widget.configure(cursor="arrow" if pinned else "fleur")

    def set_status(self, paused, flow, scene):
        if paused != self._paused:
            self._paused = paused
            self.run_badge.configure(text="●  已暂停" if paused else "●  运行中",
                                     fg=AMBER if paused else ACCENT, bg="#3b3024" if paused else "#203c3b")
            self.pause_button.configure(text="继续运行  ·  F1" if paused else "暂停运行  ·  F1",
                                        style="Primary.TButton" if paused else "Panel.TButton")
        if (flow, scene) != (self._flow_text, self._scene_text):
            self._flow_text, self._scene_text = flow, scene
            self._draw_status_lines()
        detail = f"{'已暂停' if paused else '运行中'}  ／  当前阶段：{scene}\n\n{flow}"
        if self._detail_window is not None and detail != self._detail_text.get():
            self._detail_text.set(detail)

    def _draw_status_lines(self):
        flow_width = max(1, self.flow_label.winfo_width() - 3)
        scene_width = max(1, self.scene_label.winfo_width() - 3)
        self.flow_label.configure(text=_shorten(self._flow_text, flow_width, self._flow_font))
        self.scene_label.configure(text=_shorten(f"阶段：{self._scene_text}", scene_width, self._scene_font))

    def _show_details(self):
        if self._detail_window is not None:
            self._detail_window.lift()
            return
        top = self._detail_window = tk.Toplevel(self.root)
        top.title("运行详情")
        top.configure(bg=BG_CARD)
        top.transient(self.root)
        top.attributes("-topmost", True)
        top.minsize(360, 140)
        label(top, "运行详情", size=13, bold=True).pack(anchor="w", padx=14, pady=(12, 4))
        detail = label(top, textvariable=self._detail_text, justify="left", anchor="nw", wraplength=386)
        detail.pack(fill="both", expand=True, padx=14, pady=(0, 8))
        top.bind("<Configure>", lambda event: detail.configure(wraplength=max(1, event.width - 28))
                 if event.widget is top else None, add="+")
        top.geometry("420x180")

        def close():
            self._detail_window = None
            top.destroy()

        button(top, "关闭", close).pack(anchor="e", padx=14, pady=(0, 10))
        top.protocol("WM_DELETE_WINDOW", close)
        top.bind("<Escape>", lambda _event: close())
        top.focus_set()
        self.set_status(self._paused, self._flow_text, self._scene_text)

    def close_details(self):
        if self._detail_window is not None:
            self._detail_window.destroy()
            self._detail_window = None

    def show_page(self, page):
        if self.page == page:
            return
        if self.page is not None:
            if self.page == "calibration":
                self.calibration.hide_template_preview()
            self.pages[self.page].pack_forget()
        self.page = page
        self.calibration_button.configure(style="Selected.TButton" if page == "calibration" else "Panel.TButton")
        self.settings_button.configure(style="Selected.TButton" if page == "settings" else "Panel.TButton")
        if page is None:
            self.drawer.pack_forget()
        else:
            self.drawer.pack(fill="both", expand=True, pady=(5, 2))
            self.pages[page].pack(fill="both", expand=True, padx=4, pady=3)

    def _on_wheel(self, event):
        if self.page is None:
            return None
        active = self.pages[self.page]
        widget = self.root.winfo_containing(event.x_root, event.y_root)
        while widget is not None:
            if widget is active:
                return active.on_wheel(event)
            widget = widget.master
        return None

    def compact_height(self):
        return (
            2 * (int(self.frame.cget("pady")) + int(self.frame.cget("highlightthickness")))
            + self.title.winfo_reqheight() + 7
            + self.status.winfo_reqheight() + 8
            + self.actions.winfo_reqheight()
            + self.footer.winfo_reqheight() + 3
            + self.grip_row.winfo_reqheight()
        )

    def minimum_width(self):
        pad = 2 * (int(self.frame.cget("padx")) + int(self.frame.cget("highlightthickness")))
        return pad + max(widget.winfo_reqwidth() for widget in (self.title, self.actions, self.footer))
