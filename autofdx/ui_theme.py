"""Shared Tk styles for the floating console and its dialogs."""

import tkinter as tk
from tkinter import ttk

BG_APP = "#11161e"
BG_CARD = "#1a222e"
BG_SUBCARD = "#222d3a"
BORDER = "#303d4e"
FG_MAIN = "#edf3fa"
FG_MUTED = "#a9b8cb"
FG_DISABLED = "#7f8da0"
ACCENT = "#77e3d4"
ACCENT_HOVER = "#a1f4e7"
ACCENT_INK = "#102925"
AMBER = "#ffd38f"
BTN_BG = "#263343"
BTN_HOVER = "#344559"
BTN_DANGER = "#713b46"
FONT = "Microsoft YaHei UI"


def install_icon(root):
    icons = []
    for size in (32, 16):
        image = tk.PhotoImage(master=root, width=size, height=size)
        image.put(BG_APP, to=(0, 0, size, size))
        center = (size - 1) / 2
        pixels = []
        for y in range(size):
            row = []
            for x in range(size):
                distance = abs(x - center) + abs(y - center)
                ring = size * 0.26 <= distance <= size * 0.38
                row.append(ACCENT if ring or distance <= size * 0.10 else BG_APP)
            pixels.append("{" + " ".join(row) + "}")
        image.put(" ".join(pixels))
        icons.append(image)
    root.iconphoto(True, *icons)


def install_theme(root):
    style = ttk.Style(root)
    style.theme_use("clam")

    def button(name, bg, hover, ink=FG_MAIN, border=None, padding=(12, 6), font=(FONT, 10)):
        edge = border or bg
        style.configure(
            name, background=bg, bordercolor=edge, lightcolor=bg, darkcolor=bg,
            foreground=ink, padding=padding, font=font, focuscolor=ink, relief="flat", width=0,
        )
        style.map(
            name,
            background=[("disabled", BG_CARD), ("pressed", hover), ("active", hover)],
            lightcolor=[("disabled", BG_CARD), ("active", hover)],
            darkcolor=[("disabled", BG_CARD), ("active", hover)],
            bordercolor=[("focus", ACCENT), ("active", hover)],
            foreground=[("disabled", FG_DISABLED)],
        )

    button("Panel.TButton", BTN_BG, BTN_HOVER, border=BORDER)
    button("Primary.TButton", ACCENT, ACCENT_HOVER, ACCENT_INK, font=(FONT, 10, "bold"))
    button("Quiet.TButton", BG_APP, BTN_BG, FG_MUTED, padding=(9, 4))
    button("Close.TButton", BG_APP, BTN_DANGER, FG_MAIN, padding=(8, 4))
    button("Selected.TButton", "#203d40", "#2b5052", ACCENT, border="#47746f")
    button("Filter.TButton", BG_CARD, BTN_HOVER, FG_MUTED, padding=(8, 3))
    button("FilterSelected.TButton", "#203d40", "#2b5052", ACCENT, border="#47746f", padding=(8, 3))
    button("Tile.TButton", BG_SUBCARD, BTN_HOVER, border=BORDER, padding=(10, 5))
    button("TileDone.TButton", "#203438", "#2b474a", "#b8eee6", padding=(10, 5))
    for name in ("Tile.TButton", "TileDone.TButton"):
        style.configure(name, anchor="w", justify="left")

    def switch_image(on, disabled):
        image = tk.PhotoImage(master=root, width=30, height=16)
        track = ACCENT if on and not disabled else ("#394758" if disabled else "#516277")
        center = 22 if on else 8
        thumb = ACCENT_INK if on and not disabled else (FG_DISABLED if disabled else FG_MAIN)
        for y in range(16):
            inset = max(0, 7 - int((56.25 - (y - 7.5) ** 2) ** 0.5))
            image.put(track, to=(inset, y, 30 - inset, y + 1))
            if 3 <= y <= 12:
                span = int((25 - (y - 7.5) ** 2) ** 0.5)
                image.put(thumb, to=(center - span, y, center + span + 1, y + 1))
        return image

    off, on, off_disabled, on_disabled = [
        switch_image(checked, disabled)
        for disabled in (False, True) for checked in (False, True)
    ]
    root._switch_images = (off, on, off_disabled, on_disabled)
    style.element_create("PanelSwitch.indicator", "image", off,
                         ("disabled selected", on_disabled), ("disabled", off_disabled), ("selected", on))
    for name, bg in (("Switch.TCheckbutton", BG_CARD), ("Quick.TCheckbutton", BG_APP)):
        style.layout(name, [
            ("Checkbutton.padding", {"sticky": "nswe", "children": [
                ("PanelSwitch.indicator", {"side": "left", "sticky": ""}),
                ("Checkbutton.focus", {"side": "left", "sticky": "w", "children": [
                    ("Checkbutton.label", {"sticky": "nswe"}),
                ]}),
            ]}),
        ])
        style.configure(name, background=bg, foreground=FG_MAIN, focuscolor=ACCENT, font=(FONT, 10), padding=(3, 5))
        style.map(name, background=[("active", bg)], foreground=[("disabled", FG_DISABLED)])
    style.configure("Dialog.TCheckbutton", background=BG_CARD, foreground=FG_MAIN, padding=(4, 4), font=(FONT, 10))
    style.map("Dialog.TCheckbutton", background=[("active", BG_SUBCARD)], indicatorcolor=[("selected", ACCENT)])
    style.configure("Panel.Vertical.TScrollbar", background=BTN_BG, troughcolor=BG_CARD,
                    bordercolor=BG_CARD, lightcolor=BTN_BG, darkcolor=BTN_BG, arrowcolor=FG_MUTED, width=11)


def label(parent, text="", *, size=10, bold=False, fg=FG_MAIN, bg=None, **kwargs):
    return tk.Label(parent, text=text, fg=fg, bg=bg or parent.cget("bg"),
                    font=(FONT, size, "bold" if bold else "normal"), **kwargs)


def button(parent, text, command, style="Panel.TButton", **kwargs):
    return ttk.Button(parent, text=text, command=command, style=style, cursor="hand2", **kwargs)
