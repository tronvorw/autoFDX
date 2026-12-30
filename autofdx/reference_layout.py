"""
参考布局：作者在 2560×1440（16:9）上完成的标定，换算到其他用户的游戏窗口。

坐标全部是相对游戏窗口的归一化值（0~1）。分辨率不同但比例相同（如 1080p、4K）时，
归一化位置可以直接套用。比例不同时，把 16:9 参考画面按「内接」放进用户窗口
（更宽则左右留边，更高则上下留边），再映射框和点。

这里只预放标定框。用户确认后，现有保存流程才写入坐标并截取该用户自己的模板图。
作者未标定的项（单高潮、体力不足图标、独立体力补充、使用凝胶确认）不在此列。
"""

REF_WIDTH = 2560
REF_HEIGHT = 1440
REF_ASPECT = REF_WIDTH / REF_HEIGHT
# 与 16:9 相差在此以内视为同比例（覆盖 1366×768 这类接近 16:9 的窗口）。
ASPECT_MATCH_TOLERANCE = 0.015

# 「拉出新实验滚动」的向下档位。滚轮档位不随分辨率缩放，作为待确认的默认值。
REFERENCE_PULL_DISTANCE_DOWN = 100.0

# 仅收录作者 calibration_done=true 的项。点位项存为零面积矩形 [x, y, x, y]。
REFERENCE_RECTS = {
    "start": [0.205078125, 0.8277777777777777, 0.232421875, 0.8673611111111111],
    "cum2": [0.203515625, 0.7291666666666666, 0.250390625, 0.78125],
    "finish": [0.204296875, 0.8284722222222223, 0.23359375, 0.8652777777777778],
    "experiment_selected_flag": [0.6125, 0.6548611111111111, 0.625, 0.6791666666666667],
    "recover_stamina_button": [0.15859375, 0.7652777777777777, 0.16875, 0.7840277777777778],
    "sensitive_progress_bar": [0.069140625, 0.73125, 0.184765625, 0.7381944444444445],
    "special_action_button": [0.178125, 0.66875, 0.190625, 0.6916666666666667],
    "pull_new_experiment_scroll": [0.8578125, 0.19583333333333333, 0.8578125, 0.19583333333333333],
    "experiment_switch": [0.487890625, 0.2826388888888889, 0.803515625, 0.78125],
    "body_part_switch": [0.15, 0.7381944444444445, 0.3390625, 0.7854166666666667],
    "bar_female": [0.069140625, 0.7506944444444444, 0.184765625, 0.7576388888888889],
    "bar_male": [0.069140625, 0.84375, 0.184765625, 0.8506944444444444],
    "scroll_area": [0.9390625, 0.9055555555555556, 0.966796875, 0.9395833333333333],
    "like1": [0.158984375, 0.18263888888888888, 0.158984375, 0.18263888888888888],
    "like2": [0.163671875, 0.28125, 0.163671875, 0.28125],
    "like3": [0.1625, 0.3451388888888889, 0.1625, 0.3451388888888889],
    "like4": [0.0640625, 0.22152777777777777, 0.0640625, 0.22152777777777777],
    "like5": [0.065234375, 0.28958333333333336, 0.065234375, 0.28958333333333336],
    "like6": [0.062890625, 0.35625, 0.062890625, 0.35625],
    "like_pool": [0.9, 0.025, 0.998828125, 0.07847222222222222],
}


def has_reference(item_key):
    return item_key in REFERENCE_RECTS


def aspects_match(user_w, user_h):
    user_w = max(1, int(user_w))
    user_h = max(1, int(user_h))
    user_aspect = user_w / float(user_h)
    return abs(user_aspect - REF_ASPECT) / REF_ASPECT <= ASPECT_MATCH_TOLERANCE


def adapt_norm_xy(nx, ny, user_w, user_h):
    """
    把参考布局上的归一化点映射到用户游戏窗口。
    同比例：原样返回。不同比例：16:9 画面内接进用户窗口后再取值。
    """
    user_w = max(1, int(user_w))
    user_h = max(1, int(user_h))
    nx = float(nx)
    ny = float(ny)
    if aspects_match(user_w, user_h):
        return _clamp01(nx), _clamp01(ny)

    user_aspect = user_w / float(user_h)
    if user_aspect > REF_ASPECT:
        content_w = user_h * REF_ASPECT
        offset_x = (user_w - content_w) / 2.0
        x = offset_x + nx * content_w
        y = ny * user_h
    else:
        content_h = user_w / REF_ASPECT
        offset_y = (user_h - content_h) / 2.0
        x = nx * user_w
        y = offset_y + ny * content_h
    return _clamp01(x / user_w), _clamp01(y / user_h)


def adapt_norm_rect(rect, user_w, user_h):
    x1, y1 = adapt_norm_xy(rect[0], rect[1], user_w, user_h)
    x2, y2 = adapt_norm_xy(rect[2], rect[3], user_w, user_h)
    return [x1, y1, x2, y2]


def reference_rect_for(item_key, user_w, user_h):
    rect = REFERENCE_RECTS.get(item_key)
    if rect is None:
        return None
    return adapt_norm_rect(rect, user_w, user_h)


def norm_rect_to_pixels(rect, width, height):
    return [
        int(round(float(rect[0]) * width)),
        int(round(float(rect[1]) * height)),
        int(round(float(rect[2]) * width)),
        int(round(float(rect[3]) * height)),
    ]


def layout_adapt_note(user_w, user_h):
    user_w = max(1, int(user_w))
    user_h = max(1, int(user_h))
    if aspects_match(user_w, user_h):
        fitted = f"与当前 {user_w}×{user_h} 比例一致，已直接套用"
    else:
        fitted = f"已从 16:9 内接到当前 {user_w}×{user_h}"
    return f"参考位置（{REF_WIDTH}×{REF_HEIGHT}）{fitted}。请确认框住目标后再保存，才会写入坐标并截取模板"


def _clamp01(value):
    return max(0.0, min(1.0, float(value)))
