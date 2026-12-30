"""带时间戳和事件码的中文控制台日志。"""

from datetime import datetime

from . import log_codes as C
from .config import CALIBRATION_ITEMS

_TEMPLATE_LABELS = dict(CALIBRATION_ITEMS)


def _ts():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _fmt(value):
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "是" if value else "否"
    if isinstance(value, float):
        return f"{value:.3f}".rstrip("0").rstrip(".")
    if isinstance(value, (list, tuple)):
        return "[" + "，".join(_fmt(v) for v in value) + "]"
    return str(value).replace("\r", r"\r").replace("\n", r"\n")


def _format_event(code, fields):
    title = C.LOG_HINTS.get(code, code)
    if code == C.MV002 and fields.get("reason") is None:
        title = "开始移动视角部署"
    text = f"{title}（{code}）" if title != code else code
    details = []
    for key, value in fields.items():
        if value is None:
            continue
        if code == C.ST000 and key == "msg":
            details.append(_fmt(value))
            continue
        label, unit = C.FIELD_OVERRIDES.get(
            (code, key), (C.FIELD_LABELS.get(key, key), C.FIELD_UNITS.get(key, ""))
        )
        options = _TEMPLATE_LABELS if key == "tpl" else C.FIELD_VALUES.get(key, {})
        translated = options.get(value, value) if isinstance(value, (str, int)) else value
        if key in ("reason", "action", "kind") and translated != value:
            if code != C.HK002 or value != "resume":
                details.append(_fmt(translated))
        else:
            formatted = _fmt(translated)
            details.append(f"{label}：{formatted} {unit}" if unit else f"{label}：{formatted}")
    return f"{text}｜{'；'.join(details)}" if details else text


def log(code, /, **fields):
    """打印一行：[时间] 中文事件（事件码）｜详细信息。"""
    print(f"\n[{_ts()}] {_format_event(code, fields)}")


def log_debug(enabled, code, /, **fields):
    if enabled:
        log(code, **fields)


def log_status(text):
    """主流程状态行。"""
    log(C.ST000, msg=text)


def hint(code):
    """返回错误码说明（供文档/调试，不打印）。"""
    return C.LOG_HINTS.get(code, "")
