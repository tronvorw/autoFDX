"""从同一帧的证据判断当前场景；不在分类器里发送输入。"""

from enum import Enum

from .config import EXPERIMENT_RESET_TEMPLATE


class Scene(Enum):
    UNKNOWN = "未确认"
    HOME = "主页面"
    PANEL = "实验选择面板"
    PREVIEW = "已选定 · 待部署"
    DEPLOYED = "已部署 · 阶段未确认"
    READY = "已部署 · 待开始"
    RUNNING = "实验进行中 · 等待高潮"
    CLIMAX = "待点击高潮"
    PLAYBACK = "等待播片"
    FINISHED = "实验结束 · 待再来一次"
    MENU = "游戏暂停菜单"
    SETTINGS = "游戏设置"
    STAMINA = "体力界面"


CLIMAX_TEMPLATES = frozenset(("cum1", "cum2", "cum_single"))
BLOCKING_SCENES = frozenset((Scene.MENU, Scene.SETTINGS, Scene.STAMINA))


def classify_scene(matched, *, like_pool=False, progress=False, after_climax=False):
    """可操作的正向证据优先；仅凭缺少按钮不能断定正在播片。"""
    if "game_settings" in matched:
        return Scene.SETTINGS
    if "game_pause_menu" in matched:
        return Scene.MENU
    if "stamina_supplement_button" in matched and not (CLIMAX_TEMPLATES & matched):
        return Scene.STAMINA
    if EXPERIMENT_RESET_TEMPLATE in matched:
        return Scene.PANEL
    if CLIMAX_TEMPLATES & matched:
        return Scene.CLIMAX
    if progress and "special_action_button" in matched:
        return Scene.RUNNING
    if "finish" in matched:
        return Scene.FINISHED
    if "start" in matched:
        return Scene.READY
    if "experiment_selected_flag" in matched and not (
        progress or "recover_stamina_button" in matched or "special_action_button" in matched
    ):
        return Scene.PREVIEW
    if progress and after_climax:
        return Scene.PLAYBACK
    if progress or "recover_stamina_button" in matched:
        return Scene.DEPLOYED
    if like_pool and not matched:
        return Scene.HOME
    return Scene.UNKNOWN


_CONDITIONS = {
    Scene.UNKNOWN: "未得到能确认阶段的画面特征",
    Scene.HOME: "赞池可见，未检测到其他场景标志",
    Scene.PANEL: "实验重置按钮可见",
    Scene.PREVIEW: "实验选定标志可见",
    Scene.READY: "开始按钮可见",
    Scene.RUNNING: "进度条和特殊动作按钮均可见",
    Scene.CLIMAX: "高潮按钮可见",
    Scene.PLAYBACK: "已点击高潮，进度条仍可见，未出现下一步按钮",
    Scene.FINISHED: "再来一次按钮可见",
    Scene.MENU: "游戏暂停菜单标志可见",
    Scene.SETTINGS: "游戏设置页标志可见",
    Scene.STAMINA: "补充体力按钮可见",
}


def describe_scene(scene, matched, *, rejected=False):
    """返回悬浮窗阶段和可直接写入日志的判定原因。"""
    if rejected and scene is Scene.READY:
        return "已部署 · 不符合规则", "部署验收时未同时识别开始与恢复体力按钮"
    if scene is Scene.DEPLOYED:
        condition = "恢复体力按钮可见" if "recover_stamina_button" in matched else "进度条可见"
        return scene.value, condition
    return scene.value, _CONDITIONS[scene]
