"""HB 看板裁剪为表格查询，并把根绝对引用改成带前缀的地址。

前缀是浏览器看到的地址（web 经 `X-Forwarded-Prefix` 告知，如 `/rubiksql/console`），
不是引擎自己的挂载点；每个前缀一份改写后的 UI 树，首次出现时生成并缓存。
"""

from __future__ import annotations

import atexit
import re
import shutil
import tempfile
from collections import OrderedDict
from pathlib import Path

CONSOLE_PREFIX = "/console"
PREFIX_PATTERN = re.compile(r"^(/[A-Za-z0-9._-]+)+$")
MAX_PREFIXES = 8

# UI 树里根绝对引用的封闭集合；升级 HB 后由 test_console_ui 校验集合没变
ROOTS = ("api/", "assets/", "js/", "styles.css", "codemirror.css")
TEXT_SUFFIXES = {".html", ".css", ".js"}

_PATTERN = re.compile(r"""(?P<lead>["'`(])/(?P<root>""" + "|".join(re.escape(r) for r in ROOTS) + ")")


def normalize_prefix(raw: str | None) -> str:
    """转发头 → 前缀：合法就用，否则回到 `/console`（直连引擎时就是它）。"""
    value = (raw or "").strip().rstrip("/")
    return value if value and len(value) <= 200 and PREFIX_PATTERN.match(value) else CONSOLE_PREFIX


def prefix_ui_text(text: str, prefix: str = CONSOLE_PREFIX) -> str:
    """只改「引号 / 反引号 / `(` 后紧跟五种根之一」的引用；裸 `"/"` 与其他路径不动。"""
    return _PATTERN.sub(lambda m: f"{m.group('lead')}{prefix}/{m.group('root')}", text)


def ui_dir() -> Path:
    from heavenbase.dashboard.assets import gui_file

    index = gui_file("ui", "index.html")
    if not index.is_file():
        raise FileNotFoundError(f"HeavenBase 看板 UI 不存在：{index}")
    return index.parent


def data_browser_ui(text: str, relative_path: str) -> str:
    """裁剪复制后的 HB UI：保留表格、语言和主题，不修改 vendored wheel。"""
    if relative_path == "index.html":
        text = text.replace("<title>HeavenBase</title>", "<title>数据查询</title>")
        text = re.sub(r'<link rel="(?:icon|apple-touch-icon)"[^>]*>\n?', "", text)
        text = text.replace('<div class="boot-logo" aria-hidden="true"></div>', "")
    elif relative_path == "js/app.js":
        rail = ('rail.replaceChildren(navBtn("data", "table", t("Data browser")), el("div.spacer"), '
                'iconBtn("globe", t("Language: {name}", { name: currentLang() === "en" ? "English" : "中文" }), cycleLang), '
                'themeSeg?.node ?? buildThemeSeg());')
        text, count = re.subn(r'rail\.replaceChildren\([^\n]+', rail, text)
        if count != 1:
            raise ValueError("HB 看板导航结构已变化，需要更新数据查询页适配")
        text = text.replace('route: location.hash.replace(/^#\\/?/, "") || "data",', 'route: "data",')
        text = text.replace('state.route = route;', 'state.route = "data";')
        text = text.replace('state.route = route.split("/")[0] ?? "data";', 'state.route = "data";')
        text = text.replace('    setupShortcuts();', '').replace('    mountAssistant(state);', '')
    elif relative_path == "js/view_data.js":
        text = text.replace('label: spec.id,', 'label: spec.name || spec.id,')
        text = re.sub(r'\s+trailingAction: \{\s+label: t\("Remove \{name\}"[\s\S]*?onclick: \(\) => confirmRemoveWorkspace\(state, spec\),\s+\},', '', text)
        text = text.replace('t("No registered workspaces — run hb setup")', '"尚无可查询的知识库，请先在管理后台完成数据库初始化"')
    elif relative_path == "js/api.js":
        text = text.replace(
            "async function request(method, path, guard, body, signal) {",
            'let workspaceId = sessionStorage.getItem("rubik-console-workspace") || "";\n'
            "async function request(method, path, guard, body, signal) {",
        )
        text = text.replace(
            "    const options = { method, headers };",
            '    if (workspaceId && path !== "/api/workspace/open") headers.set("X-RubikSQL-Workspace", workspaceId);\n'
            "    const options = { method, headers };",
        )
        text = text.replace(
            "    return data;\n}\nfunction qs(",
            '    if (path === "/api/workspace/open" && typeof data.ws_id === "string") {\n'
            "        workspaceId = data.ws_id;\n"
            '        sessionStorage.setItem("rubik-console-workspace", workspaceId);\n'
            "    }\n"
            "    return data;\n}\nfunction qs(",
        )
    return text


def build_prefixed_ui(source: Path | None = None, prefix: str = CONSOLE_PREFIX) -> Path:
    """复制 UI 树到临时目录并改写文本文件；进程退出时删除。"""
    src = source or ui_dir()
    dest = Path(tempfile.mkdtemp(prefix="rubik-console-ui-"))
    atexit.register(shutil.rmtree, dest, True)
    for path in src.rglob("*"):
        rel = path.relative_to(src)
        target = dest / rel
        if path.is_dir():
            target.mkdir(parents=True, exist_ok=True)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix in TEXT_SUFFIXES:
            text = data_browser_ui(path.read_text(encoding="utf-8"), rel.as_posix())
            target.write_text(prefix_ui_text(text, prefix), encoding="utf-8")
        else:
            shutil.copyfile(path, target)
    return dest


class PrefixedUiCache:
    """前缀 → 改写后的 UI 目录；最多 MAX_PREFIXES 份，超出淘汰最早的。"""

    def __init__(self, source: Path | None = None, limit: int = MAX_PREFIXES) -> None:
        self._source = source
        self._limit = limit
        self._dirs: OrderedDict[str, Path] = OrderedDict()

    def get(self, prefix: str) -> Path:
        if prefix in self._dirs:
            self._dirs.move_to_end(prefix)
            return self._dirs[prefix]
        while len(self._dirs) >= self._limit:
            _, old = self._dirs.popitem(last=False)
            shutil.rmtree(old, ignore_errors=True)
        self._dirs[prefix] = build_prefixed_ui(self._source, prefix)
        return self._dirs[prefix]

    def prefixes(self) -> set[str]:
        """当前仍缓存着 UI 目录的前缀集合；调用方据此淘汰自己按前缀缓存的东西。"""
        return set(self._dirs)
