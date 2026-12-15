"""进程入口：在 import heavenbase 之前把 HOME 指到数据目录下的 hb-home。"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .sources.kinds.model import FieldDef, When


def _prepare_home() -> None:
    if len(sys.argv) > 2 and sys.argv[1] == "doctor" and sys.argv[2] == "selfcheck" and "--detach" not in sys.argv[3:]:
        import atexit
        import shutil
        import tempfile

        real_data_dir = Path(os.environ.get("RUBIK_DATA_DIR", "./data")).resolve()
        os.environ["RUBIK_SELFCHECK_REAL_DATA_DIR"] = str(real_data_dir)
        sc_dir = Path(tempfile.mkdtemp(prefix="rubik_selfcheck_rt_"))
        atexit.register(shutil.rmtree, sc_dir, True)
        home = sc_dir / "hb-home"
        home.mkdir(parents=True, exist_ok=True)
        os.environ["RUBIK_DATA_DIR"] = str(sc_dir)
        os.environ["HOME"] = str(home)
        os.environ["USERPROFILE"] = str(home)
        return
    data_dir = Path(os.environ.get("RUBIK_DATA_DIR", "./data")).resolve()
    home = data_dir / "hb-home"
    home.mkdir(parents=True, exist_ok=True)
    os.environ["HOME"] = str(home)
    os.environ["USERPROFILE"] = str(home)
    os.environ.setdefault("RUBIK_DATA_DIR", str(data_dir))


def _kinds(argv: list[str]) -> int:
    """``kinds export [--out PATH]``：把类型注册表导出成 web 的 ``schema.json``（不碰数据目录，不 import heavenbase）。"""
    from .sources.kinds.export import dumps

    if argv and argv[0] == "connections":
        return _kinds_connections(argv[1:])
    if not argv or argv[0] != "export" or len(argv) not in (1, 3) or (len(argv) == 3 and argv[1] != "--out"):
        print("用法：python -m rubik_engine kinds export [--out PATH]", file=sys.stderr)
        return 2
    text = dumps()
    if len(argv) == 3:
        Path(argv[2]).write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    return 0


# --------------------------------------------------------------------------- kinds connections：连接声明的支持面
#
# 连接声明（samples 下的 connections/<kind>.md）是自成一体的散文，只有「支持面」一段由注册表生成，夹在两行标记之间。
# 生成规则：把维度（与 tls 开关）分成两类——被跨维度条件牵连的进「组合表」逐行枚举；只被自己的条件引用的单列一表。
# 组合表每行列出该组合下客户端必须给的键与可选的键；跨组合都一样的键另列「通用」；末尾是全部键的参考表。

SUPPORT_START = "<!-- generated:support-matrix:start -->"
SUPPORT_END = "<!-- generated:support-matrix:end -->"


def _scalar(value: object) -> str:
    return ("true" if value else "false") if isinstance(value, bool) else str(value)


def _cond_text(when: When) -> str:
    """``When`` → 「auth=kerberos 且 transport=binary」；``any`` 写成「A 或（B 且 C）」。空条件为空串。"""
    parts = [f"{key}={' / '.join(_scalar(v) for v in allowed)}" for key, allowed in when.all.items()]
    alternatives = [f"（{text}）" if " 且 " in (text := _cond_text(alt)) else text for alt in when.any]
    if alternatives:
        joined = " 或 ".join(alternatives).replace("或 （", "或（")
        parts.append(f"（{joined}）" if parts else joined)
    return " 且 ".join(parts)


def _keys_text(keys: list[str]) -> str:
    return "、".join(f"`{key}`" for key in keys) or "—"


def support_matrix(kind: str) -> str:
    """生成 ``kind`` 的支持面（不含首尾标记）。只读注册表，不碰数据目录。"""
    from itertools import product

    from .sources import kinds
    from .sources.kinds.engine import values

    kd = kinds.get(kind)
    fields = [f for f in kd.fields if not f.managed]
    tls_field = kd.get_field("tls")
    # 轴：(键, 取值, 缺省)；维度在前，tls 开关在后
    axes: dict[str, tuple[tuple[object, ...], object]] = {d.key: (tuple(c.value for c in d.choices), d.default) for d in kd.dimensions}
    if tls_field is not None:
        axes["tls"] = ((False, True), bool(tls_field.default))

    # 哪些轴被跨轴条件牵连：条件的键（加上条件所属的维度）里出现两个以上的轴
    conditions: list[tuple[str, When]] = []
    for d in kd.dimensions:
        conditions += [(d.key, c.when) for c in d.choices]
    for f in fields:
        conditions += [(f.key, f.when)] + [(f.key, need.when) for need in f.needs()] + [(f.key, c.when) for c in f.choices]
    coupled: set[str] = set()
    for owner, when in conditions:
        touched = (when.keys() | {owner}) & set(axes)
        if len(touched) >= 2:
            coupled |= touched
    row_axes = [key for key in axes if key in coupled]
    lone_axes = [key for key in axes if key not in coupled]
    # 子开关：活跃后还会改变别的字段是否出现的枚举字段（krb_credential）
    switch_keys = {key for _, when in conditions for key in when.keys()} - set(axes)

    def lone_fields(axis: str) -> list[FieldDef]:
        return [f for f in fields if axis in f.when.keys() and not (f.when.keys() & set(row_axes))]

    lone_owned = {f.key for axis in lone_axes for f in lone_fields(axis)}
    universal = [f for f in fields if not f.when.keys() and f.key not in axes]

    def split(conn: dict[str, object], pool: list[FieldDef]) -> tuple[list[str], list[str]]:
        current = values(kd, conn)
        active = [f for f in pool if f.when.holds(current)]
        need = [f.key for f in active if any(n.when.holds(current) for n in f.needs())]
        return need, [f.key for f in active if f.key not in need]

    def choice_ok(conn: dict[str, object]) -> bool:
        current = values(kd, conn)
        for d in kd.dimensions:
            choice = d.choice(current[d.key])
            if choice is None or not choice.when.holds(current):
                return False
        return True

    out: list[str] = [
        f"<!-- 由 python -m rubik_engine kinds connections {kind} 从数据源类型注册表生成，不要手改；重新生成：task samples:connections -->",
        "",
        "**维度与开关**",
        "",
        "| 键 | 取值 | 缺省 | 限制 |",
        "| --- | --- | --- | --- |",
    ]
    for d in kd.dimensions:
        limits = "；".join(f"`{c.value}` 要求 {_cond_text(c.when)}" for c in d.choices if c.when.keys()) or "—"
        out.append(f"| `{d.key}` | {' / '.join(f'`{c.value}`' for c in d.choices)} | `{d.default}` | {limits} |")
    if tls_field is not None:
        modes = " / ".join(f"`{m}`" for m in kd.tls_verify_modes) or "—"
        out.append(f"| `tls` | `true` / `false` | `{_scalar(bool(tls_field.default))}` | 开启后证书校验 `tls_verify` 可选 {modes} |")
    if kd.port is not None:
        rules = "；".join(f"{_cond_text(when)} 时 {number}" for when, number in kd.port.by)
        out += ["", f"缺省端口 {kd.port.default}" + (f"；{rules}" if rules else "") + "。填了 `port` 以所填为准。"]

    header = [*row_axes]
    with_port = kd.port is not None and kd.get_field("port") is not None
    out += ["", f"**允许的组合**（{' × '.join(f'`{a}`' for a in row_axes)}；表里没有的组合会被拒绝）", "",
            "| " + " | ".join(f"`{a}`" for a in header) + (" | 缺省端口" if with_port else "") + " | 必须提供 | 可选 |",
            "| " + " | ".join("---" for _ in range(len(header) + (3 if with_port else 2))) + " |"]
    row_pool = [f for f in fields if f.key not in lone_owned and f not in universal and f.key not in axes]
    for combo in product(*(axes[a][0] for a in row_axes)):
        conn = dict(zip(row_axes, combo, strict=True))
        if not choice_ok(conn):
            continue
        current = values(kd, conn)
        switches = [f for f in row_pool if f.key in switch_keys and f.type == "enum" and f.when.holds(current)]
        variants = [dict(zip([s.key for s in switches], picks, strict=True))
                    for picks in product(*([c.value for c in s.choices if c.when.holds(current)] for s in switches))] or [{}]
        splits = [(variant, *split({**conn, **variant}, row_pool)) for variant in variants]
        common = [key for key in splits[0][1] if all(key in need for _, need, _ in splits)]
        need_text = _keys_text(common)
        for variant, need, _ in splits if len(splits) > 1 else ():
            extra = [key for key in need if key not in common]
            label = "、".join(f"{k}={v}" for k, v in variant.items())
            need_text += f"；{label} 时另需 {_keys_text(extra)}" if extra else ""
        required_any = {key for _, need, _ in splits for key in need}
        optional: list[str] = []
        for _, _, opt in splits:
            optional += [key for key in opt if key not in required_any and key not in optional]
        cells = [f"`{_scalar(value)}`" for value in combo]
        if with_port and kd.port is not None:
            cells.append(str(next((number for when, number in kd.port.by if when.holds(current)), kd.port.default)))
        out.append("| " + " | ".join([*cells, need_text, _keys_text(optional)]) + " |")

    for axis in lone_axes:
        own = lone_fields(axis)
        out += ["", f"**`{axis}`**（与上表任意组合）", ""]
        if not own:
            choices = " / ".join(f"`{_scalar(v)}`" for v in axes[axis][0])
            out.append(f"取值 {choices}，不影响要填哪些键。")
            continue
        out += ["| 取值 | 必须提供 | 可选 |", "| --- | --- | --- |"]
        for value in axes[axis][0]:
            need, optional = split({axis: value}, own)
            out.append(f"| `{_scalar(value)}` | {_keys_text(need)} | {_keys_text(optional)} |")

    if universal:
        need, optional = split({}, universal)
        out += ["", f"**所有组合通用**：必须提供 {_keys_text(need)}；可选 {_keys_text(optional)}。"]

    out += ["", "**键一览**", "", "| 键 | 类型 | 缺省 | 出现条件 | 必填条件 | 备注 |", "| --- | --- | --- | --- | --- | --- |"]
    for f in fields:
        if f.key in axes and f.key != "tls":
            continue
        default = "按其他键推断" if callable(f.default) else ("—" if f.default is None else f"`{_scalar(f.default)}`")
        needs = f.needs()
        required = "—" if not needs else "；".join(_cond_text(n.when) or "出现即必填" for n in needs)
        notes: list[str] = []
        if f.label:
            notes.append(f.label)
        if f.secret:
            notes.append("秘密，只回显「已设置」")
        if f.choices:
            notes.append("取值 " + " / ".join(f"`{c.value}`" + (f"（要求 {_cond_text(c.when)}）" if c.when.keys() else "") for c in f.choices))
        if f.limits:
            notes.append("，".join(f"{k}={v}" for k, v in f.limits.items()))
        out.append(f"| `{f.key}` | {f.type} | {default} | {_cond_text(f.when) or '恒'} | {required} | {'；'.join(notes) or '—'} |")
    managed = [f.key for f in kd.fields if f.managed]
    if managed:
        out += ["", f"由产品在测试连接时写入、不必填写的键：{_keys_text(managed)}。"]
    return "\n".join(out) + "\n"


def replace_support_matrix(text: str, kind: str) -> str:
    """把文本里两行标记之间的内容换成新生成的支持面；标记缺失或不成对时报错。"""
    start, end = text.find(SUPPORT_START), text.find(SUPPORT_END)
    if start < 0 or end < start:
        raise ValueError(f"缺少成对的 {SUPPORT_START} / {SUPPORT_END}")
    return text[: start + len(SUPPORT_START)] + "\n" + support_matrix(kind) + text[end:]


def _kinds_connections(argv: list[str]) -> int:
    """``kinds connections <kind> [--write FILE | --check FILE]``：打印、写回或核对连接声明里的支持面。"""
    from .sources import kinds

    usage = "用法：python -m rubik_engine kinds connections <kind> [--write FILE | --check FILE]"
    if len(argv) not in (1, 3) or argv[0] not in kinds.REGISTRY or (len(argv) == 3 and argv[1] not in ("--write", "--check")):
        print(usage, file=sys.stderr)
        return 2
    kind = argv[0]
    if len(argv) == 1:
        sys.stdout.write(support_matrix(kind))
        return 0
    path = Path(argv[2])
    text = path.read_text(encoding="utf-8")
    try:
        fresh = replace_support_matrix(text, kind)
    except ValueError as exc:
        print(f"{path}: {exc}", file=sys.stderr)
        return 1
    if argv[1] == "--check":
        if fresh != text:
            print(f"{path}: 支持面与注册表不一致，请运行 task samples:connections", file=sys.stderr)
            return 1
        return 0
    if fresh != text:
        path.write_text(fresh, encoding="utf-8")
    return 0


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "kinds":
        return _kinds(sys.argv[2:])
    _prepare_home()
    if len(sys.argv) > 1 and sys.argv[1] == "doctor":
        from .doctor import run

        return run(sys.argv[2:])
    import uvicorn

    from .settings import get_settings

    settings = get_settings()
    uvicorn.run(
        "rubik_engine.main:create_app",
        factory=True,
        host=settings.host,
        port=settings.port,
        log_level="warning",
        access_log=False,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
