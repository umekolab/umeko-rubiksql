"""``python -m rubik_engine doctor <kind> …``：不依赖 web 与 engine.db，直接跑连接测试的步骤清单，用于排查连接问题。

子命令与参数由类型注册表生成：每个连接字段一个 ``--kebab-case`` 参数；秘密字段不收明文参数，从
``--<字段>-file FILE`` 或环境变量 ``RUBIK_DOCTOR_<字段>`` 读；文件类凭据用 ``--keytab FILE``、``--ca FILE``、
``--client-cert FILE --client-key FILE``；``--krb5-conf FILE`` 解析出 realm 的 KDC 与 domain_realm。

``doctor source <id>``：读 engine.db 里的连接配置和白名单（口令、keytab 不必再敲一遍）。
Elasticsearch 直接输出专项体检，其他数据源同时更新连接状态。
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
from pathlib import Path
from typing import Any

from .sources import SourceSpec, SourceSpecError, kinds
from .sources.diagnostics import step_hint
from .sources.kinds.model import FieldDef, KindDef

#: 文件类字段的参数名（读文件内容；keytab 转 base64）
_FILE_ARGS: dict[str, str] = {"krb_keytab": "--keytab", "ca_pem": "--ca", "client_cert_pem": "--client-cert", "client_key_pem": "--client-key"}
_LIST_TYPES = frozenset({"host_list"})
_MAP_TYPES = frozenset({"domain_realm_map", "kv_map", "realm_kdc_map"})


def _flag(key: str) -> str:
    return "--" + key.replace("_", "-")


def _add_field(parser: argparse.ArgumentParser, f: FieldDef) -> None:
    if f.key in _FILE_ARGS:
        parser.add_argument(_FILE_ARGS[f.key], dest=f.key, metavar="FILE", help=f"{f.label or f.key} 文件路径")
    elif f.secret:
        parser.add_argument(_flag(f.key) + "-file", dest=f.key, metavar="FILE",
                            help=f"{f.label or f.key}：从文件读（或设环境变量 RUBIK_DOCTOR_{f.key.upper()}）")
    elif f.type == "bool":
        parser.add_argument(_flag(f.key), dest=f.key, action=argparse.BooleanOptionalAction, default=None)
    elif f.type == "enum":
        parser.add_argument(_flag(f.key), dest=f.key, choices=[c.value for c in f.choices])
    elif f.type == "int":
        parser.add_argument(_flag(f.key), dest=f.key, type=int)
    elif f.type in _LIST_TYPES or f.type in _MAP_TYPES:
        hint = "KEY=VALUE，可多次" if f.type in _MAP_TYPES else "可多次"
        parser.add_argument(_flag(f.key), dest=f.key, action="append", help=hint)
    elif f.type == "host_port_list" and f.schemes:
        default = f.limits.get("default_port")
        schemes = "、".join(f"{s}://（缺省 {p}）" for s, p in f.schemes.items())
        parser.add_argument(_flag(f.key), dest=f.key,
                            help=f"{f.label or f.key}：逗号分隔的 host:port（只写主机名缺省 {default}），也可以直接写 {schemes} 的地址；https 自动打开 TLS")
    else:
        parser.add_argument(_flag(f.key), dest=f.key)


def _tables_required(kd: KindDef) -> bool:
    """一段写法（每行一个名字或模式）没有「库」可推出缺省范围，必须给 ``--tables``。"""
    return kd.allowlist is not None and kd.allowlist.levels == 0


def _tables_help(kd: KindDef) -> str:
    style = kd.allowlist
    if style is None:
        return "表范围，可多次"
    if _tables_required(kd):
        return f"{style.noun}范围，可多次，必填：{style.hint()}"
    return f"{style.noun}范围，可多次；缺省为 <库>.*。{style.hint()}"


def _add_kind(sub: Any, kd: KindDef) -> None:
    parser = sub.add_parser(kd.kind, help=kd.label)
    for dim in kd.dimensions:
        parser.add_argument(_flag(dim.key), dest=dim.key, choices=[c.value for c in dim.choices])
    for f in kd.fields:
        if not f.managed:  # 引擎管理的键只由探测写，不收参数
            _add_field(parser, f)
    if kd.kerberos_when:
        parser.add_argument("--krb5-conf", metavar="FILE", help="从 krb5.conf 读 realm 的 KDC 与 domain_realm")
    parser.add_argument("--tables", action="append", help=_tables_help(kd))
    parser.add_argument("--timeout", type=float, default=60.0, help="SQL 超时（秒）")
    parser.add_argument("--json", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rubik_engine doctor", description="按步骤测试数据源连接")
    sub = parser.add_subparsers(dest="kind", required=True)
    for kd in kinds.REGISTRY.values():
        if kd.remote:
            _add_kind(sub, kd)
    saved = sub.add_parser("source", help="按已保存的数据源 id 体检（读 engine.db）")
    saved.add_argument("source_id")
    saved.add_argument("--json", action="store_true")

    sc = sub.add_parser("selfcheck", help="Elasticsearch 现场只读全链路自检（输出单份脱敏回传文件）")
    sc.add_argument("--source", dest="source_id", help="使用已保存的 Elasticsearch 数据源 ID（只读 engine.db）")
    es_kd = kinds.get("elasticsearch")
    for dim in es_kd.dimensions:
        sc.add_argument(_flag(dim.key), dest=dim.key, choices=[c.value for c in dim.choices])
    for f in es_kd.fields:
        if not f.managed:
            _add_field(sc, f)
    if es_kd.kerberos_when:
        sc.add_argument("--krb5-conf", metavar="FILE", help="从 krb5.conf 读 realm 的 KDC 与 domain_realm")
    sc.add_argument("--tables", action="append", help="限定检查的索引或通配模式（可多次）；省略时用数据源白名单或自动发现可见索引")
    sc.add_argument("--timeout", type=float, default=60.0, help="单次请求超时（秒）")
    sc.add_argument("--step-timeout", type=float, default=300.0, help="单步/单索引超时（秒，默认 300）")
    sc.add_argument("--total-timeout", type=float, default=3000.0, help="整次自检总超时（秒，默认 3000）")
    sc.add_argument("--max-export-rows", type=int, default=200000, help="导出自检最大行数（默认 200000）")
    sc.add_argument("--output", metavar="FILE", help="输出文件路径（默认自动写入 rubiksql-selfcheck-<时间>.txt）")
    sc.add_argument("--hide-names", action="store_true", help="将主机名、索引名和字段名替换为稳定代号")
    sc.add_argument("--detach", action="store_true", help="后台脱离终端运行，并打印日志与取回文件命令")
    return parser


def _read_file(path: str, key: str) -> str:
    data = Path(path).read_bytes()
    return base64.b64encode(data).decode("ascii") if key == "krb_keytab" else data.decode("utf-8")


def connection_from_args(kd: KindDef, args: argparse.Namespace) -> dict[str, Any]:
    from .hb.database.net.kerberos import parse_krb5_conf

    conn: dict[str, Any] = {}
    for dim in kd.dimensions:
        value = getattr(args, dim.key, None)
        if value is not None:
            conn[dim.key] = value
    for f in kd.fields:
        value = getattr(args, f.key, None)
        if f.key in _FILE_ARGS or f.secret:
            if value:
                value = _read_file(value, f.key) if f.key in _FILE_ARGS else Path(value).read_text(encoding="utf-8").strip()
            else:
                value = os.environ.get(f"RUBIK_DOCTOR_{f.key.upper()}") or None
        elif f.type in _MAP_TYPES and value:
            value = dict(item.split("=", 1) for item in value if "=" in item)
        if value not in (None, "", [], {}):
            conn[f.key] = value
    krb5 = getattr(args, "krb5_conf", None)
    if krb5:
        realms, domain_realm = parse_krb5_conf(Path(krb5).read_text(encoding="utf-8"))
        realm = str(conn.get("krb_principal") or "").rpartition("@")[2]
        if realm in realms and "krb_realm_kdc" not in conn:
            conn["krb_realm_kdc"] = realms[realm]
        if domain_realm and "krb_domain_realm" not in conn:
            conn["krb_domain_realm"] = domain_realm
    if "krb_principal" in conn and "krb_credential" not in conn and kd.get_field("krb_credential") is not None:
        conn["krb_credential"] = "keytab" if conn.get("krb_keytab") else "password"
    return conn


def _default_tables(conn: dict[str, Any]) -> tuple[str, ...]:
    scope = conn.get("database") or conn.get("schema")
    return (f"{scope}.*",) if scope else ()


def _print_result(result: dict[str, Any], *, as_json: bool) -> None:
    steps = result["steps"]
    failed = result.get("stage")
    if as_json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    for step in steps:
        mark = {"ok": "✓", "warn": "!", "failed": "✕", "skipped": "–"}[step["status"]]
        line = f"{mark} {step['label']:<10} {step.get('detail') or ''}"
        if step["ms"]:
            line += f"  ({step['ms']} ms)"
        print(line)
        if step["status"] == "warn" and step.get("hint"):
            print(f"  告警：{step['hint']}")
    if failed:
        label = next((s["label"] for s in steps if s["key"] == failed), failed)
        print(f"\n失败于「{label}」：{result.get('error')}")
        hint = next((s.get("hint") for s in steps if s["key"] == failed and s.get("hint")), None) or step_hint(failed, RuntimeError(result.get("error") or ""))
        if hint:
            print(f"建议：{hint}")
    else:
        warned = sum(1 for s in steps if s["status"] == "warn")
        print(f"\n连接成功，匹配 {result['tables_matched']} 张表" + (f"；{warned} 项告警。" if warned else "。"))


def _print_extra(kind: str, spec: SourceSpec, *, timeout_s: float, as_json: bool) -> None:
    """连接器自己的专项检查（Elasticsearch：逐节点证书、WWW-Authenticate、Kerberos、权限、风味证据…）。"""
    from .hb.database.connectors import CONNECTORS

    extra = getattr(CONNECTORS.get(kind), "doctor_report", None)
    if extra is None or as_json:
        return
    for line in extra(spec.connection, spec.allowlist, timeout_s=timeout_s):
        print(line)


def _run_saved(source_id: str, *, as_json: bool) -> int:
    from .main import build_services
    from .settings import get_settings
    from .storage import get_db

    settings = get_settings()
    services = build_services(settings, get_db(settings.engine_db))
    spec = services.catalog.source_spec(source_id)
    if spec.kind == "elasticsearch":
        # The specialised report already performs the real operations. Do not
        # run check_source first and repeat the same connection/index checks.
        return _run_elasticsearch(spec, timeout_s=float(settings.sql_timeout_s), as_json=as_json)
    result = services.catalog.check_source(source_id)
    _print_result(result, as_json=as_json)
    return 0 if result["ok"] else 1


def _run_elasticsearch(spec: SourceSpec, *, timeout_s: float, as_json: bool) -> int:
    from .hb.database.elasticsearch.doctor import report
    from .sources.kinds.fields import EndpointError

    result: dict[str, Any] = {}
    try:
        spec.validate()
    except SourceSpecError as exc:
        # Typed config failures stop before any service check. Describe known
        # schemes with fixed text; never echo endpoint/path or secret values.
        message = ("地址写的是 http://，但又打开了 TLS：走 HTTPS 请把地址写成 https://，不加密请关掉 TLS。"
                   if isinstance(exc, EndpointError) and exc.code == "tls_mismatch" else
                   "Elasticsearch 连接配置不合法，请核对地址写法、认证设置和允许查询的索引。")
        _print_result({"ok": False, "kind": "elasticsearch", "tables_matched": 0,
                       "steps": [], "error": message, "stage": "config"}, as_json=as_json)
        return 1
    except Exception as exc:  # noqa: BLE001 — retain the safe p622 fallback for unexpected validators
        result = {"ok": False, "kind": "elasticsearch", "tables_matched": 0,
                  "diagnostics": [f"Elasticsearch 专项检查未完成：{type(exc).__name__}（不输出原始异常正文）"]}
        if as_json:
            print(json.dumps(result, ensure_ascii=False, indent=2))
        else:
            print("\n".join(result["diagnostics"]))
        return 1
    try:
        lines = report(spec.connection, spec.allowlist, timeout_s=timeout_s, outcome=result)
    except Exception as exc:  # noqa: BLE001 — never print untrusted raw configuration/errors
        result = {"ok": False, "kind": "elasticsearch", "tables_matched": 0}
        lines = [f"Elasticsearch 专项检查未完成：{type(exc).__name__}（不输出原始异常正文）"]
    result["diagnostics"] = lines
    if as_json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print("\n".join(lines))
    return 0 if result.get("ok") else 1


def _run_selfcheck(args: argparse.Namespace, raw_argv: list[str]) -> int:
    import subprocess
    from .hb.database.elasticsearch.selfcheck import SelfCheckOptions, _default_output_path, run_selfcheck

    out_path = Path(args.output).resolve() if args.output else _default_output_path()
    if args.detach:
        child_argv = [sys.executable, "-m", "rubik_engine", "doctor", "selfcheck"]
        skip_next = False
        for tok in raw_argv[1:]:
            if skip_next:
                skip_next = False
                continue
            if tok == "--detach":
                continue
            if tok == "--output":
                skip_next = True
                continue
            if tok.startswith("--output="):
                continue
            child_argv.append(tok)
        child_argv.extend(["--output", str(out_path)])
        log_path = out_path.with_suffix(out_path.suffix + ".progress.log")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("ab") as log_fh:
            kwargs: dict[str, Any] = {
                "stdin": subprocess.DEVNULL,
                "stdout": log_fh,
                "stderr": subprocess.STDOUT,
                "close_fds": True,
            }
            if sys.platform == "win32":
                kwargs["creationflags"] = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            else:
                kwargs["start_new_session"] = True
            proc = subprocess.Popen(child_argv, **kwargs)
        print(f"已在后台启动自检进程（PID={proc.pid}），关闭终端不会中断运行。")
        print(f"进度日志：{log_path}")
        print(f"自检结果文件：{out_path}")
        print(f"查看进度：tail -f {log_path}")
        print(f"取回结果：docker cp <容器名>:{out_path} .")
        return 0

    kd = kinds.get("elasticsearch")
    extra_markers: list[str] = []
    for attr in ("krb_keytab", "krb5_conf", "ca_pem", "client_cert_pem", "client_key_pem",
                 "password", "api_key", "bearer_token", "krb_password"):
        val = getattr(args, attr, None)
        if isinstance(val, str) and val:
            extra_markers.append(val)

    if args.source_id:
        import sqlite3
        from .settings import get_settings
        from .storage import Secrets
        from .storage.db import loads

        settings = get_settings()
        real_data_dir = Path(os.environ.get("RUBIK_SELFCHECK_REAL_DATA_DIR") or settings.data_dir).resolve()
        real_db = real_data_dir / "engine.db"
        if not real_db.is_file():
            print(f"错误：未找到数据源数据库文件（{real_db}）。", file=sys.stderr)
            return 1
        con = sqlite3.connect(real_db.as_uri() + "?mode=ro", uri=True)
        con.row_factory = sqlite3.Row
        try:
            row = con.execute("SELECT kind, conn_enc, options_json FROM sources WHERE id = ?", (args.source_id,)).fetchone()
        finally:
            con.close()
        if row is None:
            print(f"错误：数据源 {args.source_id} 不存在。", file=sys.stderr)
            return 1
        secrets = Secrets(settings.secret_key)
        conn = loads(secrets.decrypt(row["conn_enc"]), {})
        options = loads(row["options_json"], {})
        spec = SourceSpec(kind=row["kind"], connection=conn, allowlist=tuple(options.get("allowlist") or ()))
        if spec.kind != "elasticsearch":
            print(f"错误：数据源 {args.source_id} 的类型为 {spec.kind}，selfcheck 仅支持 Elasticsearch。", file=sys.stderr)
            return 1
        if args.tables:
            spec = SourceSpec(kind="elasticsearch", connection=dict(spec.connection), allowlist=tuple(args.tables))
    else:
        connection = connection_from_args(kd, args)
        spec = SourceSpec(kind="elasticsearch", connection=connection, allowlist=tuple(args.tables or ()))

    opts = SelfCheckOptions(
        output_path=out_path,
        step_timeout_s=float(args.step_timeout),
        total_timeout_s=float(args.total_timeout),
        hide_names=bool(args.hide_names),
        max_export_rows=int(args.max_export_rows),
        extra_secret_markers=tuple(extra_markers),
        source_id=args.source_id,
        tables_explicit=bool(args.tables),
    )
    written_path, report = run_selfcheck(spec, opts)
    print(f"\n自检完成，结果已写入：{written_path}")
    print(f"若在容器内运行，可用此命令拷贝出结果：docker cp <容器名>:{written_path} .")
    any_failed = any(row.get("status") == "failed" for row in (report.get("summary") or []))
    return 1 if any_failed else 0


def run(argv: list[str]) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.kind == "source":
        return _run_saved(args.source_id, as_json=args.json)
    if args.kind == "selfcheck":
        return _run_selfcheck(args, argv)
    kd = kinds.get(args.kind)
    if not args.tables and _tables_required(kd):
        assert kd.allowlist is not None
        parser.error(f"{args.kind} 需要 --tables（{kd.allowlist.noun}范围，可多次）：{kd.allowlist.hint()}")
    connection = connection_from_args(kd, args)
    spec = SourceSpec(kind=args.kind, connection=connection, allowlist=tuple(args.tables or _default_tables(connection)))
    if args.kind == "elasticsearch":
        return _run_elasticsearch(spec, timeout_s=float(args.timeout), as_json=args.json)
    try:
        spec.validate()
    except SourceSpecError as exc:
        result: dict[str, Any] = {"ok": False, "tables_matched": 0, "steps": [], "error": exc.message, "stage": "config"}
    else:
        from . import assist  # noqa: F401 —— 先于 catalog 导入，避开 catalog ↔ assist 的循环
        from .catalog.service import probe_spec

        result = probe_spec(spec, timeout_s=float(args.timeout), source_key="doctor")
    _print_result(result, as_json=args.json)
    if result.get("stage") != "config":  # 配置不合法时专项检查会在同一处再抛一次，只留上面的说法
        _print_extra(args.kind, spec, timeout_s=float(args.timeout), as_json=args.json)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(run(sys.argv[1:]))
