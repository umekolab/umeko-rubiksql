"""模型请求的 TLS 策略：服务启动时按配置设置一次，必须在任何 httpx / openai 客户端创建之前。

默认：只信任公共 CA（certifi），适用于各家官方 API；内网纯 HTTP 端点不涉及 TLS。
`RUBIK_TLS_CA_FILE`：把客户的 CA 或自签服务器证书**追加**到 certifi 的公共 CA 之后，合成一份 bundle，
    通过 `SSL_CERT_FILE` / `REQUESTS_CA_BUNDLE` 交给 httpx / openai SDK 与 requests（Trino 驱动）。追加而不是替换，
    所以同一进程仍能访问公网 API。
`RUBIK_TLS_INSECURE`（POC 阶段默认 true）：关闭模型请求的证书校验，内网 IP 端点开箱即用。
    HB 构造 OpenAI 客户端时不暴露 http_client / verify 参数，只能改 httpx.Client 的默认 verify，是进程级的。
"""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path

log = logging.getLogger("rubik_engine.tls")
_LOCK = threading.Lock()
_STATE: dict[str, object] = {"configured": False}


def build_ca_bundle(extra_ca: Path, out_dir: Path) -> Path:
    """certifi 公共 CA + 客户 CA → 合成 bundle。"""
    import certifi

    extra = extra_ca.read_text(encoding="utf-8").strip()
    if "-----BEGIN CERTIFICATE-----" not in extra:
        raise ValueError(f"{extra_ca} 不是 PEM 格式的证书文件")
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle = out_dir / "ca-bundle.pem"
    public = Path(certifi.where()).read_text(encoding="utf-8").rstrip()
    bundle.write_text(public + "\n\n# --- RUBIK_TLS_CA_FILE ---\n" + extra + "\n", encoding="utf-8")
    return bundle


def configure_tls(*, ca_file: Path | None, insecure: bool, data_dir: Path) -> None:
    """进程内只做一次。"""
    with _LOCK:
        if _STATE["configured"]:
            return
        _STATE["configured"] = True
        if ca_file is not None:
            bundle = build_ca_bundle(ca_file, data_dir / "tls")
            os.environ["SSL_CERT_FILE"] = str(bundle)
            os.environ["REQUESTS_CA_BUNDLE"] = str(bundle)
            log.info("模型请求信任额外 CA：%s（合成 bundle %s）", ca_file, bundle)
        if insecure:
            _disable_verification()
            log.info("RUBIK_TLS_INSECURE=true：模型请求不校验证书（POC 默认）")


def _disable_verification() -> None:
    """httpx 默认 verify=False。只在显式开启时执行一次。"""
    import httpx

    for cls in (httpx.Client, httpx.AsyncClient):
        original = cls.__init__
        if getattr(original, "_rubik_insecure", False):
            continue

        def patched(self, *args, _orig=original, **kwargs):  # type: ignore[no-untyped-def]
            kwargs.setdefault("verify", False)
            _orig(self, *args, **kwargs)

        patched._rubik_insecure = True  # type: ignore[attr-defined]
        cls.__init__ = patched  # type: ignore[method-assign]


def reset_for_tests() -> None:
    with _LOCK:
        _STATE["configured"] = False
