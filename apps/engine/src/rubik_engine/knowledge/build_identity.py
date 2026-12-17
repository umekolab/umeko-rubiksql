"""Direct build configuration identity, retaining targets but never credentials."""
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict
import re
from urllib.parse import parse_qsl, unquote, urlencode, urlsplit, urlunsplit


CONFIGURATION_VERSION = 2
CONFIGURATION_CHANGED = "数据源、检索模型或知识结构已改变，不能沿用这次构建的旧进度，请重新发起构建"


def _secret_field(name: str) -> bool:
    from ..sources import kinds

    if str(name) in {f.key for kd in kinds.REGISTRY.values() for f in kd.fields if f.secret}:
        return True  # 注册表声明的秘密字段（client_key_pem、krb_keytab…）不靠命名猜
    name = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(name))
    name = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    return name in {"password", "passwd", "pwd", "token", "secret", "key", "keys", "keytab",
                    "authorization", "cookie", "set_cookie", "credential", "credentials"} or name.endswith(
        ("_password", "_passwd", "_pwd", "_token", "_secret", "_api_key", "_access_key",
         "_secret_key", "_private_key", "_keytab", "_keytab_content", "_keytab_data")) or name in {
             "api_key", "access_key", "secret_key", "private_key"}


def _without_secret_properties(value: str) -> str:
    """Keep JDBC/DSN target properties, removing only secret assignments."""
    parts = re.split(r"([;&])", value)
    kept = []
    for index in range(0, len(parts), 2):
        item = parts[index]
        key, equals, _ = item.partition("=")
        if equals and _secret_field(unquote(key)):
            continue
        kept.append((parts[index - 1] if index and kept else "") + item)
    return "".join(kept)


def _public_url(value: str) -> str:
    prefix = "jdbc:" if value.startswith("jdbc:") else ""
    parsed = urlsplit(value[len(prefix):])
    if not parsed.scheme or not parsed.netloc:
        return _without_secret_properties(value)
    netloc = parsed.netloc
    if "@" in netloc:
        userinfo, _, address = netloc.rpartition("@")
        # Usernames are public identity; changing only the password is allowed.
        netloc = userinfo.split(":", 1)[0] + "@" + address
    query = [(key, _without_secret_properties(item))
             for key, item in parse_qsl(_without_secret_properties(parsed.query), keep_blank_values=True)
             if not _secret_field(key)]
    return prefix + urlunsplit((parsed.scheme, netloc, _without_secret_properties(parsed.path),
                               urlencode(query), _without_secret_properties(parsed.fragment)))


def _public(value, *, field: str = ""):
    if isinstance(value, Mapping):
        return {key: _public(item, field=str(key)) for key, item in value.items()
                if not _secret_field(key) or (str(key).lower() in {"credential", "credentials"} and isinstance(item, Mapping))}
    if isinstance(value, (list, tuple)):
        return [_public(item, field=field) for item in value]
    if isinstance(value, str) and ("://" in value or field.lower().endswith(("url", "uri", "dsn", "connection_string"))):
        return _public_url(value)
    return value


def source_configuration(spec, options) -> dict:
    # Traverse every spec field instead of a target whitelist, so new public
    # fields remain part of identity. Lists match JSON checkpoint decoding.
    # The chat model is a live per-source routing binding. It can be rebound
    # after a daemon restart while a build checkpoint remains valid. All source
    # and build options still participate in identity checks.
    public_options = dict(options or {})
    public_options.pop("chat_model_id", None)
    return {"spec": _public(asdict(spec)), "options": _public(public_options)}


def _without_live_chat_binding(value):
    """Canonicalize pre-rc3 checkpoints without weakening build validation."""
    result = deepcopy(value)
    if not isinstance(result, dict):
        return result
    source_spec = result.get("source_spec")
    if isinstance(source_spec, dict) and isinstance(source_spec.get("options"), dict):
        source_spec["options"].pop("chat_model_id", None)
    return result


def require_matching_configuration(checkpoint, identity) -> None:
    original = checkpoint.get("configuration")
    # Legacy records cannot establish the target that produced saved work.
    # options/version alone are normal pre-build setup and do not imply progress.
    previous = original is not None or checkpoint.get("identity") is not None or checkpoint.get("state") is not None
    compared_original = _without_live_chat_binding(original) if isinstance(original, dict) else original
    compared_identity = _without_live_chat_binding(identity)
    if previous and (not isinstance(compared_original, dict)
                     or compared_original.get("configuration_version") != CONFIGURATION_VERSION
                     or "source_spec" not in compared_original or compared_original != compared_identity):
        raise ValueError(CONFIGURATION_CHANGED)
    checkpoint.set("configuration", identity)
