"""Qwen (DashScope) text embedding through HeavenBase."""
import os
import sqlite3
from contextlib import contextmanager
from contextvars import ContextVar

_APPLICATION_EMBEDDING = ContextVar("rubik_application_embedding", default=None)


@contextmanager
def application_embedding(callback, dimension):
    """Bind the new product's configured model without changing tool semantics."""
    token = _APPLICATION_EMBEDDING.set((callback, dimension))
    try:
        yield
    finally:
        _APPLICATION_EMBEDDING.reset(token)

# The model and the dimension are NOT knobs. embed() produces BOTH the vectors stored at
# build time (schema.py binds it via .compute on desc_vec / question_vec / value_vec /
# title_vec) AND the query vectors looked up against them, so overriding either at query
# time yields vectors from a different space and silently ruins every similarity. The
# dimension is additionally written into each Chroma collection when a workspace is built —
# that is what assert_workspace_dim checks. Only the gateway is free to vary: same model,
# same dimension, different address (a proxy, or a DashScope endpoint change).
# llm_runtime owns the two constants (they pin the wire request); re-exported here for the
# scripts and modules that treat this module as the embedding API.
from .llm_runtime import EMBEDDING_DIM, EMBEDDING_MODEL, build_embedding_llm

_llm = None
_DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"


def _get_llm():
    global _llm
    if _llm is None:
        api_key = os.environ.get("DASHSCOPE_API_KEY")
        if not api_key:
            raise RuntimeError("DASHSCOPE_API_KEY env var not set")
        _llm = build_embedding_llm(
            os.environ.get("RUBIKSQL_EMBED_BASE_URL", _DEFAULT_BASE_URL),
            api_key,
        )
    return _llm


def embed(text: str) -> list[float]:
    """Embed a single text string using Qwen text-embedding-v3.

    Args:
        text (str): Text to embed. Empty or whitespace-only input returns a zero vector
            instead of calling the API.

    Returns:
        list[float]: An ``EMBEDDING_DIM``-long embedding.

    Raises:
        RuntimeError: ``DASHSCOPE_API_KEY`` is not set.
    """
    application = _APPLICATION_EMBEDDING.get()
    if application is not None:
        callback, dimension = application
        return list(callback(text.strip())) if text and text.strip() else [0.0] * dimension
    if not text or not text.strip():
        return [0.0] * EMBEDDING_DIM
    return list(
        _get_llm().embed(
            text.strip(),
            dimensions=EMBEDDING_DIM,
        )
    )


def embed_title(title: str) -> list[float]:
    """Embed a rule title after expanding its identifier separators.

    Rule titles are stable snake_case identifiers such as
    ``difference_computation``. Replacing underscores and hyphens with spaces gives the
    embedding model the human words while leaving the stored title and identity unchanged.

    Args:
        title: Stable rule title.

    Returns:
        list[float]: An ``EMBEDDING_DIM``-long embedding.
    """
    return embed(title.replace("_", " ").replace("-", " "))


def rule_with_example(desc: str, example: str = "") -> str:
    """Compose the semantic rule text from its instruction and optional example.

    The example plays the same role as a question while ``desc`` plays the role of its
    explanatory hint. Keeping the label explicit prevents the embedding model from treating
    an illustrative question as another instruction.

    Args:
        desc: Reusable rule instruction.
        example: Optional natural-language example question or compact pattern.

    Returns:
        str: ``example + "\\n[Rule]: " + desc`` when an example exists, otherwise
        the stripped description.
    """
    instruction = str(desc or "").strip()
    illustration = str(example or "").strip()
    if not illustration:
        return instruction
    if not instruction:
        return illustration
    return f"{illustration}\n[Rule]: {instruction}"


def embed_rule_desc(desc: str, example: str = "") -> list[float]:
    """Embed one rule's instruction together with its optional example.

    Args:
        desc: Reusable rule instruction.
        example: Optional illustrative question or compact pattern.

    Returns:
        list[float]: An ``EMBEDDING_DIM``-long embedding of the composed rule text.
    """
    return embed(rule_with_example(desc, example))


def assert_workspace_dim(ws_dir: str) -> None:
    """Fail loudly when a built workspace's vectors are a different width than EMBEDDING_DIM.

    Chroma records a fixed dimension per collection at build time. If the shipped constant
    and the stored width ever disagree — a workspace built by another version, a partial
    rebuild, a hand-copied chroma_db — every near() lookup compares vectors across two
    different spaces and returns confident nonsense: no exception, no empty result, just
    wrong neighbours for the whole run. This is the one mismatch worth a startup check,
    because nothing downstream can detect it.

    A workspace with no Chroma database yet (nothing built) is not an error and is ignored.

    Args:
        ws_dir (str): Workspace directory, i.e. the parent of ``chroma_db/``.

    Raises:
        RuntimeError: A collection's stored dimension differs from ``EMBEDDING_DIM``.
    """
    path = os.path.join(ws_dir, "chroma_db", "chroma.sqlite3")
    if not os.path.exists(path):
        return
    try:
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        try:
            rows = conn.execute("SELECT name, dimension FROM collections").fetchall()
        finally:
            conn.close()
    except sqlite3.Error:
        return          # not a chroma db we can read — the backend will report it properly
    bad = [(name, dim) for name, dim in rows if dim is not None and dim != EMBEDDING_DIM]
    if bad:
        detail = ", ".join(f"{name}={dim}" for name, dim in bad)
        raise RuntimeError(
            f"embedding dimension mismatch in {path}: collection(s) {detail} were built at a "
            f"different width than EMBEDDING_DIM={EMBEDDING_DIM}. Every vector lookup against "
            f"them would compare across two embedding spaces and silently return wrong "
            f"neighbours. Initialize a fresh workspace with rubiksql-hb-setup, or restore the "
            f"EMBEDDING_DIM the workspace was built with.")
