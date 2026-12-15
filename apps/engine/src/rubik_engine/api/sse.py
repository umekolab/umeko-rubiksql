"""事件流 → text/event-stream。每条 `id: <seq>` / `event: <type>` / `data: {seq, type, payload, ...}`；ping 只发注释行。"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Any

from anyio import CancelScope
from fastapi import Request
from fastapi.responses import StreamingResponse

from ..storage.db import dumps
from rubiksql_hb.json_values import exact_json_values


def sse_response(events: AsyncIterator[dict[str, Any]], request: Request) -> StreamingResponse:
    async def gen() -> AsyncIterator[str]:
        try:
            async for ev in events:
                if await request.is_disconnected():
                    break
                if ev["type"] == "ping":
                    yield ": ping\n\n"
                    continue
                yield f"id: {ev['seq']}\nevent: {ev['type']}\ndata: {dumps(exact_json_values(ev))}\n\n"
        finally:
            close = getattr(events, "aclose", None)
            if close is not None:
                with CancelScope(shield=True):
                    closing = asyncio.ensure_future(close())
                    cancelled = False
                    while not closing.done():
                        try:
                            await asyncio.shield(closing)
                        except asyncio.CancelledError:
                            cancelled = True
                    closing.result()
                    if cancelled:
                        raise asyncio.CancelledError

    return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
