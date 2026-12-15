"""引擎的错误类型。API 层把它们映射成 HTTP 状态；HB 与驱动的异常在边界处转成这些类型。"""

from __future__ import annotations


class EngineError(Exception):
    status = 500
    code = "internal_error"

    def __init__(self, message: str, *, code: str | None = None, detail: dict | None = None) -> None:
        super().__init__(message)
        self.message = message
        if code:
            self.code = code
        self.detail = detail or {}


class ValidationError(EngineError):
    status = 400
    code = "validation_error"


class NotFound(EngineError):
    status = 404
    code = "not_found"


class Conflict(EngineError):
    status = 409
    code = "conflict"


class Gone(EngineError):
    status = 410
    code = "gone"


class Unprocessable(EngineError):
    status = 422
    code = "unprocessable"


class CapacityExceeded(EngineError):
    status = 429
    code = "capacity_exceeded"


class Unavailable(EngineError):
    status = 503
    code = "unavailable"
