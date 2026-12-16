"""Follow one request through a running system.

``inspectai lineage request`` sends a request carrying two headers:

* ``X-Inspectai-Trace``: an id shared by everything that happens for this request,
* ``X-Inspectai-Parent``: the call that caused it (``<run id>:<call id>``).

Inside the system (started with ``inspectai lineage serve`` or the start-up
hook) we hook the web framework so each incoming request with these headers
becomes a "request" node, and every agent call made while handling it is
recorded under it. Outgoing HTTP calls made by ``requests``, ``httpx`` or
``aiohttp`` pass the headers on, so agents that call other services (which are
also recorded) join the same tree.

Frameworks are hooked after they are imported, without changing your code:
FastAPI / Starlette, Flask, and Django (WSGI and ASGI). For anything else wrap
your app yourself with :func:`asgi_middleware` or :func:`wsgi_middleware`.
"""

from __future__ import annotations

import importlib.abc
import importlib.util
import sys
import uuid
from typing import Any, Callable, Dict, List, Optional, Tuple

from . import lineage

TRACE_HEADER = "X-Inspectai-Trace"
PARENT_HEADER = "X-Inspectai-Parent"
from .carry import HEADER as LINEAGE_HEADER, Payload  # noqa: E402


def new_trace_id() -> str:
    return uuid.uuid4().hex[:12]


def merge_response_header(value: Optional[str]) -> None:
    """Merge the lineage record a called service sent back into ours."""
    payload = lineage._payload.get()
    if payload is not None and value:
        payload.merge(Payload.decode(value))


def outgoing_headers() -> Dict[str, str]:
    """Headers that carry the current trace to another service (empty if not tracing)."""
    trace = lineage._trace.get()
    rec = lineage.active()
    if trace is None or rec is None:
        return {}
    headers = {TRACE_HEADER: trace}
    payload = lineage._payload.get()
    if payload is not None:
        headers[LINEAGE_HEADER] = payload.encode(caller=lineage._payload_parent.get())
    current = lineage._current.get()
    if current is not None:
        headers[PARENT_HEADER] = f"{rec.run_id}:{current}"
    elif lineage._remote_parent.get():
        headers[PARENT_HEADER] = lineage._remote_parent.get()  # type: ignore[assignment]
    return headers


# ---------------------------------------------------------------------------
# incoming requests


def _begin_request(trace: Optional[str], parent: Optional[str], method: str, path: str, query: str,
                   carried: Optional[str] = None) -> Optional[Tuple]:
    rec = lineage.active()
    if rec is None:
        return None
    payload = Payload.decode(carried) if carried else None
    pl_tokens: List[Any] = []
    if payload is not None:
        trace = trace or payload.trace
        pl_tokens = [(lineage._payload, lineage._payload.set(payload)),
                     (lineage._payload_parent, lineage._payload_parent.set(payload.caller))]
    if trace is None:
        if not rec.trace_all:
            return None
        trace = new_trace_id()
    t_token = lineage._trace.set(trace)
    p_token = lineage._remote_parent.set(parent)
    args = {"method": method, "path": path}
    if query:
        args["query"] = query
    started = rec.start_call("request", f"{method} {path}", args)
    return rec, started, t_token, p_token, pl_tokens


def _response_lineage(state: Optional[Tuple], status: Any) -> Optional[str]:
    """Encoded lineage record to send back with our response (None if not carrying one)."""
    if state is None or state[1] is None:
        return None
    info = state[1][2]
    payload = info.get("payload")
    if payload is None:
        return None
    payload.end(info["pentry"], result=f"HTTP {status}")
    return payload.encode()


def _end_request(state: Optional[Tuple], status: Any = None, error: Optional[BaseException] = None) -> None:
    if state is None:
        return
    rec, started, t_token, p_token, pl_tokens = state
    if started is not None:
        call_id, token, info = started
        result = f"HTTP {status}" if status is not None else "no response"
        rec.end_call(call_id, token, info, result=result if error is None else None, error=error, raw_result=True)
    for var, tok in [(lineage._trace, t_token), (lineage._remote_parent, p_token), *reversed(pl_tokens)]:
        try:
            var.reset(tok)
        except (ValueError, RuntimeError):
            var.set(None)


def _asgi_headers(scope: Dict[str, Any]) -> Dict[str, str]:
    out = {}
    for k, v in scope.get("headers") or []:
        try:
            out[k.decode("latin-1").lower()] = v.decode("latin-1")
        except Exception:
            continue
    return out


def asgi_middleware(app: Callable) -> Callable:
    async def wrapped(scope, receive, send):
        if scope.get("type") != "http" or lineage.active() is None:
            return await app(scope, receive, send)
        headers = _asgi_headers(scope)
        state = _begin_request(
            headers.get(TRACE_HEADER.lower()), headers.get(PARENT_HEADER.lower()),
            scope.get("method", "?"), scope.get("path", "?"), (scope.get("query_string") or b"").decode("latin-1"),
            headers.get(LINEAGE_HEADER.lower()),
        )
        if state is None:
            return await app(scope, receive, send)
        status: List[Any] = [None]

        async def send_wrapper(message):
            if message.get("type") == "http.response.start":
                status[0] = message.get("status")
                encoded = _response_lineage(state, status[0])
                if encoded:
                    message = dict(message)
                    message["headers"] = [*message.get("headers", []),
                                          (LINEAGE_HEADER.lower().encode(), encoded.encode("latin-1"))]
            await send(message)

        try:
            result = await app(scope, receive, send_wrapper)
        except BaseException as exc:
            _end_request(state, status[0], exc)
            raise
        _end_request(state, status[0])
        return result

    wrapped.__inspectai__ = True  # type: ignore[attr-defined]
    return wrapped


def wsgi_middleware(app: Callable) -> Callable:
    def wrapped(environ, start_response):
        if lineage.active() is None:
            return app(environ, start_response)
        state = _begin_request(
            environ.get("HTTP_X_INSPECTAI_TRACE"), environ.get("HTTP_X_INSPECTAI_PARENT"),
            environ.get("REQUEST_METHOD", "?"), environ.get("PATH_INFO", "?"), environ.get("QUERY_STRING", ""),
            environ.get("HTTP_X_INSPECTAI_LINEAGE"),
        )
        if state is None:
            return app(environ, start_response)
        status: List[Any] = [None]

        def start_wrapper(s, headers, exc_info=None):
            status[0] = s.split(" ", 1)[0] if isinstance(s, str) else s
            encoded = _response_lineage(state, status[0])
            if encoded:
                headers = [*headers, (LINEAGE_HEADER, encoded)]
            return start_response(s, headers, exc_info) if exc_info else start_response(s, headers)

        try:
            body = app(environ, start_wrapper)
        except BaseException as exc:
            _end_request(state, status[0], exc)
            raise
        _end_request(state, status[0])
        return body

    wrapped.__inspectai__ = True  # type: ignore[attr-defined]
    return wrapped


# ---------------------------------------------------------------------------
# patches applied when a framework or HTTP client is imported


def _patch_asgi_class(cls: Any) -> None:
    original = cls.__call__
    if getattr(original, "__inspectai__", False):
        return

    async def __call__(self, scope, receive, send):
        async def inner(s, r, se):
            return await original(self, s, r, se)

        return await asgi_middleware(inner)(scope, receive, send)

    __call__.__inspectai__ = True  # type: ignore[attr-defined]
    cls.__call__ = __call__


def _patch_wsgi_method(cls: Any, name: str) -> None:
    original = getattr(cls, name)
    if getattr(original, "__inspectai__", False):
        return

    def method(self, environ, start_response):
        return wsgi_middleware(lambda e, s: original(self, e, s))(environ, start_response)

    method.__inspectai__ = True  # type: ignore[attr-defined]
    setattr(cls, name, method)


def _patch_starlette(mod: Any) -> None:
    _patch_asgi_class(mod.Starlette)


def _patch_flask(mod: Any) -> None:
    _patch_wsgi_method(mod.Flask, "wsgi_app")


def _patch_django_wsgi(mod: Any) -> None:
    _patch_wsgi_method(mod.WSGIHandler, "__call__")


def _patch_django_asgi(mod: Any) -> None:
    _patch_asgi_class(mod.ASGIHandler)


def _patch_requests(mod: Any) -> None:
    original = mod.Session.request
    if getattr(original, "__inspectai__", False):
        return

    def request(self, method, url, *args, **kwargs):
        extra = outgoing_headers()
        if extra:
            headers = dict(kwargs.get("headers") or {})
            for k, v in extra.items():
                headers.setdefault(k, v)
            kwargs["headers"] = headers
        response = original(self, method, url, *args, **kwargs)
        if extra:
            merge_response_header(response.headers.get(LINEAGE_HEADER))
        return response

    request.__inspectai__ = True  # type: ignore[attr-defined]
    mod.Session.request = request


def _patch_httpx(mod: Any) -> None:
    for cls_name in ("Client", "AsyncClient"):
        cls = getattr(mod, cls_name, None)
        if cls is None or getattr(cls.send, "__inspectai__", False):
            continue
        original = cls.send

        if cls_name == "AsyncClient":
            async def send(self, request, *args, __orig=original, **kwargs):
                for k, v in outgoing_headers().items():
                    request.headers.setdefault(k, v)
                response = await __orig(self, request, *args, **kwargs)
                merge_response_header(response.headers.get(LINEAGE_HEADER))
                return response
        else:
            def send(self, request, *args, __orig=original, **kwargs):
                for k, v in outgoing_headers().items():
                    request.headers.setdefault(k, v)
                response = __orig(self, request, *args, **kwargs)
                merge_response_header(response.headers.get(LINEAGE_HEADER))
                return response

        send.__inspectai__ = True  # type: ignore[attr-defined]
        cls.send = send


def _patch_aiohttp(mod: Any) -> None:
    cls = mod.ClientSession
    original = cls._request
    if getattr(original, "__inspectai__", False):
        return

    async def _request(self, method, url, *args, **kwargs):
        extra = outgoing_headers()
        if extra:
            headers = dict(kwargs.get("headers") or {})
            for k, v in extra.items():
                headers.setdefault(k, v)
            kwargs["headers"] = headers
        response = await original(self, method, url, *args, **kwargs)
        if extra:
            merge_response_header(response.headers.get(LINEAGE_HEADER))
        return response

    _request.__inspectai__ = True  # type: ignore[attr-defined]
    cls._request = _request


PATCHES: Dict[str, Callable[[Any], None]] = {
    "starlette.applications": _patch_starlette,
    "flask.app": _patch_flask,
    "django.core.handlers.wsgi": _patch_django_wsgi,
    "django.core.handlers.asgi": _patch_django_asgi,
    "requests.sessions": _patch_requests,
    "httpx._client": _patch_httpx,
    "aiohttp.client": _patch_aiohttp,
}


def _apply(name: str, module: Any) -> None:
    try:
        PATCHES[name](module)
    except Exception:
        pass  # a framework version we don't understand: leave it alone


class _PostImportFinder(importlib.abc.MetaPathFinder):
    """Patches a module right after it is imported."""

    def find_spec(self, fullname, path, target=None):
        if fullname not in PATCHES:
            return None
        for finder in sys.meta_path:
            if finder is self or not hasattr(finder, "find_spec"):
                continue
            spec = finder.find_spec(fullname, path, target)
            if spec is not None and spec.loader is not None and hasattr(spec.loader, "exec_module"):
                loader = spec.loader
                original_exec = loader.exec_module

                def exec_module(module, _orig=original_exec, _name=fullname):
                    _orig(module)
                    _apply(_name, module)

                try:
                    loader.exec_module = exec_module  # instance attribute, one loader per spec
                except Exception:
                    return None
                return spec
        return None


_installed = False


def install() -> None:
    """Hook frameworks and HTTP clients, now if already imported, otherwise when they are."""
    global _installed
    if _installed:
        return
    _installed = True
    for name, module in list(sys.modules.items()):
        if name in PATCHES and module is not None:
            _apply(name, module)
    sys.meta_path.insert(0, _PostImportFinder())


def send_request(url: str, method: str = "GET", data: Optional[bytes] = None, headers: Optional[Dict[str, str]] = None,
                 timeout: float = 60.0) -> Tuple[int, Dict[str, str], bytes]:
    """Plain HTTP client used by ``inspectai lineage request`` (standard library only)."""
    import urllib.error
    import urllib.request

    req = urllib.request.Request(url, data=data, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, dict(resp.headers.items()), resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, dict(exc.headers.items()) if exc.headers else {}, exc.read() or b""
