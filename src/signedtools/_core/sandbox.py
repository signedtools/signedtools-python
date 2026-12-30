# Copied from the SignedTools service by dev/sync_core.py: do not edit here.
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Run heavy symbolic work in worker processes that can be killed.

sympy can take unbounded time or memory on some inputs (huge powers, hard integrals), and a
thread cannot be stopped from outside. Work submitted here runs in a small process pool; when a
call exceeds its time limit the whole pool is killed and replaced, so the server never hangs.

Workers return ("ok", value) or ("err", code, message) tuples, because ToolError does not
survive pickling with its code intact.
"""

from __future__ import annotations

import concurrent.futures as cf
import multiprocessing as mp
import os
import sys
import threading
from collections.abc import Callable
from typing import Any

from signedtools._core.errors import ToolError

TIMEOUT_S = float(os.environ.get("SIGNEDTOOLS_SANDBOX_TIMEOUT", "8"))
WORKERS = int(os.environ.get("SIGNEDTOOLS_SANDBOX_WORKERS", "2"))
MEMORY_BYTES = 1 << 30   # per worker, Linux only

_lock = threading.Lock()
_pool: cf.ProcessPoolExecutor | None = None


def _init_worker() -> None:
    if sys.platform.startswith("linux"):
        import resource

        resource.setrlimit(resource.RLIMIT_AS, (MEMORY_BYTES, MEMORY_BYTES))
    import sympy  # noqa: F401  (warm the import so the first call is not slow)


def _warm() -> bool:
    return True


def _get_pool() -> cf.ProcessPoolExecutor:
    global _pool
    with _lock:
        if _pool is None:
            ctx = mp.get_context("spawn")
            pool = cf.ProcessPoolExecutor(max_workers=WORKERS, mp_context=ctx,
                                          initializer=_init_worker)
            # Start every worker and wait out the sympy import before timing real calls.
            for f in [pool.submit(_warm) for _ in range(WORKERS)]:
                f.result(timeout=120)
            _pool = pool
        return _pool


def _kill(pool: cf.ProcessPoolExecutor) -> None:
    global _pool
    with _lock:
        if _pool is pool:
            _pool = None
    for p in list(getattr(pool, "_processes", {}).values()):
        try:
            p.kill()
        except Exception:  # noqa: BLE001 - already gone
            pass
    pool.shutdown(wait=False, cancel_futures=True)


def _guarded(fn: Callable[..., Any], args: tuple, kwargs: dict) -> tuple:
    try:
        return ("ok", fn(*args, **kwargs))
    except ToolError as e:
        return ("err", e.code, e.message)
    except MemoryError:
        return ("err", "too_large", "the computation needed more memory than allowed")
    except RecursionError:
        return ("err", "too_large", "the expression is nested too deeply")
    except ZeroDivisionError:
        return ("err", "division_by_zero", "division by zero")
    except Exception as e:  # noqa: BLE001 - sympy raises many error types
        return ("err", "compute_error", f"{type(e).__name__}: {str(e)[:300]}")


def run(fn: Callable[..., Any], *args: Any, timeout: float | None = None, **kwargs: Any) -> Any:
    """Call fn(*args, **kwargs) in a worker; raise ToolError on timeout or a worker error."""
    if os.environ.get("SIGNEDTOOLS_SANDBOX", "0") != "1":
        import sympy  # noqa: F401  (a missing sympy raises ModuleNotFoundError, not a tool error)

        out = _guarded(fn, args, kwargs)
        if out[0] == "ok":
            return out[1]
        raise ToolError(out[1], out[2])
    limit = TIMEOUT_S if timeout is None else timeout
    for attempt in (1, 2):
        pool = _get_pool()
        try:
            fut = pool.submit(_guarded, fn, args, kwargs)
            out = fut.result(timeout=limit)
            break
        except cf.TimeoutError:
            _kill(pool)
            raise ToolError("timeout", f"gave up after {limit:g} s; try a simpler or smaller "
                            "input") from None
        except cf.process.BrokenProcessPool:
            # Killed by another call's timeout, or ran out of memory.
            _kill(pool)
            if attempt == 2:
                raise ToolError("too_large", "the computation used too much memory or "
                                "crashed its worker") from None
    if out[0] == "ok":
        return out[1]
    raise ToolError(out[1], out[2])
