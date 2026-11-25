"""每个候选一次拟合的硬时间上限。超时就终止进程，不用半成品。"""

from __future__ import annotations

import multiprocessing
import os

from mmsel.errors import UserFacingError, public_fail_text


class BudgetExceeded(UserFacingError):
    pass


def _worker(queue, func, args, kwargs) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    try:
        queue.put(("ok", func(*args, **kwargs)))
    except Exception as exc:  # noqa: BLE001
        queue.put(("err", public_fail_text(exc)))


def run_bounded(func, timeout_sec: float, args=(), kwargs=None):
    """在子进程里运行 func。超过 timeout_sec 就终止，返回 ('timeout', None) 或 ('ok', value) 或 ('err', message)。"""
    if timeout_sec <= 0:
        raise UserFacingError("每个候选的时间上限必须为正。")
    kwargs = kwargs or {}
    ctx = multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    process = ctx.Process(target=_worker, args=(queue, func, args, kwargs))
    process.start()
    process.join(timeout_sec)
    if process.is_alive():
        process.terminate()
        process.join(2)
        if process.is_alive():
            process.kill()
            process.join(1)
        return "timeout", None
    if queue.empty():
        return "err", "候选进程没有返回结果，已丢弃。"
    kind, payload = queue.get()
    return kind, payload
