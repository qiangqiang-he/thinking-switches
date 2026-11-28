# Copyright 2026 QiangQiang He <qqh@smail.nju.edu.cn>
# SPDX-License-Identifier: Apache-2.0
"""Worker error reporting and cleanup of this run's process groups."""

import os
import signal
import traceback
from contextlib import contextmanager


@contextmanager
def worker_scope(role, index, results):
    os.setsid()

    def interrupted(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupted)
    try:
        yield
    except KeyboardInterrupt:
        pass
    except Exception:
        results.put({"type": "error", "role": role, "index": index, "error": traceback.format_exc()})
        raise


def stop_workers(workers):
    for process, queue in workers:
        if process.is_alive():
            queue.put({"type": "stop"})
    for process, _queue in workers:
        process.join(timeout=15)
        if process.is_alive():
            process.terminate()
            process.join(timeout=5)
        if process.is_alive():
            process.kill()
            process.join(timeout=5)
        # Each worker created its own session before launching GPU children.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    for _process, queue in workers:
        queue.cancel_join_thread()
        queue.close()
