"""Bounded source work; each worker owns its database connection."""
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait


def map_tables(function, items, *, workers=1, check_cancelled=lambda: None, progress=lambda done, total: None, concurrency=None,
               on_completed=lambda index, result: None):
    """Bound in-flight items; report completions on the coordinator and drain on exit."""
    items = list(items)
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("table concurrency must be a positive integer")
    results = [None] * len(items)
    if workers == 1:
        for index, item in enumerate(items):
            check_cancelled()
            results[index] = function(item)
            on_completed(index, results[index])
            progress(index + 1, len(items))
        return results
    pool = ThreadPoolExecutor(max_workers=min(workers, max(1, len(items))), thread_name_prefix="source-table")
    pending = {}
    remaining = iter(enumerate(items))
    completed = 0
    try:
        while pending or completed < len(items):
            check_cancelled()
            if concurrency:
                concurrency.demand(len(items) - completed)
            while len(pending) < (concurrency.current if concurrency else workers):
                check_cancelled()
                entry = next(remaining, None)
                if entry is None:
                    break
                index, item = entry
                pending[pool.submit(function, item)] = index
            done, _ = wait(pending, timeout=0.1, return_when=FIRST_COMPLETED)
            for future in done:
                index = pending.pop(future)
                results[index] = future.result()
                on_completed(index, results[index])
                completed += 1
                progress(completed, len(items))
        return results
    finally:
        for future in pending:
            future.cancel()
        pool.shutdown(wait=True, cancel_futures=True)
