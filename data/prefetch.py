"""Background-thread prefetch loader — overlaps CPU decode with GPU compute.

Each ``__iter__`` call spawns a fresh daemon thread, so the loader can
be safely reused across training epochs.
"""

import queue
import threading


class PrefetchLoader:
    """Wraps a DataLoader; decodes the next batch while GPU computes.

    Use with ``num_workers=0`` in the wrapped DataLoader — the background
    thread handles async I/O, avoiding Windows ``spawn`` overhead.

    Parameters
    ----------
    loader : DataLoader
        Wrapped loader (num_workers=0 recommended).
    max_queue : int
        Max prefetched batches (default 3).
    """

    def __init__(self, loader, max_queue=3):
        self._loader = loader
        self._max_queue = max_queue

    def _run(self, iterator, q):
        try:
            for batch in iterator:
                q.put(batch)
        finally:
            q.put(None)

    def __iter__(self):
        q = queue.Queue(maxsize=self._max_queue)
        t = threading.Thread(target=self._run, args=(iter(self._loader), q), daemon=True)
        t.start()
        self._q = q
        return self

    def __next__(self):
        batch = self._q.get()
        if batch is None:
            raise StopIteration
        return batch

    def __len__(self):
        return len(self._loader)
