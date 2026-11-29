"""Cancel points inside Drama 3's long work (Shuttrr 0.3.8, branch imagination-studio-bridge).

The adapter sets `CHECK` to the running request's check_cancelled() for the length of a run (load included). The
model load polls after every backbone layer (the streamed load reads each layer's experts from the SSD), the decode
after every prompt chunk and every frame, the codec after every decoder window. Before this, Cancel waited for the
whole load and the whole chunk: 39-48 s measured on a 64 GB M5 Max with the streamed 5-bit build. Polling runs no
extra GPU work, so the audio is unchanged.
"""

from __future__ import annotations

import threading
from typing import Callable, Optional

_local = threading.local()


def set_check(fn: Optional[Callable[[], None]]) -> None:
    _local.check = fn


def get_check() -> Optional[Callable[[], None]]:
    return getattr(_local, "check", None)


def poll() -> None:
    fn = getattr(_local, "check", None)
    if fn is not None:
        fn()
