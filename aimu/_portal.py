"""Close every open anyio blocking portal before the interpreter starts finalizing.

The sync ``MCPClient`` and ``RemoteAgent`` each drive an async SDK through
``anyio.from_thread.start_blocking_portal()``, entered by hand and held for the object's lifetime.
Stopping a portal is a cross-thread call into its event loop, and once the interpreter is
finalizing, that loop's thread can no longer run, so the call never returns and the process never
exits.

Two paths reach that call during finalization. The owner's ``__del__`` is guarded with
``sys.is_finalizing()``. The other cannot be guarded from outside: the suspended
``start_blocking_portal`` generator stops the portal in its own ``finally`` when it is collected.
That happens to any unclosed owner still alive at shutdown and freed by the final GC pass, such as
one reachable only from a reference cycle (a failed pytest test's stored traceback is one).

So each owner registers here once its portal is running, and an ``atexit`` hook closes whatever is
still open. ``atexit`` runs before finalization, while the portal threads still answer, which leaves
the generator's finalizer nothing to do.
"""

from __future__ import annotations

import atexit
import logging
import weakref
from typing import Any

logger = logging.getLogger(__name__)

# Weak, so registering never keeps an owner alive: one freed earlier closes itself in __del__.
_open_owners: weakref.WeakSet[Any] = weakref.WeakSet()


def close_before_exit(owner: Any) -> None:
    """Have ``owner.close()`` called at interpreter exit if it is still alive then."""
    _open_owners.add(owner)


def close_open_portals() -> None:
    """Close every registered owner still alive. Each owner's ``close()`` must be idempotent."""
    for owner in list(_open_owners):
        try:
            owner.close()
        except Exception:
            logger.warning("Could not close %r before interpreter exit", owner, exc_info=True)


atexit.register(close_open_portals)
