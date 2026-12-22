"""Generic loopback serve loop — engine-agnostic.

Extracted verbatim (behaviour-preserving) from the diffusion runtime's
``__main__.py``.  Binds 127.0.0.1:<port>, prints ``<handshake_token><port>``
on stdout for the C++ node to parse, then serves one or more connections,
driving each frame through ``worker.handle`` and writing the results back.

The only engine-specific input is the handshake token, which comes from the
engine's :class:`~gpunet_runtime.engine.EngineManifest`.
"""

from __future__ import annotations

import logging
import socket
import sys
import threading

log = logging.getLogger("gpunet_runtime.serve")


def _parent_death_watchdog() -> None:
    """Exit if the launching node dies, so we don't linger as a GPU-resident
    orphan.  Thread-safe (unlike PR_SET_PDEATHSIG): when the parent process
    exits, this worker is reparented (ppid changes to 1 or a subreaper), which
    we detect and act on.  Polls cheaply on a daemon thread."""
    import os
    import time
    orig_ppid = os.getppid()
    while True:
        time.sleep(3)
        ppid = os.getppid()
        if ppid != orig_ppid or ppid == 1:
            log.info("launching node (ppid %d→%d) gone; worker exiting", orig_ppid, ppid)
            os._exit(0)


def serve_forever(worker, port: int, handshake_token: str) -> None:
    """Bind, announce the listen port, and serve connections until killed.

    ``port=0`` lets the OS pick an ephemeral port; the chosen port is printed
    after ``handshake_token`` so the launcher can connect.
    """
    threading.Thread(target=_parent_death_watchdog, daemon=True).start()
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", port))
    srv.listen(4)
    actual_port = srv.getsockname()[1]

    # The agent reads stdout for the listening port — line-buffered.
    print(f"{handshake_token}{actual_port}", flush=True)
    log.info("worker listening on 127.0.0.1:%d", actual_port)

    try:
        while True:
            conn, addr = srv.accept()
            log.info("accept %s", addr)
            t = threading.Thread(target=_serve_conn, args=(conn, worker), daemon=True)
            t.start()
    except KeyboardInterrupt:
        log.info("shutting down")
        srv.close()
        sys.exit(0)


def _serve_conn(conn: socket.socket, worker) -> None:
    # Imported here so this module stays import-light until a connection lands.
    from gpunet_runtime.wire import recv_frame, send_frame, send_progress

    # Install the progress hook for this connection.  Writes are serialised
    # because the socket is single-threaded per connection here (one _serve
    # thread owns conn).  If we ever multiplex, this needs a lock.
    worker.progress = lambda ev: send_progress(conn, ev)
    try:
        while True:
            frame = recv_frame(conn)
            for out in worker.handle(frame):
                send_frame(conn, out)
    except (ConnectionError, OSError) as e:
        log.info("conn closed: %s", e)
    except Exception as e:  # noqa: BLE001 — worker bugs must not kill the listener
        log.exception("worker crash: %s", e)
    finally:
        worker.progress = None
        try:
            conn.close()
        except Exception:
            pass
