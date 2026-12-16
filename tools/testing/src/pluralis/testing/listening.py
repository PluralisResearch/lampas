"""A test stand-in's listening socket, closed so that the thread waiting in its accept() ends with it.

Linux wakes a thread waiting in accept() when its socket is shut down, never when another thread closes it, and until
the thread wakes it holds the descriptor number accept() took for the connection it waits for. A test process that left
one such thread behind for each stand-in it closed would reach number 1,024 within a few thousand tests, past which
select() refuses every new descriptor. macOS refuses to shut down a socket that isn't connected (ENOTCONN) and wakes
the accept on the close instead. Used by the placement tests' listeners and proxies and the TLS ring test's relay.
"""

import socket
import sys
import threading


def close_listening(server: socket.socket, accepting: threading.Thread) -> None:
    """Close the listening socket `server` and return once `accepting`, the thread waiting in its accept(), has ended,
    as it does when its accept() raises OSError."""
    if sys.platform == "linux":
        server.shutdown(socket.SHUT_RDWR)
    server.close()
    accepting.join()
