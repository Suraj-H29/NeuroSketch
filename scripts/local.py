"""Isolated loopback server for browser automation."""

from contextlib import contextmanager
from threading import Thread

from werkzeug.serving import make_server

from app import create_app


@contextmanager
def serve():
    server = make_server("127.0.0.1", 0, create_app())
    worker = Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        yield f'http://127.0.0.1:{server.server_port}/'
    finally:
        server.shutdown()
        worker.join()
        server.server_close()
