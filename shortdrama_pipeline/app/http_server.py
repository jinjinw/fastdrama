"""Bounded HTTP request execution for the dependency-free local web app."""

from __future__ import annotations

import sys
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor
from http.server import ThreadingHTTPServer


class BoundedThreadingHTTPServer(ThreadingHTTPServer):
    """Threading HTTP server with bounded workers and queued connections."""

    daemon_threads = True

    def __init__(
        self,
        *args,
        max_workers: int,
        queue_size: int,
        **kwargs,
    ) -> None:
        self.request_queue_size = max(1, int(queue_size))
        super().__init__(*args, **kwargs)
        self._request_executor = ThreadPoolExecutor(
            max_workers=max(1, int(max_workers)),
            thread_name_prefix="shortdrama-http",
        )
        self._request_semaphore = threading.BoundedSemaphore(
            max(1, int(max_workers)) + self.request_queue_size
        )

    def process_request(self, request, client_address) -> None:
        if not self._request_semaphore.acquire(blocking=False):
            try:
                request.sendall(
                    b"HTTP/1.1 503 Service Unavailable\r\n"
                    b"Connection: close\r\nContent-Length: 0\r\n\r\n"
                )
            except Exception:
                pass
            self.shutdown_request(request)
            return
        try:
            self._request_executor.submit(
                self.process_request_thread,
                request,
                client_address,
            )
        except Exception:
            self._request_semaphore.release()
            self.shutdown_request(request)
            raise

    def process_request_thread(self, request, client_address) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._request_semaphore.release()

    def handle_error(self, request, client_address) -> None:
        del request
        try:
            sys.__stderr__.write(
                f"Exception occurred during processing of request from {client_address}\n"
            )
            traceback.print_exc(file=sys.__stderr__)
            sys.__stderr__.flush()
        except Exception:
            pass

    def server_close(self) -> None:
        super().server_close()
        self._request_executor.shutdown(wait=True, cancel_futures=False)
