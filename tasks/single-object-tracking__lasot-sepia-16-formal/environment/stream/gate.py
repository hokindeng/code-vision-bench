"""What the two helper containers have in common: a request counts only if all of it arrives at once.

The agent's container can reach the helper container only during the agent's phase. When that phase ends, Harbor closes
this way for new connections. One that is already open would survive, so no connection is kept: every answer ends it, and
a request has to be complete within REQUEST_SECONDS after the connection was opened. Harbor needs longer than that to
switch the network, so when the phase is over nothing can be handed in any more, not even by a program that the agent
left running with half a request sent.
"""
import io
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

REQUEST_SECONDS = 1.0
IDLE_SECONDS = 60.0


class Refused(Exception):
    def __init__(self, status, text):
        super().__init__(text)
        self.status = status


class InTime(io.RawIOBase):
    """Reads from a socket until the time for the whole request is over."""

    def __init__(self, connection):
        self.connection, self.end = connection, time.monotonic() + REQUEST_SECONDS

    def readable(self):
        return True

    def readinto(self, buffer):
        left = self.end - time.monotonic()
        if left <= 0:
            raise TimeoutError("the request did not arrive in time")
        self.connection.settimeout(left)
        return self.connection.recv_into(buffer)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True

    def setup(self):
        super().setup()
        self.incoming = InTime(self.connection)
        self.rfile = io.BufferedReader(self.incoming)

    def send(self, status, body, kind="application/json"):
        self.connection.settimeout(IDLE_SECONDS)
        self.close_connection = True
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def answer(self, make):
        """Send what make() returns, bytes as they are and anything else as JSON."""
        try:
            result = make()
        except Refused as refusal:
            self.send(refusal.status, json.dumps({"error": str(refusal)}).encode())
        else:
            if isinstance(result, bytes):
                self.send(200, result, "application/octet-stream")
            else:
                self.send(200, json.dumps(result).encode())

    def length(self):
        """The size of the body, or None if it is not given."""
        text = self.headers.get("Content-Length", "")
        return int(text) if text.isascii() and text.isdigit() and len(text) <= 15 else None

    def body(self, limit):
        """The whole body. One that is too large is read and dropped, so that the client gets the answer."""
        left = self.length()
        if left is None:
            raise Refused(400, "Content-Length is missing")
        small, body = left <= limit, b""
        while left > 0:
            chunk = self.rfile.read1(min(left, 1 << 16))
            if not chunk:
                raise Refused(400, "The request is not complete")
            left -= len(chunk)
            body += chunk if small else b""
        if not small:
            raise Refused(413, f"The request is larger than {limit:,} bytes")
        return body

    def log_message(self, *args):
        pass


class Server(ThreadingHTTPServer):
    request_queue_size = 128

    def handle_error(self, request, client_address):
        if not isinstance(sys.exception(), OSError):  # a client that is gone needs no answer
            super().handle_error(request, client_address)
