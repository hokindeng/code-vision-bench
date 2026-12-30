"""Lets an agent in the container call Gemini, and nothing else at Google. Python 3.9 or newer, standard library only.

    python gemini_relay.py                    # on your computer, in a second terminal. Listens on http://172.17.0.1:8790
    export GEMINI_API_KEY=... GOOGLE_GEMINI_BASE_URL=http://172.17.0.1:8790
    harbor run -c ... -a gemini-cli -m gemini/YOUR-MODEL

Google serves its public storage under the same addresses as generativelanguage.googleapis.com, and the reference
answers of TAP-Vid are in that storage. A container that may talk to the model host can therefore ask it for them. With
the relay it cannot talk to Google at all: it reaches only this program, which passes on calls to a model and refuses
everything else. The key stays in the request, and nothing is stored or printed except the path and the status.
"""

import argparse
import http.client
import re
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

GOOGLE = "generativelanguage.googleapis.com"
MODEL_CALL = re.compile(
    r"/v1(?:alpha|beta)?/models(?:/[\w.-]+(?::(?:generateContent|streamGenerateContent|countTokens))?)?(?:\?[\w.=&%-]*)?",
    re.A,
)
PASSED_ON = ("content-type", "x-goog-api-key", "x-goog-api-client", "user-agent")
LARGEST_BODY = 100_000_000


class Relay(BaseHTTPRequestHandler):
    def relay(self):
        self.close_connection = True
        size = self.headers.get("Content-Length", "0")
        if not MODEL_CALL.fullmatch(self.path):
            return self.send_error(403, "Only calls to a model pass")
        if "Transfer-Encoding" in self.headers or not (size.isascii() and size.isdigit()) or int(size) > LARGEST_BODY:
            return self.send_error(400, "The body needs a Content-Length of at most 100 MB")
        body = self.rfile.read(int(size))
        google = http.client.HTTPSConnection(GOOGLE, timeout=600)  # always this name, also in the Host header
        try:
            headers = {name: self.headers[name] for name in PASSED_ON if name in self.headers}
            try:
                google.request(self.command, self.path, body or None, headers)
                answer = google.getresponse()
            except (OSError, http.client.HTTPException) as error:
                return self.send_error(502, "Google does not answer", str(error))
            self.send_response(answer.status)
            self.send_header("Content-Type", answer.headers.get("Content-Type", "application/json"))
            self.send_header("Connection", "close")
            self.end_headers()
            while chunk := answer.read1(1 << 16):  # as it arrives, for streamed answers
                self.wfile.write(chunk)
        finally:
            google.close()

    do_GET = do_POST = relay

    def log_request(self, code="-", size="-"):
        print(
            self.command, self.path.split("?")[0], int(code), file=sys.stderr, flush=True
        )  # the query may hold the key

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bind", default="172.17.0.1", help="address of this computer on Docker's default network")
    parser.add_argument("--port", type=int, default=8790)
    options = parser.parse_args()
    print(f"Relay to {GOOGLE} on http://{options.bind}:{options.port}", file=sys.stderr, flush=True)
    ThreadingHTTPServer((options.bind, options.port), Relay).serve_forever()
