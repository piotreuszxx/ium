from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HOST = "0.0.0.0"
PORT = 5000


class StatusHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path != "/status":
            self.send_error(404)
            return
        body = "ok\ntrain: gotowy\n".encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        print("[status]", fmt % args, flush=True)


if __name__ == "__main__":
    print(f"Etap: serwer statusu nasłuchuje na {HOST}:{PORT}/status", flush=True)
    ThreadingHTTPServer((HOST, PORT), StatusHandler).serve_forever()
