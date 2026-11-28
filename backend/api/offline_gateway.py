"""Gateway HTTP local com egress limitado ao backend interno do QuestForgeAI."""

from __future__ import annotations

from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
import json
import logging
import mimetypes
import os
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlsplit

logger = logging.getLogger("questforge.local_gateway")
MAX_REQUEST_BYTES = 16 * 1024
HOP_BY_HOP_HEADERS = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers", "transfer-encoding", "upgrade", "host", "content-length", "server", "date"}
STATIC_ROOT = Path(__file__).resolve().parents[2] / "frontend"
STATIC_FILES = {
    "/": STATIC_ROOT / "index.html",
    "/index.html": STATIC_ROOT / "index.html",
    "/assets/app.js": STATIC_ROOT / "assets" / "app.js",
    "/assets/styles.css": STATIC_ROOT / "assets" / "styles.css",
    "/assets/questforge-mark.svg": STATIC_ROOT / "assets" / "questforge-mark.svg",
}


def apply_egress_firewall(upstream_ip: str, upstream_port: int, internal_cidr: str) -> None:
    destination = ipaddress.ip_address(upstream_ip)
    network = ipaddress.ip_network(internal_cidr, strict=True)
    if destination not in network:
        raise ValueError("O upstream precisa pertencer à rede interna configurada.")
    commands = [
        ["iptables", "-w", "-F", "OUTPUT"],
        ["iptables", "-w", "-A", "OUTPUT", "-o", "lo", "-j", "ACCEPT"],
        ["iptables", "-w", "-A", "OUTPUT", "-m", "conntrack", "--ctstate", "ESTABLISHED,RELATED", "-j", "ACCEPT"],
        ["iptables", "-w", "-A", "OUTPUT", "-p", "tcp", "-d", f"{destination}/32", "--dport", str(upstream_port), "-j", "ACCEPT"],
        ["iptables", "-w", "-P", "OUTPUT", "DROP"],
    ]
    for command in commands:
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)


class LocalApiGateway(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    upstream_ip = "10.203.14.2"
    upstream_port = 8000

    def do_GET(self):
        path = urlsplit(self.path).path
        if path in STATIC_FILES:
            self._serve_static(STATIC_FILES[path])
        else:
            self._forward()

    def do_HEAD(self):
        path = urlsplit(self.path).path
        if path in STATIC_FILES:
            self._serve_static(STATIC_FILES[path], head_only=True)
        else:
            self._forward()

    def do_POST(self):
        self._forward()

    def do_OPTIONS(self):
        self._forward()

    def _serve_static(self, path: Path, head_only: bool = False):
        try:
            payload = path.read_bytes()
        except OSError:
            self.send_error(404, "Arquivo da interface não encontrado")
            return
        content_type, _ = mimetypes.guess_type(path.name)
        if content_type is None:
            content_type = "application/octet-stream"
        if content_type.startswith(("text/", "application/javascript", "image/svg+xml")):
            content_type += "; charset=utf-8"
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; font-src 'self'; connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'")
        self.send_header("Connection", "close")
        self.end_headers()
        if not head_only:
            self.wfile.write(payload)
        self.close_connection = True

    def _forward(self):
        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self.send_error(400, "Content-Length inválido")
            return
        if content_length < 0 or content_length > MAX_REQUEST_BYTES:
            self.send_error(413, "Solicitação excede o limite local")
            return

        body = self.rfile.read(content_length) if content_length else None
        headers = {
            key: value
            for key, value in self.headers.items()
            if key.casefold() not in HOP_BY_HOP_HEADERS
        }
        headers["Content-Length"] = str(content_length)
        upstream = HTTPConnection(self.upstream_ip, self.upstream_port, timeout=60)
        try:
            upstream.request(self.command, self.path, body=body, headers=headers)
            response = upstream.getresponse()
            payload = response.read()
            self.send_response(response.status, response.reason)
            for key, value in response.getheaders():
                if key.casefold() not in HOP_BY_HOP_HEADERS:
                    if key.casefold() == "content-type" and value.casefold().startswith("application/json") and "charset=" not in value.casefold():
                        value += "; charset=utf-8"
                    self.send_header(key, value)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Connection", "close")
            self.end_headers()
            if payload:
                self.wfile.write(payload)
            self.close_connection = True
        except Exception:
            logger.exception("Falha ao encaminhar solicitação ao backend interno")
            payload = json.dumps({"detail": "Backend local indisponível."}).encode("utf-8")
            self.send_response(502)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(payload)
            self.close_connection = True
        finally:
            upstream.close()

    def log_message(self, fmt, *args):
        logger.info("%s - %s", self.address_string(), fmt % args)


def main() -> None:
    if os.geteuid() != 0:
        raise SystemExit("O gateway precisa configurar o firewall antes de reduzir privilégios.")
    upstream_ip = os.environ.get("QUESTFORGE_UPSTREAM_IP", "10.203.14.2")
    upstream_port = int(os.environ.get("QUESTFORGE_UPSTREAM_PORT", "8000"))
    internal_cidr = os.environ.get("QUESTFORGE_INTERNAL_CIDR", "10.203.14.0/28")
    apply_egress_firewall(upstream_ip, upstream_port, internal_cidr)
    LocalApiGateway.upstream_ip = upstream_ip
    LocalApiGateway.upstream_port = upstream_port

    os.setgroups([])
    os.setgid(10001)
    os.setuid(10001)
    effective_uid = os.geteuid()
    if effective_uid == 0:
        raise SystemExit("O gateway não reduziu os privilégios administrativos.")

    logging.basicConfig(level=logging.INFO, stream=sys.stdout, format="%(asctime)s %(levelname)s %(message)s")
    server = ThreadingHTTPServer(("0.0.0.0", 8000), LocalApiGateway)
    server.daemon_threads = True
    logger.info("Gateway local ativo; egress permitido somente para %s:%d", upstream_ip, upstream_port)
    server.serve_forever()


if __name__ == "__main__":
    main()
