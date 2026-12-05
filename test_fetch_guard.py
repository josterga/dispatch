"""fetch_guard: public-only sessions for model-chosen URLs.  Run: python3 -m unittest test_fetch_guard"""
import socket
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

import requests

import fetch_guard


class IsPublic(unittest.TestCase):
    def test_refused(self):
        for a in ["127.0.0.1", "127.1.2.3", "0.0.0.0", "10.0.0.5", "172.16.0.1", "192.168.1.1",
                  "169.254.169.254", "100.64.0.1", "100.101.102.103", "224.0.0.251", "255.255.255.255",
                  "::1", "::", "fe80::1", "fe80::1%en0", "fd7a:115c:a1e0::1", "ff02::1",
                  "::ffff:127.0.0.1", "::ffff:10.0.0.1", "not-an-ip", ""]:
            with self.subTest(a=a):
                self.assertFalse(fetch_guard.is_public(a))

    def test_allowed(self):
        for a in ["1.1.1.1", "93.184.215.14", "2606:4700:4700::1111", "::ffff:1.1.1.1"]:
            with self.subTest(a=a):
                self.assertTrue(fetch_guard.is_public(a))


class _Hits(BaseHTTPRequestHandler):
    hits: list = []
    redirect_to = None

    def do_GET(self):
        type(self).hits.append(self.path)
        if self.redirect_to:
            self.send_response(302)
            self.send_header("Location", self.redirect_to)
            self.end_headers()
            return
        body = b"inbox text"
        self.send_response(200)
        self.send_header("Content-Type", "text/plain")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


def _serve(handler):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


class Session(unittest.TestCase):
    """Real loopback servers. A peer port listed in `public` stands in for a public host."""

    def setUp(self):
        class Target(_Hits):
            hits = []
        class Hop(_Hits):
            hits = []
        self.Target, self.Hop = Target, Hop
        self.target = _serve(Target)
        self.hop = _serve(Hop)
        Hop.redirect_to = f"http://127.0.0.1:{self.target.server_port}/new?group=news"
        self.public: set = set()
        real = fetch_guard._check_peer

        def check(sock):
            if sock.getpeername()[1] not in self.public:
                real(sock)
        p = mock.patch.object(fetch_guard, "_check_peer", check)
        p.start()
        self.addCleanup(p.stop)

    def tearDown(self):
        for s in (self.target, self.hop):
            s.shutdown()
            s.server_close()

    def test_loopback_refused_before_request_sent(self):
        with fetch_guard.public_session() as s, self.assertRaises(fetch_guard.BlockedAddress):
            s.get(f"http://127.0.0.1:{self.target.server_port}/new?group=news", timeout=5)
        self.assertEqual(self.Target.hits, [])

    def test_localhost_name_refused(self):
        with fetch_guard.public_session() as s, self.assertRaises(fetch_guard.BlockedAddress):
            s.get(f"http://localhost:{self.target.server_port}/", timeout=5)
        self.assertEqual(self.Target.hits, [])

    def test_redirect_from_public_to_loopback_refused(self):
        self.public = {self.hop.server_port}
        with fetch_guard.public_session() as s, self.assertRaises(fetch_guard.BlockedAddress):
            s.get(f"http://127.0.0.1:{self.hop.server_port}/", timeout=5)
        self.assertEqual(len(self.Hop.hits), 1)
        self.assertEqual(self.Target.hits, [])

    def test_public_peer_allowed(self):
        self.public = {self.target.server_port}
        with fetch_guard.public_session() as s:
            r = s.get(f"http://127.0.0.1:{self.target.server_port}/page", timeout=5)
        self.assertEqual(r.text, "inbox text")

    def test_public_name_resolving_to_loopback_refused(self):
        """The check uses the connected socket's address, so a name that resolves (or rebinds) to loopback fails."""
        real_gai = socket.getaddrinfo

        def gai(host, *a, **kw):
            return real_gai("127.0.0.1" if host == "rebind.example" else host, *a, **kw)
        with mock.patch("socket.getaddrinfo", gai):
            with fetch_guard.public_session() as s, self.assertRaises(fetch_guard.BlockedAddress):
                s.get(f"http://rebind.example:{self.target.server_port}/", timeout=5)
        self.assertEqual(self.Target.hits, [])

    def test_plain_session_still_reaches_loopback(self):
        with requests.Session() as s:
            r = s.get(f"http://127.0.0.1:{self.target.server_port}/new?group=x", timeout=5)
        self.assertEqual(r.status_code, 200)


if __name__ == "__main__":
    unittest.main()
