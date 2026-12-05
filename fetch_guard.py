"""HTTP sessions that only connect to public internet addresses.

URLs a model chooses (planner and validator queries, ranker picks, chat tool calls) and search-result URLs go
through public_session(). Its connections check the peer address of every socket they open, after connect and
before any bytes are sent, so DNS answers, redirects and DNS rebinding all meet the same check. Loopback, private,
link-local, CGNAT (the tailnet's 100.64/10), unique-local, multicast and reserved addresses are refused.

Operator-configured Direct Fetch URLs (agent direct_sources) use a plain session: they may name the local intel
inbox on 127.0.0.1.
"""
import ipaddress

import requests
from requests.adapters import HTTPAdapter
from urllib3.connection import HTTPConnection, HTTPSConnection
from urllib3.connectionpool import HTTPConnectionPool, HTTPSConnectionPool


class BlockedAddress(Exception):
    """A connection reached a non-public address. Deliberately not an OSError, so urllib3 doesn't retry or wrap it."""


def is_public(addr: str) -> bool:
    """True for a globally routable unicast address (IPv4-mapped IPv6 is judged by its IPv4 part)."""
    try:
        ip = ipaddress.ip_address(addr.split("%", 1)[0])
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:
        ip = ip.ipv4_mapped
    return ip.is_global and not ip.is_multicast


def _check_peer(sock) -> None:
    peer = sock.getpeername()[0]
    if not is_public(peer):
        sock.close()
        raise BlockedAddress(f"blocked: non-public address {peer}")


class _PublicHTTPConnection(HTTPConnection):
    def _new_conn(self):
        sock = super()._new_conn()
        _check_peer(sock)
        return sock


class _PublicHTTPSConnection(HTTPSConnection):
    def _new_conn(self):
        sock = super()._new_conn()
        _check_peer(sock)
        return sock


class _PublicHTTPPool(HTTPConnectionPool):
    ConnectionCls = _PublicHTTPConnection


class _PublicHTTPSPool(HTTPSConnectionPool):
    ConnectionCls = _PublicHTTPSConnection


class _PublicAdapter(HTTPAdapter):
    def init_poolmanager(self, *args, **kwargs):
        super().init_poolmanager(*args, **kwargs)
        self.poolmanager.pool_classes_by_scheme = {"http": _PublicHTTPPool, "https": _PublicHTTPSPool}


def public_session() -> requests.Session:
    """A session whose every connection, redirects included, must reach a public address. Proxy environment
    variables are ignored: a proxy's address would be the peer checked."""
    s = requests.Session()
    s.trust_env = False
    s.mount("http://", _PublicAdapter())
    s.mount("https://", _PublicAdapter())
    return s
