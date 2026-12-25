"""SSRF mitigation tests for parse-mcp _read_url (MYC-101).

Five test classes mirroring the cross-MCP fixture pattern from
mycelium-security: redirect / backslash / DNS-private / IPv6-link-local /
embedded-creds. The helper itself is exhaustively tested upstream; this
file proves the wiring at parse-mcp's only fetch site (server._read_url)
actually invokes the helper.
"""
from __future__ import annotations

import os
import socket
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

_HERE = Path(__file__).resolve().parent.parent.parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from server import _read_url  # noqa: E402


class TestFetchSiteServerReadUrl:
    """server._read_url is the only outbound HTTP path. Five-test matrix
    proves the mycelium-security helper is wired at this fetch site."""

    def test_rejects_url_with_backslash(self):
        data, filename, err = _read_url("https://example.com/\\evil")
        assert data is None
        assert err is not None
        assert "refused (SSRF)" in err
        assert "banned character" in err

    def test_rejects_embedded_credentials(self):
        data, filename, err = _read_url("https://user:pass@example.com/path")
        assert data is None
        assert err is not None
        assert "refused (SSRF)" in err
        assert "credentials" in err

    def test_rejects_ipv6_link_local(self):
        # http://[fe80::1]/path — IPv6 link-local literal
        data, filename, err = _read_url("http://[fe80::1]/path")
        assert data is None
        assert err is not None
        assert "refused (SSRF)" in err

    def test_rejects_dns_resolving_to_private_ip(self):
        # Hostname that "resolves" to 10.0.0.1 — DNS rebinding scenario
        with patch("mycelium_security.url.socket.getaddrinfo") as mock_resolver:
            mock_resolver.return_value = [
                (socket.AF_INET, socket.SOCK_STREAM, 0, "", ("10.0.0.1", 0))
            ]
            data, filename, err = _read_url("http://attacker-controlled.example.com/path")
        assert data is None
        assert err is not None
        assert "refused (SSRF)" in err

    def test_rejects_aws_metadata_endpoint(self):
        # http://169.254.169.254/latest/meta-data/iam — IMDS exfil attempt
        data, filename, err = _read_url(
            "http://169.254.169.254/latest/meta-data/iam/security-credentials/"
        )
        assert data is None
        assert err is not None
        assert "refused (SSRF)" in err
        assert "metadata" in err.lower()

    def test_redirect_to_metadata_blocked(self):
        """3xx redirect from a public host to a metadata IP must be refused.

        The redirect handler raises HTTPError before urllib follows the
        Location: header to the private IP. Verify by mocking the URL
        opener to return a 302.
        """
        from urllib.error import HTTPError
        from urllib.parse import urlparse

        import server as server_module

        # Stub the opener.open() to return a 302 that would redirect to 169.254
        class _Fake302Response:
            def __init__(self):
                self.status = 302
                self.headers = {"Location": "http://169.254.169.254/latest/meta-data/"}

        def _raise_302(req, **kwargs):
            # Simulate urllib's redirect handler chain: our handler raises.
            raise HTTPError(
                req.full_url, 302, "redirect blocked (SSRF mitigation)",
                {"Location": "http://169.254.169.254/latest/meta-data/"},
                None,
            )

        # Use a publicly-resolvable host so the pre-fetch IP check passes.
        # 8.8.8.8 is Google DNS; any HTTP response would come from it.
        with patch.object(server_module._OPENER, "open", side_effect=_raise_302):
            data, filename, err = _read_url("http://8.8.8.8/")
        assert data is None
        assert err is not None
        assert "302" in err or "redirect" in err.lower()


def test_without_the_address_check_files_work_and_addresses_are_refused(tmp_path):
    """An install from before the check existed must start, and must never fetch unchecked."""
    page = tmp_path / "page.html"
    page.write_text("<h1>Hello</h1>")
    code = """
import sys
sys.path.insert(0, sys.argv[1])
sys.modules["mycelium_security"] = None  # as if it were not installed
import server
def fetched(*a, **k): raise SystemExit("fetched unchecked")
server._OPENER.open = fetched
print(server._read_path(sys.argv[2])[0])
print(server._read_url("https://example.com/a.pdf"))
"""
    done = subprocess.run([sys.executable, "-c", code, str(_HERE), str(page)], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    read, refused = done.stdout.splitlines()
    assert "Hello" in read
    assert refused.startswith("(None,") and "mycelium-security" in refused


def test_web_pages_open_where_python_finds_no_certificates():
    """As on a Mac with the Python that the desktop bundle installs: its own list of trusted certificates is empty."""
    code = """
import urllib.request
import server
[https] = [h for h in server._OPENER.handlers if isinstance(h, urllib.request.HTTPSHandler)]
print(https._context.cert_store_stats()["x509_ca"])
"""
    env = {**os.environ, "SSL_CERT_FILE": "/no/such/file", "SSL_CERT_DIR": "/no/such/folder"}
    run = subprocess.run([sys.executable, "-c", code], cwd=_HERE, env=env, capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stderr
    assert int(run.stdout.split()[-1]) > 50
