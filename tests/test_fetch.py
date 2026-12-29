"""Offline: the file list is outside input, so a changed link must never be opened."""

import urllib.request

import pytest

import fetch

GOOD = "https://download.open.fda.gov/device/event/2020q1/device-event-0001-of-0009.json.zip"
BAD = ["http://download.open.fda.gov/a.zip", "file:///etc/passwd", "https://localhost/a.zip", "https://169.254.169.254/",
       "https://download.open.fda.gov.example.com/a.zip", "https://download.open.fda.gov@example.com/a.zip",
       "https://api.fda.gov:8443/a.zip", "https://example.com/?api.fda.gov", "//api.fda.gov/a.zip", ""]


def test_expected_links_pass():
    for url in (GOOD, fetch.INDEX_URL, fetch.GUDID_URL):
        assert fetch.check_url(url) == url


@pytest.mark.parametrize("url", BAD)
def test_other_links_are_refused_before_and_after_a_redirect(url, monkeypatch, tmp_path):
    monkeypatch.setattr(fetch.OPENER, "open", lambda *a, **k: pytest.fail("a refused link was opened"))
    with pytest.raises(ValueError, match="refused"):
        fetch.download(url, tmp_path / "part.zip")
    redirects = next(h for h in fetch.OPENER.handlers if isinstance(h, urllib.request.HTTPRedirectHandler))
    with pytest.raises(ValueError, match="refused"):
        redirects.redirect_request(urllib.request.Request(GOOD), None, 302, "Found", {}, url)


def test_a_redirect_to_an_expected_host_is_followed():
    assert fetch.CheckedRedirects().redirect_request(urllib.request.Request(GOOD), None, 302, "Found", {}, GOOD).full_url == GOOD
