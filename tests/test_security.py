import pytest

from common.exceptions import InvalidURLError
from services.security_service import check_redirect_target, is_public_address, validate_url


@pytest.mark.parametrize("url,kind", [
    ("https://www.youtube.com/watch?v=dQw4w9WgXcQ", "youtube"),
    ("https://youtu.be/dQw4w9WgXcQ", "youtube"),
    ("https://www.youtube.com/shorts/abcdefghijk", "youtube"),
    ("https://www.loom.com/share/0123456789abcdef", "loom"),
    ("https://93.184.216.34/clip.mp4", "direct"),
])
def test_valid_urls(url, kind):
    assert validate_url(url).kind == kind


@pytest.mark.parametrize("url", [
    "", "   ", "not a url", "ftp://example.com/a.mp4", "file:///etc/passwd", "javascript:alert(1)",
    "http://localhost/clip.mp4", "http://127.0.0.1/clip.mp4", "http://10.0.0.5/clip.mp4",
    "http://192.168.1.10/clip.mp4", "http://169.254.169.254/latest/meta-data/clip.mp4", "http://[::1]/clip.mp4",
    "https://user:pass@93.184.216.34/clip.mp4", "https://93.184.216.34:8080/clip.mp4",
    "https://93.184.216.34/page.html", "https://www.youtube.com/", "https://www.loom.com/",
    "https://www.youtube.com/watch?x=1", "https://93.184.216.34/a b.mp4", "https://" + "a" * 3000 + ".com/x.mp4",
])
def test_rejected_urls(url):
    with pytest.raises(InvalidURLError):
        validate_url(url)


def test_public_address_helper():
    assert is_public_address("8.8.8.8")
    assert not is_public_address("10.1.2.3")
    assert not is_public_address("127.0.0.1")
    assert not is_public_address("garbage")


def test_redirect_guard():
    check_redirect_target("https://93.184.216.34/x.mp4")
    with pytest.raises(InvalidURLError):
        check_redirect_target("http://127.0.0.1/x.mp4")
    with pytest.raises(InvalidURLError):
        check_redirect_target("gopher://93.184.216.34/")


@pytest.mark.parametrize("url", [
    "https://user@93.184.216.34/x.mp4",
    "https://93.184.216.34:8080/x.mp4",
    "https://93.184.216.34:invalid/x.mp4",
])
def test_redirect_guard_rejects_credentials_and_unexpected_ports(url):
    with pytest.raises(InvalidURLError):
        check_redirect_target(url)
