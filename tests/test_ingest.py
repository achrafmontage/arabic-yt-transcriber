import sys
import types

import pytest

from transcriber.errors import IngestError
from transcriber.ingest import ingest, is_youtube_url
from transcriber.ingest.metadata import metadata_from_info


@pytest.mark.parametrize(
    "url,expected",
    [
        ("https://www.youtube.com/watch?v=abc", True),
        ("https://youtu.be/abc", True),
        ("youtube.com/watch?v=abc", True),
        ("https://m.youtube.com/watch?v=abc", True),
        ("https://vimeo.com/123", False),
        ("https://evil.com/youtube.com/", False),
        ("/tmp/video.mp4", False),
    ],
)
def test_is_youtube_url(url, expected):
    assert is_youtube_url(url) is expected


def test_metadata_from_info_handles_missing_fields():
    m = metadata_from_info(
        {
            "id": "x1",
            "title": "درس",
            "duration": 61,
            "channel": "قناة",
            "chapters": [{"start_time": 0, "end_time": 30, "title": "مقدمة"}],
        }
    )
    assert m.id == "x1" and m.uploader == "قناة" and m.duration == 61
    assert m.chapters[0].title == "مقدمة" and m.description == ""


def test_ingest_local_file(tmp_path):
    f = tmp_path / "lecture.mp3"
    f.write_bytes(b"x")
    r = ingest(str(f), tmp_path)
    assert r.path == f and r.metadata.title == "lecture"


def test_ingest_rejects_unknown_source(tmp_path):
    with pytest.raises(IngestError):
        ingest("not-a-file-or-url", tmp_path)


def _fake_yt_dlp(info, written):
    class FakeYDL:
        def __init__(self, opts):
            self.opts = opts

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def extract_info(self, url, download=False):
            return info

        def process_ie_result(self, i, download=True):
            written.write_bytes(b"audio")
            return {**i, "requested_downloads": [{"filepath": str(written)}]}

    mod = types.ModuleType("yt_dlp")
    mod.YoutubeDL = FakeYDL
    return mod


def test_youtube_download_with_fake_ytdlp(tmp_path, monkeypatch):
    info = {"id": "abc", "title": "T", "duration": 100}
    out = tmp_path / "abc.webm"
    monkeypatch.setitem(sys.modules, "yt_dlp", _fake_yt_dlp(info, out))
    r = ingest("https://youtu.be/abc", tmp_path)
    assert r.path == out and r.metadata.id == "abc"


def test_youtube_duration_limit(tmp_path, monkeypatch):
    from transcriber.config import IngestConfig

    info = {"id": "abc", "title": "T", "duration": 99999}
    monkeypatch.setitem(sys.modules, "yt_dlp", _fake_yt_dlp(info, tmp_path / "a.webm"))
    with pytest.raises(IngestError, match="longer than"):
        ingest("https://youtu.be/abc", tmp_path, IngestConfig(max_duration_s=3600))
