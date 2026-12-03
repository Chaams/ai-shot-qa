import subprocess
from xml.etree import ElementTree

import numpy as np
import pytest

import shotqa


def moving(count=40, speed=2, size=(90, 160)):
    """A bright orange square that crosses a grey picture."""
    frames = np.full((count, *size, 3), 0.2, np.float32)
    for i in range(count):
        frames[i, 30:60, 5 + i * speed:35 + i * speed] = (0.9, 0.5, 0.1)
    return frames


def failed(frames, **options):
    return {name for name, findings in shotqa.check(frames, **options).items() if findings}


def test_clean_shot_passes():
    frames = moving()
    assert failed(frames, reference=frames[0]) == set()


def test_frozen_frames():
    frames = moving()
    frames[10:20] = frames[10]
    assert shotqa.check(frames)["frozen"] == ["frames 10-19 do not change"]


def test_short_hold_is_allowed():
    frames = moving()
    frames[10:14] = frames[10]
    assert "frozen" not in failed(frames)


def test_black_frame_is_reported_once():
    frames = moving()
    reference = frames[0].copy()
    frames[12] = 0
    assert failed(frames, reference=reference) == {"black"}


def test_flash_is_not_also_a_jump():
    frames = moving()
    frames[12] = np.clip(frames[12] + 0.2, 0, 1)
    assert failed(frames) == {"flash"}


def test_jump():
    frames = moving()
    frames[20:] = np.roll(frames[20:], 40, axis=1)
    assert failed(frames) == {"jump"}


def test_loop():
    assert "loop" in failed(moving(), loop=True)
    there = moving(20)
    assert "loop" not in failed(np.concatenate((there, there[::-1])), loop=True)


def test_color_drift():
    frames = moving()
    reference = frames[0].copy()
    frames[30:] = frames[30:][..., [2, 0, 1]]
    assert failed(frames, reference=reference) == {"color"}


def test_wrong_start():
    frames = moving()
    assert "start" in failed(frames, reference=frames[-1])


@pytest.fixture
def clip(tmp_path):
    path = tmp_path / "clip.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=24:duration=2",
                    "-pix_fmt", "yuv420p", str(path)], check=True)
    return path


def test_command_line(clip, tmp_path, capsys):
    report = tmp_path / "junit.xml"
    assert shotqa.main([str(clip), "--fps", "24", "--size", "320x180"]) == 0
    assert shotqa.main([str(clip), "--size", "1280x720", "--junit", str(report)]) == 1
    assert "320x180" in capsys.readouterr().out
    suite = ElementTree.parse(report).getroot()
    assert (suite.get("tests"), suite.get("failures")) == ("5", "1")
    assert suite.find("testcase/failure").get("message") == "320x180"
