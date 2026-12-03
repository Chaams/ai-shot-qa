"""Automatic checks on a generated or rendered shot: frozen, black or flashing frames, jumps, loop, drift from a reference."""
import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

WIDTH = 160  # analysis width; small on purpose, so that grain and compression do not count
LIMITS = {
    "frozen_diff": 0.0004,   # mean change between two frames, on a 0-1 scale
    "frozen_run": 6,         # this many still transitions in a row
    "black_level": 0.08,     # 99th percentile of luma
    "flash_delta": 0.04,     # luma against the median of the neighbours
    "jump_ratio": 6.0,       # change against the median change of the shot
    "jump_floor": 0.02,
    "loop_ratio": 3.0,
    "start_match": 0.90,     # correlation of the first frame with the reference
    "color_match": 0.50,     # palette shared with the reference, worst frame
}


def probe(path):
    command = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-of", "json",
               "-show_entries", "stream=width,height,r_frame_rate", str(path)]
    stream = json.loads(subprocess.run(command, check=True, capture_output=True).stdout)["streams"][0]
    top, bottom = map(int, stream["r_frame_rate"].split("/"))
    return stream["width"], stream["height"], top / bottom


def load(path, size=None):
    """Frames as an array (n, height, WIDTH, 3) between 0 and 1."""
    width, height, _ = probe(path)
    rows = size or max(2, round(height * WIDTH / width))
    command = ["ffmpeg", "-v", "error", "-i", str(path), "-vf", f"scale={WIDTH}:{rows}:flags=area",
               "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = subprocess.run(command, check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, rows, WIDTH, 3).astype(np.float32) / 255


def runs(mask):
    """Start and end (included) of every run of True."""
    edges = np.flatnonzero(np.diff(np.concatenate(([0], np.asarray(mask, np.int8), [0]))))
    return [(int(a), int(b) - 1) for a, b in zip(edges[::2], edges[1::2])]


def palette(image):
    """Histogram of hue-like coordinates, weighted by how colourful each pixel is."""
    weight = image.max(-1) - image.min(-1)
    share = image / np.maximum(image.sum(-1, keepdims=True), 1e-3)
    grid, _, _ = np.histogram2d(share[..., 0].ravel(), share[..., 1].ravel(), bins=12, range=[[0, 1], [0, 1]],
                                weights=weight.ravel())
    return grid / max(grid.sum(), 1e-6)


def check(frames, reference=None, loop=False, limits=LIMITS):
    """Return {check name: list of findings}. An empty list means the check passed."""
    luma = frames @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    change = np.abs(np.diff(luma, axis=0)).mean((1, 2))
    level = luma.mean((1, 2))
    usual = float(np.median(change))
    report = {"frozen": [], "black": [], "flash": [], "jump": []}

    for a, b in runs(change < limits["frozen_diff"]):
        if b - a + 1 >= limits["frozen_run"]:
            report["frozen"].append(f"frames {a}-{b + 1} do not change")
    dark = np.percentile(luma, 99, axis=(1, 2)) < limits["black_level"]
    report["black"] = [f"frames {a}-{b} are black" for a, b in runs(dark)]

    padded = np.pad(level, 2, mode="edge")
    around = np.median(np.lib.stride_tricks.sliding_window_view(padded, 5), axis=1)
    flash = (np.abs(level - around) > limits["flash_delta"]) & ~dark
    report["flash"] = [f"frame {a}: brightness {level[a] - around[a]:+.2f}" for a, _ in runs(flash)]

    explained = flash | dark
    for i in np.flatnonzero(change > max(limits["jump_ratio"] * usual, limits["jump_floor"])):
        if not (explained[i] or explained[i + 1]):
            report["jump"].append(f"frames {i}-{i + 1}: change {change[i] / max(usual, 1e-6):.0f} times the usual one")

    if loop:
        seam = float(np.abs(luma[0] - luma[-1]).mean())
        report["loop"] = [] if seam <= limits["loop_ratio"] * usual + 0.002 else [
            f"last and first frames differ by {seam:.3f}, usual change {usual:.3f}"]
    if reference is not None:
        ref_luma = reference @ np.array([0.2126, 0.7152, 0.0722], np.float32)
        start = float(np.corrcoef(ref_luma.ravel(), luma[0].ravel())[0, 1])
        report["start"] = [] if start >= limits["start_match"] else [f"first frame matches the reference at {start:.2f}"]
        target = palette(reference)
        shared = np.array([np.minimum(target, palette(frame)).sum() for frame in frames])
        shared[explained] = 1  # already reported as black or flash
        worst = int(shared.argmin())
        report["color"] = [] if shared[worst] >= limits["color_match"] else [
            f"frame {worst} keeps {shared[worst]:.0%} of the reference palette"]
    return report


def junit(results):
    suite = ElementTree.Element("testsuite", name="shotqa",
                                timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                tests=str(sum(len(r) for r in results.values())),
                                failures=str(sum(bool(f) for r in results.values() for f in r.values())))
    for shot, report in results.items():
        for name, findings in report.items():
            case = ElementTree.SubElement(suite, "testcase", classname=shot, name=name)
            if findings:
                ElementTree.SubElement(case, "failure", message=findings[0]).text = "\n".join(findings)
    return ElementTree.tostring(suite, encoding="unicode")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shots", nargs="+", type=Path)
    parser.add_argument("--reference", type=Path, help="image the shot was generated from")
    parser.add_argument("--loop", action="store_true", help="the shot must loop")
    parser.add_argument("--fps", type=float)
    parser.add_argument("--size", help="expected size, for example 768x448")
    parser.add_argument("--junit", type=Path, help="write a JUnit report")
    options = parser.parse_args(argv)
    results = {}
    for shot in options.shots:
        width, height, fps = probe(shot)
        frames = load(shot)
        if len(frames) < 8:
            parser.error(f"{shot}: {len(frames)} frames, at least 8 are needed")
        reference = load(options.reference, size=frames.shape[1])[0] if options.reference else None
        report = check(frames, reference, options.loop)
        if options.size or options.fps:
            wrong = [f"{width}x{height}"] if options.size and options.size != f"{width}x{height}" else []
            wrong += [f"{fps:g} fps"] if options.fps and abs(fps - options.fps) > 0.01 else []
            report["format"] = wrong
        results[shot.name] = report
        failed = {name: findings for name, findings in report.items() if findings}
        print(f"{'FAIL' if failed else 'PASS'}  {shot.name}  {len(frames)} frames, {len(report)} checks")
        for name, findings in failed.items():
            more = f" (+{len(findings) - 1})" if len(findings) > 1 else ""
            print(f"      {name:<7} {findings[0]}{more}")
    if options.junit:
        options.junit.write_text(junit(results), encoding="utf-8")
    return int(any(findings for report in results.values() for findings in report.values()))


if __name__ == "__main__":
    sys.exit(main())
