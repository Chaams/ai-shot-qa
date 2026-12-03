"""Inject known defects in shots, encode them like a delivery file, and count what shotqa finds."""
import argparse
import json
import random
import subprocess
import tempfile
from pathlib import Path

import numpy as np

import shotqa

DEFECTS = ("frozen", "black", "flash", "jump", "color")


def read(path):
    width, height, fps = shotqa.probe(path)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, height, width, 3).copy(), fps


def write(frames, fps, path):
    _, height, width, _ = frames.shape
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
                    "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", str(path)],
                   input=frames.tobytes(), check=True)


def inject(frames, defect, rng, subtle=False):
    """Return a damaged copy."""
    frames, at = frames.copy(), rng.randint(20, len(frames) - 30)
    if defect == "frozen":
        frames[at:at + (rng.randint(4, 7) if subtle else rng.randint(8, 14))] = frames[at]
    elif defect == "black":
        frames[at:at + rng.randint(1, 4)] = 0  # a black frame has no subtle version
    elif defect == "flash":
        frames[at] = np.clip(frames[at].astype(int) + (rng.randint(4, 19) if subtle else rng.randint(20, 60)), 0, 255)
    elif defect == "jump":  # a piece of the shot is missing, and the picture is shifted
        width = frames.shape[2]
        shift = rng.randint(width // 100, width // 25) if subtle else rng.randint(width // 12, width // 6)
        frames[at:] = np.roll(frames[at:], shift, axis=2)
    elif defect == "color":  # the object changes colour in the last third
        third = frames[-len(frames) // 3:]
        other = third[..., [2, 0, 1]]
        third[:] = 0.75 * third + 0.25 * other if subtle else other
    return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shots", nargs="+", type=Path)
    parser.add_argument("--repeat", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--subtle", action="store_true", help="much smaller defects, to find the limit")
    options = parser.parse_args()
    rng = random.Random(options.seed)
    found, total, clean_alarms, extra, missed = dict.fromkeys(DEFECTS, 0), dict.fromkeys(DEFECTS, 0), {}, 0, []
    with tempfile.TemporaryDirectory() as folder:
        target = Path(folder) / "shot.mp4"
        for shot in options.shots:
            original, fps = read(shot)

            def report(frames):
                write(frames, fps, target)
                loaded = shotqa.load(target)
                return {k for k, v in shotqa.check(loaded, shotqa.load(shot)[0]).items() if v}

            before = report(original)
            clean_alarms[shot.name] = sorted(before)
            for defect in DEFECTS:
                if defect in before:
                    continue  # already reported without any injection: proves nothing
                for _ in range(1 if defect == "color" else options.repeat):
                    after = report(inject(original, defect, rng, options.subtle))
                    total[defect] += 1
                    found[defect] += defect in after
                    extra += bool(after - before - {defect})
                    if defect not in after:
                        missed.append(f"{shot.name}: {defect}")
    print(json.dumps({"seed": options.seed, "subtle": options.subtle, "injected": sum(total.values()), "found": sum(found.values()),
                      "by_defect": {d: f"{found[d]}/{total[d]}" for d in DEFECTS},
                      "shots_with_another_check_also_failing": extra,
                      "findings_without_injection": clean_alarms, "missed": missed}, indent=1))


if __name__ == "__main__":
    main()
