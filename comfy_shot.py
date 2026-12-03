"""Animate a still image with a local ComfyUI and an LTX-Video checkpoint. No paid node is used."""
import argparse
import json
import time
import urllib.request
import uuid
from pathlib import Path

WORKFLOW = Path(__file__).parent / "workflows" / "ltxv_image_to_video.json"


def call(server, route, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(server + route, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def upload(server, image):
    boundary = uuid.uuid4().hex
    body = (f'--{boundary}\r\nContent-Disposition: form-data; name="image"; filename="{image.name}"\r\n'
            "Content-Type: image/png\r\n\r\n").encode() + image.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
    request = urllib.request.Request(server + "/upload/image", body,
                                     {"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)["name"]


def generate(server, image, prompt, seed, prefix, timeout=1800):
    graph = json.loads(WORKFLOW.read_text(encoding="utf-8"))
    graph["image"]["inputs"]["image"] = upload(server, image)
    graph["positive"]["inputs"]["text"] = prompt
    graph["sample"]["inputs"]["noise_seed"] = seed
    graph["save"]["inputs"]["filename_prefix"] = prefix
    job = call(server, "/prompt", {"prompt": graph})["prompt_id"]
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        entry = call(server, f"/history/{job}").get(job)
        if entry:
            if entry["status"]["status_str"] != "success":
                raise RuntimeError(entry["status"]["messages"][-1])
            return [item["filename"] for item in entry["outputs"]["save"]["images"]]
        time.sleep(1)
    raise TimeoutError(f"job {job} not finished after {timeout} s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("prompt")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--prefix", default="shot")
    parser.add_argument("--server", default="http://127.0.0.1:8188")
    options = parser.parse_args()
    started = time.monotonic()
    files = generate(options.server, options.image, options.prompt, options.seed, options.prefix)
    print(f"{len(files)} frames in {time.monotonic() - started:.0f} s, from {files[0]} to {files[-1]}")
