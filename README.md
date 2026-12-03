# ai-shot-qa

Checks a video shot made by a generator or by Blender before anyone drops it into a game: frozen frames, black frames,
flashes, jumps, loop seam, wrong starting picture, colours that drift away from the reference.

```bash
pip install -r requirements.txt        # numpy and pytest; ffmpeg must be on the PATH
python shotqa.py media/crate_s*.mp4 --reference media/crate-reference.png --size 768x448 --fps 24 --junit junit.xml
python shotqa.py media/barrel-turn.mp4 --loop
```

The exit code is 1 when a check fails. [release-readiness-gate](https://github.com/Chaams/release-readiness-gate) reads the
JUnit report: a rejected shot lowers the pass rate and gives a NO-GO. The test names carry no `REQ-` tag, so they do not
prove a requirement by themselves.

## Where the shots come from
| Step | Tool | Run for real |
|---|---|---|
| Prop, materials, light, turntable | Blender 4.1, `blender/turntable.py` | yes |
| Still picture to 4-second shot | ComfyUI on my PC, LTX-Video 2B distilled, `comfy_shot.py` | yes, 12 to 25 s a shot on an RTX 4070 Laptop (8 GB) |
| Checks | `shotqa.py` | yes |
| Seedance or another paid service | none | **no**: any mp4 can be checked, but I have not tried one |

`media/` holds two Blender turntables and eight generated shots. I kept every shot of that batch, good or bad.

## How good are the checks?
`evaluate.py` damages the ten shots on purpose, encodes them again in H.264 and counts what is found (seed 1).

| Defect | Visible | Subtle |
|---|---|---|
| Frozen frames | 40 / 40 | 12 / 40 |
| Black frames | 40 / 40 | 40 / 40 (same defect in both runs) |
| Flash | 40 / 40 | 19 / 40 |
| Jump | 40 / 40 | 21 / 40 |
| Colour change | 7 / 7 | 7 / 7 |
| **Total** | **167 / 167** | **99 / 167 (59 %)** |

Visible: 8 to 14 frozen frames, brightness +20 to +60 out of 255, picture shifted by 8 to 17 % of its width.
Subtle: 4 to 7 frozen frames, +4 to +19, shift of 1 to 4 %.

The visible defects are easy, and I wrote both the checks and the defects. Read that column as "the tool works", and the
other one as its limit. The thresholds were not tuned on these results. The two turntables raise no alarm.

## What it does not see
- **Deformation.** In `media/crate_s3.mp4` the crate becomes about twice as wide and gets a label with unreadable text.
  Every check passes. A person has to reject it.

  ![Six frames of crate_s3: the crate gets wider](media/crate_s3-sheet.jpg)
- **The prompt.** `boom_s1` and `boom_s2` were asked to blow the barrel up; the barrel survives. They fail only on
  `color`, because fire and smoke replace the palette, which is what the prompt wanted. Without `--reference`, that
  check is off.
- A shot that is meant to be still is reported as frozen. A cut on purpose is reported as a jump.
- The palette ignores position: two objects that swap colours pass.

## Generate a shot
Start ComfyUI, with `ltxv-2b-0.9.8-distilled-fp8.safetensors` and `t5xxl_fp8_e4m3fn_scaled.safetensors` installed, then:

```bash
blender -b --factory-startup -P blender/turntable.py -- crate out/crate 1 768 448
python comfy_shot.py out/crate/0000.png "A wooden crate on a dark floor. The camera slowly orbits." --seed 3
ffmpeg -framerate 24 -i "<ComfyUI output>/shot_%05d_.png" -pix_fmt yuv420p shot.mp4
```

I started ComfyUI with `--disable-api-nodes`, so that nothing could be billed.
