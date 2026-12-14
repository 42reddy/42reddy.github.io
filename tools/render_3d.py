"""Render the car stills and the benzene animation with headless Chrome.

    /Applications/anaconda3/envs/chandra/bin/python tools/render_3d.py
(run export_3d.py first)
"""
import base64
import io
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def run(job):
    with tempfile.TemporaryDirectory() as profile:
        dom = subprocess.run(
            [CHROME, "--headless=new", "--use-angle=metal", "--ignore-gpu-blocklist", "--allow-file-access-from-files",
             f"--user-data-dir={profile}", "--virtual-time-budget=20000", "--dump-dom",
             f"file://{ROOT}/tools/render.html#{job}"],
            capture_output=True, text=True, timeout=540).stdout
    found = re.findall(r"^(?:<pre id=\"out\">)?(\w+) data:image/\w+;base64,([A-Za-z0-9+/=]+)", dom, re.M)
    if not found:
        raise SystemExit(f"{job}: Chrome returned no frames")
    return [(name, Image.open(io.BytesIO(base64.b64decode(data))).convert("RGB")) for name, data in found]


def trim(image, pad=24):
    """Crop the white margin around a render."""
    box = Image.eval(image.convert("L"), lambda v: 255 if v < 250 else 0).getbbox()
    return image.crop((max(box[0] - pad, 0), max(box[1] - pad, 0),
                       min(box[2] + pad, image.width), min(box[3] + pad, image.height)))


if sys.argv[1:] != ["md"]:               # `render_3d.py md` leaves the car stills alone
    for name, image in run("cars"):
        trim(image).save(ASSETS / f"{name}.png")
        print(f"wrote assets/{name}.png")

run("md_still")[0][1].save(ASSETS / "md_still.png")
print("wrote assets/md_still.png")

frames = [image for _, image in run("md")]
frames[0].save(ASSETS / "md_benzene.webp", save_all=True, append_images=frames[1:], duration=70, loop=0, quality=82)
small = [f.resize((720, 360), Image.LANCZOS) for f in frames]
palette = small[0].quantize(colors=128)
gif = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in small]
gif[0].save(ASSETS / "md_benzene.gif", save_all=True, append_images=gif[1:], duration=70, loop=0, optimize=True)
for f in ("md_benzene.webp", "md_benzene.gif"):
    print(f"wrote assets/{f}  {len(frames)} frames, {(ASSETS / f).stat().st_size / 1e6:.1f} MB")
