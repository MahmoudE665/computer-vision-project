"""Write camera.json for estimate_density.py from three measurements of a real camera.

    python tools/make_camera.py --size 1920 1080 --hfov 70 --height 12 --tilt 40 -o camera.json

  --size     the video/photo resolution (width height)
  --hfov     horizontal field of view in degrees (phone / camera spec sheet; a typical phone main camera ~ 65-75)
  --height   camera height above the ground in metres
  --tilt     how far the camera looks down from horizontal, in degrees (a phone's level / inclinometer app)
Then check: a 3 m x 3 m square drawn on the ground in the overlay should look right. If people/m2 seem off,
the tilt is the usual culprit.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from crowdsafe.camera import Camera  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--size", nargs=2, type=int, required=True, metavar=("W", "H"))
    ap.add_argument("--hfov", type=float, required=True)
    ap.add_argument("--height", type=float, required=True)
    ap.add_argument("--tilt", type=float, required=True)
    ap.add_argument("-o", "--out", default="camera.json")
    a = ap.parse_args(argv)
    cam = Camera.from_fov(a.size[0], a.size[1], a.hfov, a.height, a.tilt)
    cam.save(a.out)
    print(f"{a.out}: f = {cam.f:.0f} px, horizon at row {cam.horizon_v():.0f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
