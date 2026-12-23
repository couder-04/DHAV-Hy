"""release-src/ft-heading/dev_eval.py on a synthetic development set: a 6-band uint16 UTM map, frames cut from it at a
tile centre, and a template-matching stand-in for the model. The frame's own tile must rank first, so tile positions,
band order (rgb -> Pleiades Neo band 1 = red), chip centring and the heading turn all agree; a heading 180 deg off must not.
Needs rasterio, OpenCV and torch (the release's environment), else skipped."""
import importlib
import os
import sys
from pathlib import Path

import pytest

rasterio = pytest.importorskip("rasterio")
cv2 = pytest.importorskip("cv2")
torch = pytest.importorskip("torch")
pytest.importorskip("h5py")
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REL = ROOT / "release-src" / "ft-heading"


@pytest.fixture(scope="module")
def mods():
    sys.path.insert(0, str(REL))
    try:
        yield importlib.import_module("dev_eval"), importlib.import_module("evaluate")
    finally:
        sys.path.remove(str(REL))


def _setup(tmp, dev_eval, rot):
    from rasterio.transform import from_origin
    from rasterio.warp import transform
    from paramfarm.kit import devset, score
    lat0, lon0, res, n = 19.05, 73.03, 2.0, 2400                       # 4.8 km square at 2 m, UTM 43N
    (x0,), (y0,) = transform("EPSG:4326", "EPSG:32643", [lon0], [lat0])
    rng = np.random.default_rng(0)
    img = (1000 + cv2.resize(rng.random((n // 12, n // 12, 6)).astype(np.float32), (n, n),
                             interpolation=cv2.INTER_CUBIC) * 3000).astype(np.uint16).transpose(2, 0, 1)
    mp = str(tmp / dev_eval.MAP_FILE)
    with rasterio.open(mp, "w", driver="GTiff", width=n, height=n, count=6, dtype="uint16", crs="EPSG:32643",
                       transform=from_origin(x0 - n * res / 2, y0 + n * res / 2, res, res)) as d:
        d.write(img)
    rows = []
    for i in range(20):
        e, nn = x0 + rng.uniform(-1500, 1500), y0 + rng.uniform(-1500, 1500)
        (lon,), (lat,) = transform("EPSG:32643", "EPSG:4326", [e], [nn])
        rows.append(dict(filename=f"{i:04d}.png", lat_gtruth=lat, lon_gtruth=lon, alt=160.0, yaw=0.0, pitch=0.0, roll=0.0,
                         cam_fx=200.0, cam_fy=200.0, cam_cx=160.0, cam_cy=128.0, cam_k1=0.0, cam_k2=0.0, cam_p1=0.0,
                         cam_p2=0.0, cam_k3=0.0))
    kit = devset.build(rows, score.load_kit(ROOT)["rules"])
    frames = tmp / "images"
    frames.mkdir()
    m, ds = dev_eval.DevMap(mp), rasterio.open(mp)
    for q in kit["queries"].values():
        t = min(kit["tiles"].values(), key=lambda v: score.metres(v[:2], q["gt"]))
        q["gt"] = [t[0], t[1]]                                           # the truth on a tile centre
        (e,), (nn,) = transform("EPSG:4326", "EPSG:32643", [t[1]], [t[0]])
        if rot:   # camera up = east: the north-up square turned 90 deg counter-clockwise
            sq = ds.read(1, window=rasterio.windows.from_bounds(e - 128, nn - 128, e + 128, nn + 128, ds.transform),
                         out_shape=(320, 320)).astype(np.uint16)
            fr = cv2.rotate(sq, cv2.ROTATE_90_COUNTERCLOCKWISE)
            q["camera"]["cam_cy"] = 160.0
        else:
            fr = ds.read(1, window=rasterio.windows.from_bounds(e - 128, nn - 102.4, e + 128, nn + 102.4, ds.transform),
                         out_shape=(256, 320)).astype(np.uint16)
        cv2.imwrite(str(frames / q["image"]), fr)
        q["camera"]["yaw"] = float(rot - dev_eval.DEV_YAW_OFFSET - m.north_az([q["prior"][0]], [q["prior"][1]])[0])
    return kit, str(frames), mp


class Template(torch.nn.Module):
    def query(self, x):
        x = x.float()[:, :1]
        return torch.nn.functional.normalize(torch.nn.functional.adaptive_avg_pool2d(x, 16).flatten(1)
                                             - x.mean((1, 2, 3))[:, None], dim=1)

    def tile(self, x):            # channel 0 of the rgb bands: red
        return self.query(x[:, :1])


@pytest.mark.parametrize("rot,wrong", [(0, 0), (90, 0), (90, 180)])
def test_dev_eval_puts_the_frames_own_tile_first(tmp_path, mods, monkeypatch, rot, wrong):
    from paramfarm.kit import devset, score
    dev_eval, E = mods
    kit, frames, mp = _setup(tmp_path, dev_eval, rot)
    monkeypatch.setattr(dev_eval, "DEV_YAW_OFFSET", dev_eval.DEV_YAW_OFFSET + wrong)
    cfg = dict(map_bands="rgb", px=160, north_up=True, tta_yaw=[0.0])
    topk, info = dev_eval.dev_topk(Template(), cfg, devset.public(kit), frames, mp, "cpu", E.embed, log=lambda s: None)
    assert info["tiles_on_map"] > 100 and info["frames_without_tiles"] == 0
    rk, missing = score.ranks(devset.merged(score.load_kit(ROOT), kit), topk)
    r1 = np.mean([rk[q] <= 1 for q in kit["queries"]])
    assert (r1 < 0.3) if wrong else (r1 == 1.0)
