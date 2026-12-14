"""Pack the 3D data for the portfolio viewers into assets/data/*.js (works from file://).

    /Applications/anaconda3/envs/chandra/bin/python tools/export_3d.py

Cars: the geometry your web app exported (GeoTransolver/webapp/assets), used as is.
Benzene: the 216-molecule run in benzene_simulation/md_sim/runs/corrected.
Source projects are only read. Pass `cars` or `benzene` to export just one.
"""
import base64
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import matplotlib
import matplotlib.colors as mcolors
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
PROJECTS = ROOT.parent
OUT = ROOT / "assets" / "data"
GEO = PROJECTS / "GeoTransolver"
CARS = ["Car 01", "Car 04", "Car 07", "Car 10"]      # display names from the web app gallery


def b64(array):
    return base64.b64encode(np.ascontiguousarray(array).tobytes()).decode()


def b64file(path):
    return base64.b64encode(path.read_bytes()).decode()


def stops(name):
    return [mcolors.to_hex(matplotlib.colormaps[name](t)) for t in np.linspace(0, 1, 12)]


def write_js(name, var, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(f"window.{var} = {json.dumps(obj)};\n")
    print(f"wrote assets/data/{name}  {(OUT / name).stat().st_size / 1e6:.1f} MB")


def cars():
    sys.path.insert(0, str(GEO))
    from geotransolver import GeoTransolver
    from shapenet_car_dataset import ShapeNetCarDataset
    from eval_visualize import build_colored_surface, compute_case_aero, predict_case, relative_l2
    from train import (DIM, DEPTH, HEADS, DIM_HEAD, NUM_SLICES, MLP_RATIO, DROPOUT,
                       LOCAL_RADII, LOCAL_NEIGHBORS, LOCAL_HIDDEN)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    cache = GEO / "data/cache"
    gallery = json.loads((GEO / "webapp/assets/manifest.json").read_text())["cases"]
    chosen = [c for c in gallery if c["display_name"] in CARS]
    model = GeoTransolver(space_dim=3, geom_dim=4, cond_dim=None, out_channels=4, num_constants=None,
                          dim=DIM, depth=DEPTH, heads=HEADS, dim_head=DIM_HEAD, num_slices=NUM_SLICES,
                          mlp_ratio=MLP_RATIO, dropout=DROPOUT, local_radii=LOCAL_RADII,
                          local_neighbors=LOCAL_NEIGHBORS, local_hidden=LOCAL_HIDDEN)
    ck = torch.load(GEO / "checkpoints/GeoTransolver_Shapenetcar.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    ds = ShapeNetCarDataset(cache, case_ids=[c["case_id"] for c in chosen],
                            stats=dict(np.load(GEO / "checkpoints/norm_stats.npz")))

    out = []
    for i, case in enumerate(chosen):
        d = GEO / "webapp/assets" / case["case_id"]
        raw = np.load(cache / f"{case['case_id']}.npz")
        mask = raw["mask"].astype(bool)
        target, pred = raw["target"], predict_case(model, ds, i, device)
        aero = compute_case_aero(raw["pos"], raw["features"], target, pred, mask)
        p_gt, p_pr = target[mask, 3], pred[mask, 3]
        s_gt = np.linalg.norm(target[~mask, :3], axis=1)
        s_pr = np.linalg.norm(pred[~mask, :3], axis=1)

        # check that the app's exported colours belong to the current checkpoint
        mesh = build_colored_surface(raw["pos"][mask], {"p": p_pr})
        lo, hi = min(p_gt.min(), p_pr.min()), max(p_gt.max(), p_pr.max())
        rgba = matplotlib.colormaps["coolwarm"]((mesh.point_data["p"] - lo) / (hi - lo))
        saved = np.fromfile(d / "mesh_color_pred_pressure.bin", np.uint8).reshape(-1, 4)
        drift = np.abs((rgba * 255).astype(int) - saved.astype(int)).mean() if len(saved) == len(rgba) else 999
        print(f"  {case['display_name']}: colour mismatch vs app export {drift:.2f} / 255")

        colors = {k: b64file(d / f"mesh_color_{k}.bin")
                  for k in ("body", "pred_pressure", "gt_pressure", "err_pressure")}
        out.append({
            "name": case["display_name"],
            "pos": b64file(d / "mesh_pos.bin"), "faces": b64file(d / "mesh_faces.bin"), "colors": colors,
            "streams": {
                "pred": {"pos": b64file(d / "stream_pred_pos.bin"),
                         "colors": {"pred_velocity": b64file(d / "stream_pred_col_pred_velocity.bin")}},
                "gt": {"pos": b64file(d / "stream_gt_pos.bin"),
                       "colors": {k: b64file(d / f"stream_gt_col_{k}.bin")
                                  for k in ("gt_velocity", "err_velocity")}},
            },
            "clims": {
                "pred_pressure": [float(lo), float(hi)], "gt_pressure": [float(lo), float(hi)],
                "err_pressure": [0.0, float(np.abs(p_pr - p_gt).max())],
                "pred_velocity": [float(min(s_gt.min(), s_pr.min())), float(max(s_gt.max(), s_pr.max()))],
                "gt_velocity": [float(min(s_gt.min(), s_pr.min())), float(max(s_gt.max(), s_pr.max()))],
                "err_velocity": [0.0, float(np.abs(s_pr - s_gt).max())],
            },
            "cd_pred": round(aero["Cd_pred"], 3), "cd_gt": round(aero["Cd_gt"], 3),
            "press_l2": round(100 * relative_l2(p_pr, p_gt), 1),
            "vel_l2": round(100 * relative_l2(pred[:, :3], target[:, :3]), 1),
        })
    write_js("cars.js", "CARS", {"cases": out, "stops": {n: stops(n) for n in ("coolwarm", "viridis", "inferno")}})


def benzene(start=301, keep=128, box=31.8):
    """`keep` consecutive production frames (one every 69 fs) of the corrected run."""
    text = (PROJECTS / "benzene_simulation/md_sim/runs/corrected/trajectory.xyz").read_text().split("\n")
    n = int(text[0])
    frames = len(text) // (n + 2)
    elements = [line.split()[0] for line in text[2:n + 2]]
    X = np.array([[[float(v) for v in text[f * (n + 2) + 2 + i].split()[1:4]] for i in range(n)]
                  for f in range(start, start + keep)])
    mols = X.reshape(len(X), n // 12, 12, 3)
    mols = mols - box * np.round((mols - mols[:, :, :1]) / box)      # make each molecule whole
    com = mols.mean(axis=2, keepdims=True)
    mols = mols - box * np.floor(com / box)                          # centre of mass inside the box
    X = mols.reshape(len(X), n, 3)
    print(f"benzene: {n} atoms, {frames} saved frames, keeping {len(X)}")
    write_js("md.js", "MD", {"box": box, "nAtoms": n, "nFrames": len(X), "scale": 500,
                             "elements": "".join(elements),
                             "xyz": b64(np.round(X * 500).astype(np.int16))})


if __name__ == "__main__":
    jobs = {"cars": cars, "benzene": benzene}
    for name in sys.argv[1:] or jobs:
        jobs[name]()
