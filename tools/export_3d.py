"""Pack the 3D data for the portfolio viewers into assets/data/*.js (works from file://).

    /Applications/anaconda3/envs/chandra/bin/python tools/export_3d.py

Cars: solver surface mesh and Transolver predictions from car_model.py.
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
import pyvista as pv

ROOT = Path(__file__).resolve().parents[1]
PROJECTS = ROOT.parent
OUT = ROOT / "assets" / "data"
CARS = {"Car 01": "param0_1abeca7159db7ed9f200a72c9245aee7", "Car 04": "param0_18a9275b78be4b9ec6d3267fc5334296",
        "Car 07": "param0_12d463649ed6c176ab98a7077c964a60", "Car 10": "param0_1b5b5a43e0281030b96212c8f6cd06e"}


def b64(array):
    return base64.b64encode(np.ascontiguousarray(array).tobytes()).decode()



def stops(name):
    return [mcolors.to_hex(matplotlib.colormaps[name](t)) for t in np.linspace(0, 1, 12)]


def write_js(name, var, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(f"window.{var} = {json.dumps(obj)};\n")
    print(f"wrote assets/data/{name}  {(OUT / name).stat().st_size / 1e6:.1f} MB")


def rgba(values, cmap, lo, hi):
    scaled = np.clip((values - lo) / (hi - lo + 1e-8), 0, 1)
    return (matplotlib.colormaps[cmap](scaled) * 255).astype(np.uint8)


def segments(lines):
    flat, starts, ends, i = np.asarray(lines.lines), [], [], 0
    while i < len(flat):
        ids = flat[i + 1:i + 1 + flat[i]]
        starts.append(ids[:-1])
        ends.append(ids[1:])
        i += 1 + flat[i]
    return np.stack([np.concatenate(starts), np.concatenate(ends)], axis=1).ravel()


def surface(points, quads):
    faces = np.c_[np.full(len(quads), 4), quads].ravel()
    mesh = pv.PolyData(points, faces).triangulate()
    mesh = mesh.compute_normals(consistent_normals=True, auto_orient_normals=True, split_vertices=False)
    return mesh.faces.reshape(-1, 4)[:, 1:]


def streamlines(pos, true, pred):
    far = np.argsort(-np.linalg.norm(pos - pos.mean(0), axis=1))[:200]
    flow = true[far].mean(0)
    flow /= np.linalg.norm(flow)
    up = np.array([0.0, 1.0, 0.0]) - flow[1] * flow
    up /= np.linalg.norm(up)
    side = np.cross(flow, up)
    cloud = pv.PolyData(pos)
    cloud["true"], cloud["pred"] = true, pred
    volume = cloud.delaunay_3d(alpha=0.35)
    rel = pos - pos.mean(0)
    half = np.abs(rel @ side).max() * 0.55
    across, height = np.meshgrid(np.linspace(-half, half, 20),
                                 np.linspace((rel @ up).min() * 0.275, (rel @ up).max() * 0.55, 14))
    seeds = pv.PolyData(pos.mean(0) + (rel @ flow).min() * 0.8 * flow
                        + across.reshape(-1, 1) * side + height.reshape(-1, 1) * up)
    length = 2.5 * np.linalg.norm(pos.max(0) - pos.min(0))
    return {k: volume.streamlines_from_source(seeds, vectors=k, integration_direction="forward",
                                              max_length=length, terminal_speed=0.05) for k in ("true", "pred")}


def cars():
    sys.path.insert(0, str(ROOT / "tools"))
    from car_model import predictions

    cases = predictions()
    out = []
    for label, name in CARS.items():
        c = cases[name]
        surf, pos = c["surf"], c["pos"]
        points = pos[surf].astype(np.float32)
        faces = surface(points, c["faces"]).astype(np.uint32)
        p_gt, p_pr = c["true"][surf, 3], c["pred"][surf, 3]
        lo, hi = min(p_gt.min(), p_pr.min()), max(p_gt.max(), p_pr.max())
        v_gt, v_pr = c["true"][~surf, :3], c["pred"][~surf, :3]
        s_gt, s_pr = np.linalg.norm(v_gt, axis=1), np.linalg.norm(v_pr, axis=1)
        v_lo, v_hi = min(s_gt.min(), s_pr.min()), max(s_gt.max(), s_pr.max())
        e_hi = np.abs(s_pr - s_gt).max()

        lines = streamlines(pos[~surf].astype(np.float32), v_gt.astype(np.float32), v_pr.astype(np.float32))
        streams = {}
        for key, source in (("gt", "true"), ("pred", "pred")):
            line = lines[source]
            ids = segments(line)
            truth = np.linalg.norm(line.point_data["true"], axis=1)[ids]
            guess = np.linalg.norm(line.point_data["pred"], axis=1)[ids]
            if key == "gt":
                colors = {"gt_velocity": b64(rgba(truth, "viridis", v_lo, v_hi)),
                          "err_velocity": b64(rgba(np.abs(guess - truth), "inferno", 0, e_hi))}
            else:
                colors = {"pred_velocity": b64(rgba(guess, "viridis", v_lo, v_hi))}
            streams[key] = {"pos": b64(np.asarray(line.points, np.float32)[ids]), "colors": colors}

        body = np.tile(np.array([140, 140, 153, 255], np.uint8), (len(points), 1))
        out.append({
            "name": label, "pos": b64(points), "faces": b64(faces),
            "colors": {"body": b64(body),
                       "pred_pressure": b64(rgba(p_pr, "coolwarm", lo, hi)),
                       "gt_pressure": b64(rgba(p_gt, "coolwarm", lo, hi)),
                       "err_pressure": b64(rgba(np.abs(p_pr - p_gt), "inferno", 0, np.abs(p_pr - p_gt).max()))},
            "streams": streams,
            "clims": {
                "pred_pressure": [float(lo), float(hi)], "gt_pressure": [float(lo), float(hi)],
                "err_pressure": [0.0, float(np.abs(p_pr - p_gt).max())],
                "pred_velocity": [float(v_lo), float(v_hi)], "gt_velocity": [float(v_lo), float(v_hi)],
                "err_velocity": [0.0, float(e_hi)],
            },
            "cd_pred": round(c["cd_pred"], 3), "cd_gt": round(c["cd_true"], 3),
            "press_l2": round(100 * c["press_l2"], 1), "vel_l2": round(100 * c["vel_l2"], 1),
        })
        print(f"  {label}: pressure {out[-1]['press_l2']} %  velocity {out[-1]['vel_l2']} %  "
              f"Cd {out[-1]['cd_pred']} / {out[-1]['cd_gt']}  stream segments {len(ids) // 2}")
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
