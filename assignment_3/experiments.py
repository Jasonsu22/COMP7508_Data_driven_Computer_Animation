"""Checks and parameter sweeps for the Assignment 3 report.

Run from this folder:  .venv/bin/python experiments.py
Writes output/figures/*.png and output/stats.json. cloth_pbd.py is only imported.
"""

import json
import time
import warnings
from pathlib import Path

import numpy as np
import warp as wp

warnings.filterwarnings("ignore")
wp.config.quiet = True

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cloth_pbd import ClothSimulator, make_grid, project_edges
from cloth_pbd_bonus import DEFAULT_SPHERE, BonusClothSimulator, render_with_sphere

HERE = Path(__file__).resolve().parent
FIG = HERE / "output" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# Same plot style as the Assignment 2 report.
plt.rcParams.update({
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 140,
    "savefig.bbox": "tight",
    "axes.grid": True,
    "grid.alpha": 0.25,
})
COLORS = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e", "#e6ab02"]

STEPS = 400
DT = 0.01
SNAP_TIMES = [0.5, 1.0, 2.0, 4.0]


def edge_list(sim):
    return sim.edge_a.numpy(), sim.edge_b.numpy(), sim.rest_length.numpy()


def strain(x, a, b, rest):
    return np.linalg.norm(x[a] - x[b], axis=1) / rest - 1.0


def run(label, sim_cls=ClothSimulator, steps=STEPS, **kw):
    sim = sim_cls(device="cpu", **kw)
    a, b, rest = edge_list(sim)
    x0 = sim.positions.numpy().copy()
    pin = int(np.flatnonzero(sim.inverse_mass.numpy() == 0)[0])
    sim.step()  # warm up: the first launch compiles kernels
    sim = sim_cls(device="cpu", **kw)
    mean_s, max_s, sag, snaps = [], [], [], {}
    pin_drift, finite = 0.0, True
    t0 = time.perf_counter()
    for k in range(1, steps + 1):
        sim.step()
        x = sim.positions.numpy()
        s = strain(x, a, b, rest)
        mean_s.append(float(np.mean(np.abs(s))))
        max_s.append(float(np.max(s)))
        sag.append(float(x[pin, 1] - x[:, 1].min()))
        pin_drift = max(pin_drift, float(np.linalg.norm(x[pin] - x0[pin])))
        finite = finite and bool(np.isfinite(x).all())
        for t in SNAP_TIMES:
            if abs(k * DT - t) < 1e-9:
                snaps[t] = x.copy()
    elapsed = time.perf_counter() - t0
    # Per-step cost without the numpy readback: time a second, silent run.
    sim2 = sim_cls(device="cpu", **kw)
    t1 = time.perf_counter()
    for _ in range(100):
        sim2.step()
    wp.synchronize()
    ms = (time.perf_counter() - t1) * 10.0
    last = slice(-100, None)  # last second: settled cloth
    row = {
        "label": label,
        "mean_strain_pct": 100 * float(np.mean(mean_s[last])),
        "max_strain_pct": 100 * float(np.mean(max_s[last])),
        "peak_strain_pct": 100 * float(np.max(max_s)),
        "sag_m": float(np.mean(sag[last])),
        "ms_per_step": ms,
        "pin_drift": pin_drift,
        "finite": finite,
        "edges": int(len(a)),
        "vertices": int(sim.vertex_count),
    }
    print(f"{label:28s} mean {row['mean_strain_pct']:6.2f}%  max {row['max_strain_pct']:6.2f}%  "
          f"sag {row['sag_m']:.2f} m  {ms:6.2f} ms/step  pin {pin_drift:.1e}  finite {finite}")
    return row, np.array(mean_s), np.array(max_s), snaps, sim.faces


def check_coincident():
    """An edge whose two predicted endpoints coincide must give zero correction."""
    pred = wp.array(np.array([[0, 0, 0], [0, 0, 0]], dtype=np.float32), dtype=wp.vec3)
    inv = wp.array(np.array([1, 1], dtype=np.float32), dtype=float)
    ea = wp.array(np.array([0], dtype=np.int32), dtype=wp.int32)
    eb = wp.array(np.array([1], dtype=np.int32), dtype=wp.int32)
    rest = wp.array(np.array([0.2], dtype=np.float32), dtype=float)
    ca = wp.zeros(1, dtype=wp.vec3)
    cb = wp.zeros(1, dtype=wp.vec3)
    wp.launch(project_edges, dim=1, inputs=[pred, inv, ea, eb, rest, ca, cb])
    out = np.concatenate([ca.numpy(), cb.numpy()])
    return bool(np.isfinite(out).all() and np.allclose(out, 0))


def check_single_edge():
    """One stretched edge (length 2, rest 1), equal masses: each end moves 0.5 inward."""
    pred = wp.array(np.array([[0, 0, 0], [2, 0, 0]], dtype=np.float32), dtype=wp.vec3)
    inv = wp.array(np.array([1, 1], dtype=np.float32), dtype=float)
    ea = wp.array(np.array([0], dtype=np.int32), dtype=wp.int32)
    eb = wp.array(np.array([1], dtype=np.int32), dtype=wp.int32)
    rest = wp.array(np.array([1.0], dtype=np.float32), dtype=float)
    ca = wp.zeros(1, dtype=wp.vec3)
    cb = wp.zeros(1, dtype=wp.vec3)
    wp.launch(project_edges, dim=1, inputs=[pred, inv, ea, eb, rest, ca, cb])
    equal = np.allclose(ca.numpy()[0], [0.5, 0, 0]) and np.allclose(cb.numpy()[0], [-0.5, 0, 0])
    inv_fixed = wp.array(np.array([0, 1], dtype=np.float32), dtype=float)
    wp.launch(project_edges, dim=1, inputs=[pred, inv_fixed, ea, eb, rest, ca, cb])
    fixed = np.allclose(ca.numpy()[0], 0) and np.allclose(cb.numpy()[0], [-1, 0, 0])
    return bool(equal and fixed)


def draw_cloth(ax, x, faces):
    """Front view (x right, y up), triangles painted far-to-near, shaded by facing."""
    from matplotlib.collections import PolyCollection
    tri = x[faces]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    shade = 0.55 + 0.45 * np.abs(n[:, 2])
    base = np.array([0xd6, 0x63, 0x58]) / 255.0
    order = np.argsort(tri[:, :, 2].mean(1))          # most negative z (far) first
    ax.add_collection(PolyCollection(tri[order][:, :, :2],
                                     facecolors=base * shade[order, None],
                                     edgecolors="#554d4a", linewidths=0.15))
    pin = int(np.argmax(x[:, 1] + 1e-3 * (np.abs(x[:, 0]) < 1e-3)))
    ax.plot(*x[pin, :2], "o", color="black", ms=3)


def snapshot_grid(rows, faces, path, row_labels):
    """rows: list of {time: positions}. Shared scale across every panel."""
    allp = np.concatenate([s[t] for s in rows for t in SNAP_TIMES])
    lo, hi = allp[:, :2].min(0) - 0.15, allp[:, :2].max(0) + 0.15
    w, h = hi - lo
    panel = 1.9
    fig, axes = plt.subplots(len(rows), len(SNAP_TIMES), squeeze=False,
                             figsize=(panel * len(SNAP_TIMES) * max(1.0, w / h) * 0.75 + 0.4,
                                      panel * len(rows) * max(1.0, h / w) * 0.75 + 0.3))
    for r, snaps in enumerate(rows):
        for c, t in enumerate(SNAP_TIMES):
            ax = axes[r, c]
            draw_cloth(ax, snaps[t], faces)
            ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1])
            ax.set_aspect("equal"); ax.axis("off")
            if r == 0:
                ax.set_title(f"t = {t:g} s", fontsize=11)
            if c == 0 and row_labels[r]:
                ax.text(-0.04, 0.5, row_labels[r], transform=ax.transAxes, rotation=90,
                        va="center", ha="right", fontsize=10)
    fig.subplots_adjust(wspace=0.02, hspace=0.06)
    fig.savefig(path)
    plt.close(fig)


def strain_plot(series, labels, path, title):
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.4))
    t = np.arange(1, STEPS + 1) * DT
    for (mean_s, max_s), lab, col in zip(series, labels, COLORS):
        axes[0].plot(t, 100 * mean_s, color=col, lw=1.6, label=lab)
        axes[1].plot(t, 100 * max_s, color=col, lw=1.6, label=lab)
    axes[0].set_ylabel("mean |strain| (%)")
    axes[1].set_ylabel("max stretch (%)")
    for ax in axes:
        ax.set_xlabel("time (s)")
        ax.set_yscale("log")
    axes[1].legend(fontsize=9, frameon=False, title=title, title_fontsize=9,
                   loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    stats = {"checks": {
        "coincident_endpoints_zero_correction": check_coincident(),
        "single_edge_projection_matches_T6": check_single_edge(),
    }}
    print("checks", stats["checks"])

    base = dict(nx=21, ny=17, dt=DT, damping=0.995)

    # Default run
    row, m, M, snaps, faces = run("default (64 it, alpha 0.8)", iterations=64, alpha=0.8, **base)
    stats["default"] = row
    snapshot_grid([snaps], faces, FIG / "default_snapshots.png", ["default"])

    # Iterations sweep
    iters = [1, 4, 16, 64, 128]
    rows, series, snap_rows = [], [], []
    for n in iters:
        r, m, M, s, faces = run(f"iterations {n}", iterations=n, alpha=0.8, **base)
        r["iterations"] = n
        rows.append(r); series.append((m, M)); snap_rows.append(s)
    stats["iterations"] = rows
    strain_plot(series, [f"{n}" for n in iters], FIG / "iterations_strain.png", "iterations")
    pick = [0, 1, 3]  # 1, 4, 64
    snapshot_grid([snap_rows[i] for i in pick], faces, FIG / "iterations_snapshots.png",
                  [f"{iters[i]} it" for i in pick])

    # Alpha sweep
    alphas = [0.2, 0.5, 0.8, 1.0]
    rows, series, snap_rows = [], [], []
    for al in alphas:
        r, m, M, s, faces = run(f"alpha {al}", iterations=64, alpha=al, **base)
        r["alpha"] = al
        rows.append(r); series.append((m, M)); snap_rows.append(s)
    # Alpha at a low iteration count, where its effect is visible.
    rows_low = []
    for al in alphas:
        r, *_ = run(f"alpha {al} @ 8 it", iterations=8, alpha=al, **base)
        r["alpha"] = al
        rows_low.append(r)
    stats["alpha"] = rows
    stats["alpha_8_iterations"] = rows_low
    strain_plot(series, [f"{a}" for a in alphas], FIG / "alpha_strain.png", "alpha (64 it)")
    snapshot_grid([snap_rows[0], snap_rows[2]], faces, FIG / "alpha_snapshots.png",
                  ["alpha 0.2", "alpha 0.8"])

    # Iterations x alpha grid (equivalent-effort view)
    grid = []
    for n in [4, 16, 64]:
        for al in alphas:
            r, *_ = run(f"grid {n} it, alpha {al}", iterations=n, alpha=al, **base)
            grid.append({"iterations": n, "alpha": al, "mean_strain_pct": r["mean_strain_pct"]})
    stats["grid"] = grid
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    for n, col in zip([4, 16, 64], COLORS):
        ys = [g["mean_strain_pct"] for g in grid if g["iterations"] == n]
        ax.plot(alphas, ys, marker="o", color=col, lw=1.8, label=f"{n} iterations")
    ax.set_xlabel("alpha")
    ax.set_ylabel("settled mean |strain| (%)")
    ax.set_yscale("log")
    ax.legend(frameon=False, fontsize=9)
    fig.savefig(FIG / "alpha_iterations_grid.png")
    plt.close(fig)

    # Resolution (T6 slide 19)
    rows = []
    for nx, ny in [(11, 9), (21, 17), (41, 33)]:
        r, *_ = run(f"resolution {nx}x{ny}", iterations=64, alpha=0.8, nx=nx, ny=ny,
                    dt=DT, damping=0.995)
        r["nx"], r["ny"] = nx, ny
        rows.append(r)
    stats["resolution"] = rows

    # Bonus: strain limiting
    rows, series = [], []
    for label, kw in [
        ("4 it", dict(iterations=4)),
        ("4 it + strain limit [0.9, 1.05]", dict(iterations=4, strain_limit=(0.9, 1.05))),
        ("64 it", dict(iterations=64)),
    ]:
        r, m, M, s, faces = run(label, sim_cls=BonusClothSimulator, alpha=0.8, **kw, **base)
        rows.append(r); series.append((m, M))
    stats["strain_limit"] = rows
    strain_plot(series, [r["label"] for r in rows], FIG / "strain_limit.png", "setting")

    # Bonus: sphere collision
    sim = BonusClothSimulator(sphere=DEFAULT_SPHERE, strain_limit=(0.9, 1.05), device="cpu",
                              iterations=64, alpha=0.8, **base)
    c, rad = np.array(DEFAULT_SPHERE[0]), DEFAULT_SPHERE[1]
    frames, contact, pen = {}, [], 0.0
    for k in range(1, STEPS + 1):
        sim.step()
        x = sim.positions.numpy()
        d = np.linalg.norm(x - c, axis=1)
        contact.append(int((d < rad * 1.01).sum()))
        pen = max(pen, float((rad - d).max()))
        for t in SNAP_TIMES:
            if abs(k * DT - t) < 1e-9:
                frames[t] = x.copy()
    stats["sphere"] = {"center": list(DEFAULT_SPHERE[0]), "radius": rad,
                       "first_contact_s": (next(i for i, v in enumerate(contact) if v) + 1) * DT,
                       "max_contact_vertices": max(contact), "final_contact_vertices": contact[-1],
                       "max_penetration_m": pen}
    fig_frames = [frames[t] for t in SNAP_TIMES]
    import matplotlib.image as mpimg
    tiles = []
    for t, x in zip(SNAP_TIMES, fig_frames):
        f, update = render_with_sphere([x], sim.faces, DEFAULT_SPHERE, None, 50,
                                       titles=[f"t = {t:g} s"])
        p = FIG / f"_sphere_{t}.png"
        f.savefig(p, dpi=90)
        plt.close(f)
        tiles.append(mpimg.imread(p))
        p.unlink()
    h = min(im.shape[0] for im in tiles)
    strip = np.concatenate([im[:h] for im in tiles], axis=1)
    plt.imsave(FIG / "sphere_snapshots.png", strip)
    print("sphere", stats["sphere"])

    (HERE / "output" / "stats.json").write_text(json.dumps(stats, indent=2))
    print("wrote", HERE / "output" / "stats.json")


if __name__ == "__main__":
    main()
