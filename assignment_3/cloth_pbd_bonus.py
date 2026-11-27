"""Bonus: sphere collision and strain limiting on top of the graded PBD cloth.

cloth_pbd.py is imported unchanged. This file adds three kernels and a
subclass of ClothSimulator whose step() inserts them into the PBD loop:

    predict -> repeat { project edges, gather, collide } -> strain limit
            -> update velocity/position -> friction

Run:
    python cloth_pbd_bonus.py --device cpu                       # sphere + strain limit
    python cloth_pbd_bonus.py --iterations 4 --no-sphere --strain-max 1.05
"""

import argparse
from pathlib import Path

import numpy as np
import warp as wp

from cloth_pbd import (
    ClothSimulator, gather_corrections, predict_positions, project_edges,
    update_state,
)


@wp.kernel
def collide_sphere(
    predicted: wp.array(dtype=wp.vec3),
    inverse_mass: wp.array(dtype=float),
    center: wp.vec3,
    radius: float,
):
    """Project any vertex inside the sphere back onto its surface."""
    i = wp.tid()
    if inverse_mass[i] == 0.0:
        return
    d = predicted[i] - center
    dist = wp.length(d)
    if dist < radius:
        if dist > 1.0e-8:
            predicted[i] = center + d * (radius / dist)
        else:
            predicted[i] = center + wp.vec3(0.0, radius, 0.0)


@wp.kernel
def sphere_friction(
    positions: wp.array(dtype=wp.vec3),
    velocities: wp.array(dtype=wp.vec3),
    inverse_mass: wp.array(dtype=float),
    center: wp.vec3,
    radius: float,
    friction: float,
):
    """Damp the tangential velocity of vertices resting on the sphere."""
    i = wp.tid()
    if inverse_mass[i] == 0.0:
        return
    d = positions[i] - center
    dist = wp.length(d)
    if dist < radius * 1.001 and dist > 1.0e-8:
        n = d / dist
        v = velocities[i]
        vn = wp.dot(v, n)
        tangent = v - n * vn
        # Drop any velocity into the sphere, keep any leaving it, damp sliding.
        velocities[i] = n * wp.max(vn, 0.0) + tangent * (1.0 - friction)


@wp.kernel
def project_strain_limit(
    predicted: wp.array(dtype=wp.vec3),
    inverse_mass: wp.array(dtype=float),
    edge_a: wp.array(dtype=wp.int32),
    edge_b: wp.array(dtype=wp.int32),
    rest_length: wp.array(dtype=float),
    sigma_min: float,
    sigma_max: float,
    correction_a: wp.array(dtype=wp.vec3),
    correction_b: wp.array(dtype=wp.vec3),
):
    """T6 slide 23: clamp the stretch ratio sigma = |xa - xb| / L to [min, max]."""
    e = wp.tid()
    a = edge_a[e]
    b = edge_b[e]
    d = predicted[a] - predicted[b]
    length = wp.length(d)
    wa = inverse_mass[a]
    wb = inverse_mass[b]
    w_sum = wa + wb
    correction_a[e] = wp.vec3(0.0, 0.0, 0.0)
    correction_b[e] = wp.vec3(0.0, 0.0, 0.0)
    if length > 1.0e-8 and w_sum > 0.0:
        rest = rest_length[e]
        sigma0 = wp.min(wp.max(length / rest, sigma_min), sigma_max)
        c = length - sigma0 * rest          # zero when already inside the limit
        n = d / length
        correction_a[e] = -(wa / w_sum) * c * n
        correction_b[e] = (wb / w_sum) * c * n


class BonusClothSimulator(ClothSimulator):
    def __init__(self, sphere=None, friction=0.3, strain_limit=None,
                 strain_iterations=16, **kwargs):
        super().__init__(**kwargs)
        self.sphere = sphere                  # (center xyz, radius) or None
        self.friction = friction
        self.strain_limit = strain_limit      # (sigma_min, sigma_max) or None
        self.strain_iterations = strain_iterations

    def _collide(self):
        if self.sphere is None:
            return
        center, radius = self.sphere
        wp.launch(collide_sphere, dim=self.vertex_count,
                  inputs=[self.predicted, self.inverse_mass, wp.vec3(*center),
                          float(radius)], device=self.device)

    def _gather(self, alpha):
        wp.launch(gather_corrections, dim=self.vertex_count,
                  inputs=[self.predicted, self.rest_positions, self.inverse_mass,
                          self.offsets, self.incident, self.correction_a,
                          self.correction_b, self.scratch, alpha],
                  device=self.device)
        self.predicted, self.scratch = self.scratch, self.predicted

    def step(self):
        wp.launch(predict_positions, dim=self.vertex_count,
                  inputs=[self.positions, self.velocities, self.inverse_mass,
                          self.predicted, self.dt, wp.vec3(0.0, -9.8, -3.0),
                          self.damping], device=self.device)
        self._collide()
        for _ in range(self.iterations):
            wp.launch(project_edges, dim=self.edge_count,
                      inputs=[self.predicted, self.inverse_mass, self.edge_a,
                              self.edge_b, self.rest_length, self.correction_a,
                              self.correction_b], device=self.device)
            self._gather(self.alpha)
            self._collide()
        if self.strain_limit is not None:
            lo, hi = self.strain_limit
            for _ in range(self.strain_iterations):
                wp.launch(project_strain_limit, dim=self.edge_count,
                          inputs=[self.predicted, self.inverse_mass, self.edge_a,
                                  self.edge_b, self.rest_length, float(lo), float(hi),
                                  self.correction_a, self.correction_b],
                          device=self.device)
                self._gather(1.0)
                self._collide()
        wp.launch(update_state, dim=self.vertex_count,
                  inputs=[self.positions, self.predicted, self.velocities,
                          self.inverse_mass, self.dt], device=self.device)
        if self.sphere is not None:
            center, radius = self.sphere
            wp.launch(sphere_friction, dim=self.vertex_count,
                      inputs=[self.positions, self.velocities, self.inverse_mass,
                              wp.vec3(*center), float(radius), float(self.friction)],
                      device=self.device)


def render_with_sphere(frames, faces, sphere, output, fps, titles=None,
                       elev=20, azim=-60):
    """Draw cloth and sphere as one polygon set so depth sorting is shared."""
    import imageio_ffmpeg
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter, FuncAnimation
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    def to_plot(p):           # simulation y is up; matplotlib z is up
        return np.stack([p[..., 0], p[..., 2], p[..., 1]], axis=-1)

    sphere_polys = np.zeros((0, 4, 3))
    if sphere is not None:
        (cx, cy, cz), r = sphere
        r = r * 0.95    # draw inside the collision radius: the gap stands for cloth thickness
        u = np.linspace(0, 2 * np.pi, 49)
        v = np.linspace(0, np.pi, 25)
        xs = cx + r * np.outer(np.cos(u), np.sin(v))
        ys = cy + r * np.outer(np.ones_like(u), np.cos(v))
        zs = cz + r * np.outer(np.sin(u), np.sin(v))
        grid = np.stack([xs, ys, zs], axis=-1)
        quads = [[grid[i, j], grid[i + 1, j], grid[i + 1, j + 1], grid[i, j + 1]]
                 for i in range(len(u) - 1) for j in range(len(v) - 1)]
        sphere_polys = to_plot(np.asarray(quads))

    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(111, projection="3d")
    cloth0 = to_plot(frames[0][faces])
    polys = list(cloth0) + list(sphere_polys)
    colors = ["#d66358"] * len(cloth0) + ["#7aa6c2"] * len(sphere_polys)
    edges = ["#554d4a"] * len(cloth0) + ["#5b7f96"] * len(sphere_polys)
    mesh = Poly3DCollection(polys, facecolors=colors, edgecolors=edges,
                            linewidths=0.25, alpha=0.95)
    ax.add_collection3d(mesh)
    pts = to_plot(np.concatenate(frames, axis=0))
    if len(sphere_polys):
        pts = np.concatenate([pts, sphere_polys.reshape(-1, 3)])
    low, high = pts.min(axis=0), pts.max(axis=0)
    span = np.maximum(high - low, 1.0)
    center = (low + high) / 2
    for setter, k in ((ax.set_xlim, 0), (ax.set_ylim, 1), (ax.set_zlim, 2)):
        setter(center[k] - 0.55 * span[k], center[k] + 0.55 * span[k])
    ax.set_box_aspect(tuple(span))
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()
    title = ax.set_title(titles[0] if titles else "")

    def update(k):
        mesh.set_verts(list(to_plot(frames[k][faces])) + list(sphere_polys))
        if titles:
            title.set_text(titles[k])
        return mesh, title

    if output is None:
        return fig, update
    anim = FuncAnimation(fig, update, frames=len(frames), interval=1000 / fps, blit=False)
    plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    anim.save(output, writer=FFMpegWriter(fps=fps))
    plt.close(fig)
    print(f"Wrote {Path(output).resolve()}")


DEFAULT_SPHERE = ((0.0, 0.6, -0.85), 0.7)   # clear of the start plane z = 0, in the swing path


def main():
    parser = argparse.ArgumentParser(description="PBD cloth bonus: sphere + strain limiting")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--nx", type=int, default=21)
    parser.add_argument("--ny", type=int, default=17)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--export-every", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=64)
    parser.add_argument("--dt", type=float, default=0.01)
    parser.add_argument("--alpha", type=float, default=0.8)
    parser.add_argument("--damping", type=float, default=0.995)
    parser.add_argument("--no-sphere", action="store_true")
    parser.add_argument("--friction", type=float, default=0.3)
    parser.add_argument("--strain-min", type=float, default=0.9)
    parser.add_argument("--strain-max", type=float, default=1.05)
    parser.add_argument("--no-strain-limit", action="store_true")
    parser.add_argument("--video", type=Path, default=Path("output/videos/cloth_bonus_sphere.mp4"))
    args = parser.parse_args()

    sphere = None if args.no_sphere else DEFAULT_SPHERE
    limit = None if args.no_strain_limit else (args.strain_min, args.strain_max)
    sim = BonusClothSimulator(sphere=sphere, friction=args.friction, strain_limit=limit,
                              nx=args.nx, ny=args.ny, device=args.device, dt=args.dt,
                              iterations=args.iterations, alpha=args.alpha,
                              damping=args.damping)
    frames, titles = [sim.positions.numpy().copy()], ["t = 0.00 s"]
    for step in range(1, args.steps + 1):
        sim.step()
        if step % args.export_every == 0:
            frames.append(sim.positions.numpy().copy())
            titles.append(f"t = {step * args.dt:.2f} s")
    fps = max(1, round(1.0 / (args.dt * args.export_every)))
    render_with_sphere(frames, sim.faces, sphere, args.video, fps, titles)


if __name__ == "__main__":
    main()
