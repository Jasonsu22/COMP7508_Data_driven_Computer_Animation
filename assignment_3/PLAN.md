# Assignment 3 plan: PBD cloth with NVIDIA Warp

**Due: Wednesday 3 December 2026, 23:59 HKT** (Moodle). Today is 27 Nov, so there are 6 days.

Sources used for this plan:

- `COMP7508_Data_driven_Computer_Animation/assignment_3/` (course commit `4991dca`, already merged into your fork): `README.md`, `cloth_pbd.py`, `env_test.py`, `preview.py`, `requirements.txt`
- Tutorial 6, *Position Based Dynamics* (`COMP7508_ANI_T6_PBD.pdf`): the theory the assignment is graded on
- Tutorial 7, *Rigid Body Simulation* (`COMP7508_ANI_T7.pdf`): **not part of Assignment 3**. The README and the last T6 slide never mention it. Use it as background for the bonus (a rigid obstacle for the cloth) and for a likely Assignment 4.

---

## 1. What has to be submitted

One file, `3036837980_SuChuanzhou_assignment3.zip`, containing:

| File | Notes |
|---|---|
| `cloth_pbd.py` | Starter with the **7 TODOs** filled in. Nothing else changed (see rule below). |
| `cloth.mp4` | Video of the simulator. `python cloth_pbd.py --device cpu` writes it: 400 steps at dt = 0.01, 50 fps, about 4 s. |
| `3036837980_SuChuanzhou_3.pdf` | Report. Name and UID first. |
| Bonus source, mesh OBJ | Only if used, e.g. `cloth_pbd_bonus.py` and its video. |

Do **not** include `.venv/`, `frames/`, or Warp's kernel cache.

## 2. Grading

| Part | Weight | What earns it |
|---|---|---|
| TODO 1–2 | 20% | gravity + damping on velocity, predict position, pinned vertex untouched |
| TODO 3–4 | 40% | edge distance error, inverse-mass-weighted correction for both ends, no divide-by-zero |
| TODO 5 | 15% | gather per vertex, relax with `alpha` |
| TODO 6–7 | 15% | velocity from corrected position, commit position, keep pinned vertex fixed |
| Report | 10% | parameters, cloth at several times, **≥ 2 iteration counts and ≥ 2 alpha values**, discussion of stretching and apparent stiffness, bonus |
| Bonus | extra | any extension (collision, extra constraints, interaction), or a well-argued proposal |

**Rule carried over from Assignment 2:** only write code where the TODOs are. Do not add helpers at module level, do not change kernel signatures, `step()`, `main()`, or the mesh code. Everything extra (bonus, experiment scripts) goes in **separate files** that import from `cloth_pbd.py`. The course's starter is commit `4991dca`; before submitting, run `git diff 4991dca -- assignment_3/cloth_pbd.py` and check every change sits at a TODO.

## 3. Folder layout

Same split as Assignments 1 and 2: work is committed in the course submodule, My-Work holds only what is submitted.

```
COMP7508_Data_driven_Computer_Animation/assignment_3/    (code, committed and pushed to the fork)
  PLAN.md                     this file
  cloth_pbd.py                the graded file (TODOs filled here)
  cloth_pbd_bonus.py          bonus: sphere collision + strain limiting
  experiments.py              checks and parameter sweeps -> output/figures, output/stats.json
  env_test.py, preview.py, requirements.txt, README.md   course starter, unchanged
  output/                     report.html, figures/, stats.json, the PDF, videos/
  .venv/                      Warp environment (git-ignored)

My-Work/
  Su Chuanzhou-3036837980-assignment_3/    exactly the files in the zip
  Su Chuanzhou-3036837980-assignment_3.zip
```

## 4. Environment (step 0)

The `ani` env is Python 3.8; Warp 1.19 needs 3.10+. This Mac is Apple Silicon, so Warp runs on **CPU only**. That is fine; the README treats `--device cpu` as the default.

```bash
cd COMP7508_Data_driven_Computer_Animation/assignment_3
python3.11 -m venv .venv          # or: conda create -n ani3 python=3.11
source .venv/bin/activate
python -m pip install -r requirements.txt
python env_test.py                # expects "Warp cpu environment check passed."
```

The course's `.gitignore` already ignores `.venv/`, `frames/` and `_build/`. Its `cloth.mp4` rule matches at any depth, so `output/videos/cloth.mp4` has to be committed with `git add -f`.

## 5. The seven TODOs

Notation: `w = inverse_mass[i]` (0 for the pinned vertex), `p` = predicted position, `L` = rest length.

The algorithm is T6's PBD loop (slide 16):

```
v ← v + Δt·f/m          (TODO 1)
p ← x + Δt·v            (TODO 2)
repeat `iterations` times:   p ← Projection(p)     (TODO 3, 4, 5)
v ← (p − x)/Δt          (TODO 6)
x ← p                   (TODO 7)
```

### TODO 1–2: `predict_positions`

- If `inverse_mass[i] == 0`: set velocity to zero and `predicted[i] = positions[i]`, then return.
- Otherwise: `v = (velocities[i] + dt * gravity) * damping`, write it back to `velocities[i]`.
- Then `predicted[i] = positions[i] + dt * v`.

Gravity is passed in by `step()` as `(0, −9.8, −3.0)`. The −3 in z acts like a steady wind, so the cloth swings out of its plane. Mention this in the report. Damping 0.995 per step removes about 0.5% of velocity each step.

### TODO 3–4: `project_edges`

- `d = predicted[a] − predicted[b]`, `len = wp.length(d)`, `C = len − rest_length[e]`.
- `wa, wb = inverse_mass[a], inverse_mass[b]`, `wsum = wa + wb`.
- **Guards:** if `len < 1e-8` or `wsum == 0`, write zero corrections and return. That covers coincident endpoints and an edge between two fixed vertices.
- `n = d / len`
- `correction_a[e] = −(wa / wsum) · C · n`
- `correction_b[e] = +(wb / wsum) · C · n`

This is T6 slide 8, written with inverse masses: `m_j/(m_i+m_j) = w_i/(w_i+w_j)`. In that form a pinned vertex (w = 0) gets no correction and its neighbour takes all of it.

**Slide typo to avoid:** T6 slide 23 (strain limiting) uses `m_j` in both lines. The second line should be `m_i`. Use the inverse-mass form above.

Write the corrections to the per-edge arrays only. Never touch `predicted` here: the README requires edges to stay separate until the gather step, which is what makes this a Jacobi solve rather than Gauss–Seidel.

### TODO 5: `gather_corrections`

- `next_predicted[i] = predicted[i] + alpha * total / float(count)`
- Averaging over incident edges is the standard Jacobi PBD fix. Without it, a vertex with 6 edges is pushed about 6× too far and the solve oscillates. `alpha` (default 0.8, range 0–1) is the relaxation factor: a smaller alpha means slower convergence per iteration, so the cloth looks softer.
- The pinned branch (`inverse_mass == 0` → rest position) and the `count == 0` branch are already provided; leave them.

### TODO 6–7: `update_state`

- Pinned vertex: velocity 0, position unchanged.
- Otherwise: `velocities[i] = (predicted[i] − positions[i]) / dt`, then `positions[i] = predicted[i]`.
- Order matters: compute the velocity **before** overwriting `positions`.

### Checks once the TODOs are written

1. `python env_test.py` passes.
2. `python cloth_pbd.py --device cpu` runs 400 steps, writes `frames/` and `cloth.mp4`, and the cloth falls, swings and settles, hanging from the top-middle vertex.
3. Small numeric checks (in `experiments.py`, not in the graded file):
   - the pinned vertex stays exactly at its rest position for all 400 steps;
   - no NaN or inf anywhere;
   - edge strain `len/L − 1`: report its max and mean. With 64 iterations it should be a few percent at most, and it should shrink as iterations grow;
   - one edge between two vertices placed at the same point gives zero correction, not NaN.
4. Watch the video: no jitter, no explosion, a smooth hang.

## 6. Experiments for the report (`experiments.py`)

`experiments.py` imports `ClothSimulator` and runs headless; the graded file is never edited for this. For each run, record per step:

- mean and max edge strain `|len/L − 1|`;
- the drop of the lowest vertex (how far the cloth sags);
- wall time per step;
- 4 snapshots at t = 0.5, 1, 2 and 4 s, rendered with `preview.py`'s renderer.

| Sweep | Values | Fixed |
|---|---|---|
| Iterations | 1, 4, 16, 64 (default), 128 | alpha 0.8 |
| Alpha | 0.2, 0.5, 0.8 (default), 1.0 | 64 iterations |
| Resolution (optional, T6 slide 19) | 11×9, 21×17 (default), 41×33 | 64 iterations, alpha 0.8 |
| Damping (optional) | 0.98, 0.995, 1.0 | defaults |

What T6 predicts, and what the report should confirm or refute with numbers:

- **More iterations** → strain closer to 0 → cloth looks stiffer, less "rubbery" stretch. Cost grows linearly with iterations.
- **Higher alpha** → more correction per iteration → stiffer at the same iteration count. Watch alpha = 1.0 for jitter, since pure Jacobi can overshoot.
- **Higher resolution** → slower convergence → looks softer at the same iterations (slide 19).
- Stiffness in PBD is not a physical parameter. It depends on iterations, alpha, resolution and even dt (slides 17–19). That is the "thinking" part of the discussion.

Figures to produce: strain vs time (one line per setting) for the iteration sweep and the alpha sweep; a snapshot grid (rows = setting, columns = time); a table of final max/mean strain, sag and ms per step.

## 7. Bonus (do after the core is done and verified)

Put this in `cloth_pbd_bonus.py`. It imports the kernels from `cloth_pbd.py` and adds its own kernels and a subclass of `ClothSimulator` with its own `step()`.

1. **Sphere collision** (first choice; it uses T7's rigid-obstacle idea in its simplest form). After each gather, project every vertex that is inside a sphere (centre c, radius r + small thickness) out to the surface along `(p − c)/|p − c|`. Then add friction by damping the tangential part of the velocity in `update_state`. Place the sphere under the cloth so it drapes. Record a second video.
2. **Strain limiting** (comes straight from T6 slides 20–23). Clamp each edge's stretch ratio to `[σmin, σmax]`, e.g. [0.95, 1.05], as a final pass. It removes the over-stretch that low iteration counts leave behind. Show strain before and after on the 4-iteration case: same look as 64 iterations at a fraction of the cost.
3. (Only if time is left) **Bending constraints**: distance constraints between the two opposite vertices of every pair of adjacent triangles. The cloth then holds folds instead of crumpling.

If a bonus is not finished, the README accepts a written proposal. Keep at least one paragraph on it in the report.

## 8. Report outline (`3036837980_SuChuanzhou_3.pdf`, 4–6 pages)

1. Su Chuanzhou, UID 3036837980 (first two lines)
2. Method: the PBD loop and the Jacobi variant; one short paragraph per TODO with its formula, including the guards and why corrections are averaged
3. Parameters: nx = 21, ny = 17, dt = 0.01, 400 steps, iterations 64, alpha 0.8, damping 0.995, gravity (0, −9.8, −3), one pinned vertex
4. Results: the default run at 4 time points
5. Iteration comparison: snapshots, strain curves, table
6. Alpha comparison: the same
7. Discussion: stretching vs apparent stiffness, cost vs quality, resolution effect, why PBD stiffness is not physical, Jacobi vs Gauss–Seidel (T6 slides 11–15)
8. Bonus: method, before/after images, video
9. Short conclusion

## 9. Schedule

| Day | Work |
|---|---|
| Thu 27 Nov | Environment set up, `env_test.py` passes. TODO 1–7 written. Default video made. |
| Fri 28 Nov | Numeric checks, diff check against the starter, watch the video. Commit. |
| Sat 29 Nov | `experiments.py`, iteration and alpha sweeps, figures. |
| Sun 30 Nov | Bonus 1 (sphere) and 2 (strain limiting), bonus video. |
| Mon 1 Dec | Report draft. |
| Tue 2 Dec | Proofread, final diff check, build the zip, check its contents. |
| Wed 3 Dec | Buffer. Upload to Moodle before 23:59 HKT. |

## 10. Risks

- **Editing outside the TODOs** (the Assignment 2 problem): use the diff check in section 2.
- **Warp on macOS:** CPU only. The first run compiles the kernels (slow once, then cached). If the `warp-lang==1.19.0` wheel will not install on Python 3.11 arm64, try 3.12 before changing anything else.
- **Divide by zero:** both guards in TODO 4, plus `count > 0` in TODO 5 (already in the starter).
- **Pinned vertex drift:** handle it in TODO 1 and TODO 7, and check it numerically.
- **Late penalty:** check the Moodle page for the late rule. Assignment 2 deducted 10% per day.
