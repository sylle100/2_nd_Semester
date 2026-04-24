"""
FrontierSwarm — Batch Experiment  (CLI version)
Based on: "Frontier-led swarming: Robust multi-robot coverage of unknown environments"
Tran et al., Swarm and Evolutionary Computation 75 (2022) 101171

Three algorithms can be tested, matching the paper's comparison in Tables 2 & 3:

  frontierswarm  — Full algorithm: heterogeneous boids + frontier attraction (default)
  frontier       — Frontier force + separation only; no cohesion or alignment
  swarm          — Pure boids (cohesion + alignment + separation); no frontier force

Usage
-----
  python batch_experiment.py [--algo ALGO] [--runs N] [--arena S] [--robots R] [--out DIR]

Arguments
---------
  --algo   ALGO  Algorithm: frontierswarm | frontier | swarm    (default: frontierswarm)
  --runs   N     Number of independent simulation runs          (default: 25)
  --arena  S     Arena side length in metres; arena is S × S    (default: 40)
  --robots R     Number of robots in the swarm                  (default: 50)
  --out    DIR   Output folder path                             (default: auto-named)

Examples
--------
  python batch_experiment.py --algo frontierswarm --runs 100 --arena 40 --robots 50
  python batch_experiment.py --algo frontier      --runs 100 --arena 40 --robots 50
  python batch_experiment.py --algo swarm         --runs 100 --arena 40 --robots 50

Outputs (inside the output folder)
-----------------------------------
  results.csv          — one row per run: CP, TT, G, O
  summary.csv          — mean ± std / min / max per metric (matches paper table style)
  boxplots.png         — four-panel boxplot across all runs
  coverage_curves.png  — all runs overlaid with median + IQR band
  obstacles.png        — map of the randomly generated obstacles for this batch
"""

import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.ndimage import binary_dilation, label as scipy_label
import csv, os, time

# ─────────────────────────────────────────────
#  PARSE COMMAND-LINE ARGUMENTS
# ─────────────────────────────────────────────
parser = argparse.ArgumentParser(
    description="FrontierSwarm batch experiment — Tran et al. (2022)"
)
parser.add_argument("--algo",   type=str,   default="frontierswarm",
                    choices=["frontierswarm", "frontier", "swarm"],
                    help="Algorithm to run (default: frontierswarm)")
parser.add_argument("--runs",   type=int,   default=25,
                    help="Number of simulation runs (default: 25)")
parser.add_argument("--arena",  type=float, default=40.0,
                    help="Arena side length in metres (default: 40)")
parser.add_argument("--robots", type=int,   default=50,
                    help="Number of robots (default: 50)")
parser.add_argument("--out",    type=str,   default=None,
                    help="Output folder (default: auto-named from parameters)")
args = parser.parse_args()

ALGO     = args.algo
N_RUNS   = args.runs
ARENA_S  = args.arena
N_ROBOTS = args.robots

ARENA_W  = ARENA_S
ARENA_H  = ARENA_S

if args.out:
    OUT_DIR = args.out
else:
    OUT_DIR = f"{ALGO}_runs{N_RUNS}_arena{int(ARENA_S)}_robots{N_ROBOTS}"

os.makedirs(OUT_DIR, exist_ok=True)

# Human-readable algorithm label used in titles and printouts
ALGO_LABELS = {
    'frontierswarm': 'FrontierSwarm (boids + frontier)',
    'frontier':      'Frontier only (no swarming)',
    'swarm':         'Swarm only (no frontier)',
}

# ─────────────────────────────────────────────
#  SIMULATION PARAMETERS  (Table 1 — paper)
# ─────────────────────────────────────────────
MAX_SPEED  = 0.50
MIN_SPEED  = 0.05

# Max steps scales with arena size so larger arenas have enough time.
MAX_STEPS  = 15000

# ── Robot type parameters — Table 1 of the paper ──────────────────
# The swarm is heterogeneous: 80% TurtleBot Burger, 20% Pioneer 3-DX.
# Each robot type has its own weights and radii; they differ mainly in
# boundary avoidance, frontier attraction, and separation radius.
#
#                        Burger   Pioneer 3-DX
ROBOT_TYPES = {
    'burger': {
        'W_cohesion':   0.23,
        'W_alignment':  0.50,
        'W_separation': 1.10,
        'W_boundary':   1.10,
        'W_obstacle':   1.10,
        'W_frontier':   0.08,
        'R_cohesion':   1.50,
        'R_alignment':  6.00,
        'R_separation': 0.65,
        'R_obstacle':   1.70,
    },
    'pioneer': {
        'W_cohesion':   0.21,
        'W_alignment':  0.60,
        'W_separation': 1.20,
        'W_boundary':   0.05,   # Pioneer is much less wall-averse
        'W_obstacle':   1.10,
        'W_frontier':   0.03,   # Pioneer is less frontier-driven
        'R_cohesion':   1.50,
        'R_alignment':  6.00,
        'R_separation': 0.85,   # Pioneer keeps a larger personal space
        'R_obstacle':   1.70,
    },
}

# 80 % Burger / 20 % Pioneer split (paper Section 4.2)
BURGER_FRACTION = 0.80
N_BURGER  = round(N_ROBOTS * BURGER_FRACTION)
N_PIONEER = N_ROBOTS - N_BURGER
# robot_types[i] = 'burger' or 'pioneer'  — assigned at init, fixed per run
ROBOT_TYPE_LIST = ['burger'] * N_BURGER + ['pioneer'] * N_PIONEER

# Shared constants
R_BOUNDARY  = 2.00   # wall activation distance (same for both types)

CO_RES      = 1.0
CO_COLS     = int(ARENA_W / CO_RES)
CO_ROWS     = int(ARENA_H / CO_RES)
UNCOVERED, COVERED, OBSTACLE = 0, 1, 2

# Frontier utility weights (Eq. 18)
PSI_D, PSI_S = 0.001, 1.0
SENSE_RADIUS = 2.0

# ─────────────────────────────────────────────
#  RANDOM OBSTACLE GENERATION
#  Obstacles are generated once per batch run
#  (same layout for all N_RUNS, different seeds
#   only affect robot initialisation & velocity).
#
#  Scale rules:
#    - Number of obstacles ~ arena area / 400  (one per ~20×20 block)
#    - Each obstacle is a rectangle of random size
#      between 4% and 12% of the arena side length
#    - Obstacles are kept away from the spawn zone (arena centre)
#    - Total obstacle area is capped at 15% of free area
# ─────────────────────────────────────────────
OBS_RNG = np.random.default_rng(999)   # fixed seed → same obstacles every run

def generate_obstacles(arena_w, arena_h, rng):
    """
    Randomly generate axis-aligned rectangular obstacles that:
      - Fit within the arena with a margin
      - Do not overlap each other (checked by grid)
      - Do not block the centre spawn zone
    Returns list of (x0, y0, x1, y1) tuples.
    """
    margin      = max(2.0, arena_w * 0.05)   # stay away from walls
    min_size    = max(2.0, arena_w * 0.04)   # smallest obstacle side
    max_size    = max(4.0, arena_w * 0.12)   # largest obstacle side
    n_obstacles = max(2, int(arena_w * arena_h / 400))
    spawn_safe  = max(4.0, arena_w * 0.12)   # clear zone around centre

    cx, cy = arena_w / 2, arena_h / 2
    obstacles  = []
    temp_grid  = np.zeros((int(arena_w), int(arena_h)), bool)

    for _ in range(n_obstacles * 20):   # attempts
        if len(obstacles) >= n_obstacles:
            break
        w = rng.uniform(min_size, max_size)
        h = rng.uniform(min_size, max_size)
        x0 = rng.uniform(margin, arena_w - margin - w)
        y0 = rng.uniform(margin, arena_h - margin - h)
        x1, y1 = x0 + w, y0 + h

        # Reject if it overlaps the centre spawn zone
        if (x0 < cx + spawn_safe and x1 > cx - spawn_safe and
                y0 < cy + spawn_safe and y1 > cy - spawn_safe):
            continue

        # Reject if it overlaps an existing obstacle (grid check)
        c0, r0 = int(x0), int(y0)
        c1, r1 = min(int(x1) + 1, int(arena_w)-1), min(int(y1) + 1, int(arena_h)-1)
        if np.any(temp_grid[c0:c1, r0:r1]):
            continue

        obstacles.append((x0, y0, x1, y1))
        temp_grid[c0:c1, r0:r1] = True

    return obstacles

OBSTACLES = generate_obstacles(ARENA_W, ARENA_H, OBS_RNG)

# ─────────────────────────────────────────────
#  BUILD STATIC OBSTACLE GRID
# ─────────────────────────────────────────────
def world_to_grid(wx, wy):
    return int(wx / CO_RES) % CO_COLS, int(wy / CO_RES) % CO_ROWS

def grid_to_world(c, r):
    return (c + 0.5) * CO_RES, (r + 0.5) * CO_RES

obs_map = np.zeros((CO_COLS, CO_ROWS), dtype=np.uint8)
for (x0, y0, x1, y1) in OBSTACLES:
    c0, r0 = world_to_grid(x0, y0)
    c1, r1 = world_to_grid(x1, y1)
    obs_map[max(c0,0):min(c1+1,CO_COLS),
            max(r0,0):min(r1+1,CO_ROWS)] = 1

FREE_CELLS = int(np.sum(obs_map == 0))
sc_cells   = int(SENSE_RADIUS / CO_RES) + 1

# ─────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────
def tor_diff(a, b):
    d = a - b
    d[0] -= ARENA_W * round(d[0] / ARENA_W)
    d[1] -= ARENA_H * round(d[1] / ARENA_H)
    return d

def normalise(v):
    n = np.linalg.norm(v)
    return np.zeros(2) if n < 1e-8 else v / n

def clip_speed(v):
    s = np.linalg.norm(v)
    if s > MAX_SPEED:    return v / s * MAX_SPEED
    if 0 < s < MIN_SPEED: return v / s * MIN_SPEED
    return v

def in_obstacle(x, y):
    for (x0, y0, x1, y1) in OBSTACLES:
        if x0 <= x <= x1 and y0 <= y <= y1:
            return True
    return False

# ─────────────────────────────────────────────
#  FRONTIER SEARCH  (scipy — fast)
# ─────────────────────────────────────────────
_STRUCT4 = np.array([[0,1,0],[1,0,1],[0,1,0]], bool)
_STRUCT8 = np.ones((3,3), bool)

def find_frontiers(co):
    covered_mask   = (co == COVERED)
    uncovered_mask = (co == UNCOVERED)
    frontier_mask  = uncovered_mask & binary_dilation(covered_mask, structure=_STRUCT4)
    labeled, n_regions = scipy_label(frontier_mask, structure=_STRUCT8)
    if n_regions == 0:
        return []
    regions = []
    for rid in range(1, n_regions + 1):
        cols, rows = np.where(labeled == rid)
        regions.append(list(zip(cols.tolist(), rows.tolist())))
    return regions

def best_frontiers_all(regions, pos):
    """Return the best frontier centroid for every robot (vectorised, Eq. 18)."""
    targets = [None] * N_ROBOTS
    if not regions:
        return targets
    reg_centroids = np.array([
        [(c + 0.5) * CO_RES for c, r in reg],
        [(r + 0.5) * CO_RES for c, r in reg]
    ] for reg in regions)   # list of arrays — build properly below

    centroids = np.array([
        [np.mean([(c + 0.5) * CO_RES for c, r in reg]),
         np.mean([(r + 0.5) * CO_RES for c, r in reg])]
        for reg in regions
    ])                          # (R, 2)
    sizes = np.array([len(reg) for reg in regions], dtype=float)   # (R,)

    for i in range(N_ROBOTS):
        diff  = centroids - pos[i]              # (R, 2)
        dists = np.linalg.norm(diff, axis=1)    # (R,)
        costs = PSI_D * dists - PSI_S * sizes
        best  = int(np.argmin(costs))
        targets[i] = tuple(centroids[best])
    return targets

# ─────────────────────────────────────────────
#  BOID FORCES  (vectorised, per-robot radii)
# ─────────────────────────────────────────────
def boid_forces(pos, vel, r_coh_arr, r_sep_arr):
    """
    Compute cohesion, alignment, separation for each robot.
    r_coh_arr and r_sep_arr are (N,) arrays of per-robot radii.
    """
    N  = len(pos)
    fc = np.zeros((N, 2)); fa = np.zeros((N, 2)); fs = np.zeros((N, 2))
    diff = pos[:, None, :] - pos[None, :, :]
    diff[..., 0] -= ARENA_W * np.round(diff[..., 0] / ARENA_W)
    diff[..., 1] -= ARENA_H * np.round(diff[..., 1] / ARENA_H)
    dist = np.linalg.norm(diff, axis=-1)
    np.fill_diagonal(dist, np.inf)
    for i in range(N):
        ci = np.where(dist[i] < r_coh_arr[i])[0]
        si = np.where(dist[i] < r_sep_arr[i])[0]
        if len(ci): fc[i] = np.mean(-diff[i, ci], axis=0); fa[i] = np.mean(vel[ci], axis=0)
        if len(si): fs[i] = np.mean(diff[i, si], axis=0)
    return fc, fa, fs

def obs_forces_all(pos, co_shared, r_obs_arr):
    forces = np.zeros((N_ROBOTS, 2))
    obs_cols, obs_rows = np.where(co_shared == OBSTACLE)
    if len(obs_cols) == 0:
        return forces
    obs_world = np.column_stack([
        (obs_cols + 0.5) * CO_RES,
        (obs_rows + 0.5) * CO_RES
    ])
    for i in range(N_ROBOTS):
        diff = pos[i] - obs_world
        dist = np.linalg.norm(diff, axis=1)
        mask = (dist > 1e-6) & (dist < r_obs_arr[i])
        if np.any(mask):
            s = (r_obs_arr[i] - dist[mask]) / r_obs_arr[i]
            forces[i] = np.sum((diff[mask] / dist[mask, None]) * s[:, None], axis=0)
    return forces

# ─────────────────────────────────────────────
#  SINGLE-RUN FUNCTION
# ─────────────────────────────────────────────
def run_simulation(seed):
    rng = np.random.default_rng(seed)

    # ── Assign robot types (fixed 80/20 split, order shuffled per run) ──
    types = ROBOT_TYPE_LIST.copy()
    rng.shuffle(types)   # shuffle so Pioneers aren't always last in the array

    # Build per-robot parameter arrays from Table 1
    params = [ROBOT_TYPES[t] for t in types]
    w_coh = np.array([p['W_cohesion']   for p in params])
    w_ali = np.array([p['W_alignment']  for p in params])
    w_sep = np.array([p['W_separation'] for p in params])
    w_bnd = np.array([p['W_boundary']   for p in params])
    w_obs = np.array([p['W_obstacle']   for p in params])
    w_fro = np.array([p['W_frontier']   for p in params])
    r_coh = np.array([p['R_cohesion']   for p in params])
    r_sep = np.array([p['R_separation'] for p in params])
    r_obs = np.array([p['R_obstacle']   for p in params])

    # Spawn robots in a tight cluster at the arena centre
    SC = np.array([ARENA_W / 2, ARENA_H / 2])
    spawn_r = min(1.5, ARENA_S * 0.04)
    pos = np.zeros((N_ROBOTS, 2))
    for i in range(N_ROBOTS):
        while True:
            p = SC + rng.uniform(-spawn_r, spawn_r, 2)
            p = np.clip(p, 0.5, [ARENA_W - 0.5, ARENA_H - 0.5])
            if not in_obstacle(p[0], p[1]):
                pos[i] = p; break

    vel     = np.array([clip_speed(v)
                        for v in rng.uniform(-MAX_SPEED, MAX_SPEED, (N_ROBOTS, 2))])
    co_maps = np.zeros((N_ROBOTS, CO_COLS, CO_ROWS), dtype=np.uint8)

    coverage_history = []
    g_samples        = []
    o_samples        = []
    merged = np.zeros((CO_COLS, CO_ROWS), dtype=np.uint8)
    tt     = MAX_STEPS

    for step in range(1, MAX_STEPS + 1):

        # ── Sense obstacles + mark covered ──
        for i in range(N_ROBOTS):
            cx, cy = world_to_grid(pos[i, 0], pos[i, 1])
            for dc in range(-sc_cells, sc_cells + 1):
                for dr in range(-sc_cells, sc_cells + 1):
                    nc, nr = (cx + dc) % CO_COLS, (cy + dr) % CO_ROWS
                    if obs_map[nc, nr] == 1:
                        owx, owy = grid_to_world(nc, nr)
                        if np.linalg.norm(pos[i] - np.array([owx, owy])) <= SENSE_RADIUS:
                            co_maps[i, nc, nr] = OBSTACLE
            if co_maps[i, cx, cy] != OBSTACLE:
                co_maps[i, cx, cy] = COVERED

        # ── Share CO maps between neighbours (Eq. 17) ──
        # Two robots share maps if either is within the other's cohesion radius.
        diff_pos = pos[:, None, :] - pos[None, :, :]
        diff_pos[..., 0] -= ARENA_W * np.round(diff_pos[..., 0] / ARENA_W)
        diff_pos[..., 1] -= ARENA_H * np.round(diff_pos[..., 1] / ARENA_H)
        dist_mat = np.linalg.norm(diff_pos, axis=-1)
        # Use the minimum of the two robots' cohesion radii (conservative)
        r_coh_mat = np.minimum(r_coh[:, None], r_coh[None, :])
        rows_idx, cols_idx = np.where(
            (dist_mat < r_coh_mat) &
            np.triu(np.ones((N_ROBOTS, N_ROBOTS), bool), k=1)
        )
        for i, j in zip(rows_idx, cols_idx):
            m = np.maximum(co_maps[i], co_maps[j])
            co_maps[i] = m; co_maps[j] = m

        # ── Frontier search (needed by frontierswarm and frontier) ──
        merged  = np.max(co_maps, axis=0)
        regions = find_frontiers(merged) if ALGO != 'swarm' else []

        # ── Boid forces (needed by frontierswarm and swarm) ──
        if ALGO != 'frontier':
            fc, fa, fs = boid_forces(pos, vel, r_coh, r_sep)
        else:
            # Frontier-only: separation still applied to avoid collisions,
            # cohesion and alignment zeroed (matches paper Section 4.4)
            _, _, fs = boid_forces(pos, vel, r_coh, r_sep)
            fc = np.zeros((N_ROBOTS, 2))
            fa = np.zeros((N_ROBOTS, 2))

        f_obs  = obs_forces_all(pos, merged, r_obs)

        # Wall forces — per-robot boundary weight
        f_wall = np.zeros((N_ROBOTS, 2))
        for i in range(N_ROBOTS):
            m = R_BOUNDARY
            if pos[i, 0] < m:          f_wall[i, 0] += (m - pos[i, 0]) / m
            if pos[i, 0] > ARENA_W-m:  f_wall[i, 0] -= (pos[i, 0] - (ARENA_W-m)) / m
            if pos[i, 1] < m:          f_wall[i, 1] += (m - pos[i, 1]) / m
            if pos[i, 1] > ARENA_H-m:  f_wall[i, 1] -= (pos[i, 1] - (ARENA_H-m)) / m

        # Frontier targets (zero force for swarm-only)
        if ALGO != 'swarm':
            targets = best_frontiers_all(regions, pos)
        else:
            targets = [None] * N_ROBOTS

        new_vel = np.zeros_like(vel)
        for i in range(N_ROBOTS):
            ff = (np.array(targets[i]) - pos[i]
                  if targets[i] is not None else np.zeros(2))
            v  = (vel[i]
                  + w_coh[i] * normalise(fc[i])
                  + w_ali[i] * normalise(fa[i])
                  + w_sep[i] * normalise(fs[i])
                  + w_bnd[i] * f_wall[i]
                  + w_obs[i] * f_obs[i]
                  + w_fro[i] * normalise(ff))
            new_vel[i] = clip_speed(v)
        vel = new_vel

        # ── Move + obstacle bounce ──
        old_pos = pos.copy()
        pos = (pos + vel) % np.array([ARENA_W, ARENA_H])
        for i in range(N_ROBOTS):
            c, r = world_to_grid(pos[i, 0], pos[i, 1])
            if obs_map[c, r] == 1:
                pos[i] = old_pos[i]; vel[i] *= -0.5

        # ── Metrics ──
        covered  = int(np.sum(merged == COVERED))
        pct      = 100.0 * covered / FREE_CELLS
        coverage_history.append(pct)

        centroid = np.mean(pos, axis=0)
        g_samples.append(np.mean(np.linalg.norm(pos - centroid, axis=1)))
        mean_vel = np.mean(vel, axis=0)
        o_samples.append(np.mean(np.linalg.norm(vel - mean_vel, axis=1)))

        if pct >= 100.0:
            tt = step; break

    return {
        'CP': coverage_history[-1],
        'TT': tt,
        'G':  float(np.mean(g_samples)),
        'O':  float(np.mean(o_samples)),
        'coverage_history': coverage_history,
    }

# ─────────────────────────────────────────────
#  BATCH LOOP
# ─────────────────────────────────────────────
print("=" * 60)
print(f"  FrontierSwarm Batch — {N_RUNS} runs")
print("=" * 60)
print(f"  Algorithm:  {ALGO_LABELS[ALGO]}")
print(f"  Arena:      {ARENA_W:.0f} × {ARENA_H:.0f} m")
print(f"  Robots:     {N_ROBOTS}  "
      f"({N_BURGER} TurtleBot Burger + {N_PIONEER} Pioneer 3-DX)")
print(f"  Free cells: {FREE_CELLS}  ({CO_COLS}×{CO_ROWS} grid)")
print(f"  Obstacles:  {len(OBSTACLES)} randomly placed")
print(f"  Max steps:  {MAX_STEPS}")
print(f"  Output:     {OUT_DIR}/")
print()

all_results = []
all_curves  = []
t_start     = time.time()

for run_idx in range(N_RUNS):
    seed    = 1000 + run_idx
    t0      = time.time()
    res     = run_simulation(seed)
    elapsed = time.time() - t0

    all_results.append(res)
    all_curves.append(res['coverage_history'])

    status = "✓" if res['CP'] >= 100.0 else "⚠"
    eta    = (time.time() - t_start) / (run_idx + 1) * (N_RUNS - run_idx - 1)
    print(f"  {status} Run {run_idx+1:3d}/{N_RUNS}  "
          f"TT={res['TT']:5d}  CP={res['CP']:6.2f}%  "
          f"G={res['G']:.3f}  O={res['O']:.3f}  "
          f"({elapsed:.1f}s)  ETA {eta/60:.1f}min")

total_min = (time.time() - t_start) / 60
print(f"\n  All {N_RUNS} runs complete in {total_min:.1f} min\n")

# ─────────────────────────────────────────────
#  SAVE CSVs
# ─────────────────────────────────────────────
metrics = {
    'CP (%)':     [r['CP'] for r in all_results],
    'TT (steps)': [r['TT'] for r in all_results],
    'G (m)':      [r['G']  for r in all_results],
    'O (m/s)':    [r['O']  for r in all_results],
}

csv_path = os.path.join(OUT_DIR, "results.csv")
with open(csv_path, 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['run', 'seed', 'algorithm',
                'CP (%)', 'TT (steps)', 'G (m)', 'O (m/s)',
                f'robot_split ({N_BURGER}B+{N_PIONEER}P)'])
    for i, res in enumerate(all_results):
        w.writerow([i + 1, 1000 + i, ALGO,
                    f"{res['CP']:.4f}", res['TT'],
                    f"{res['G']:.4f}", f"{res['O']:.4f}",
                    f"{N_BURGER}xBurger+{N_PIONEER}xPioneer"])
print(f"Results CSV    → {csv_path}")

summary_path = os.path.join(OUT_DIR, "summary.csv")
with open(summary_path, 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['Metric', 'Mean', 'Std', 'Min', 'Max', 'Mean ± Std'])
    for name, vals in metrics.items():
        arr = np.array(vals)
        w.writerow([name,
                    f"{np.mean(arr):.4f}", f"{np.std(arr):.4f}",
                    f"{np.min(arr):.4f}",  f"{np.max(arr):.4f}",
                    f"{np.mean(arr):.2f} ± {np.std(arr):.2f}"])
print(f"Summary CSV    → {summary_path}")

print()
print("── Summary (mean ± std) ──────────────────────────")
for name, vals in metrics.items():
    arr = np.array(vals)
    print(f"  {name:<14}  {np.mean(arr):.2f} ± {np.std(arr):.2f}"
          f"   [{np.min(arr):.2f} – {np.max(arr):.2f}]")
print("──────────────────────────────────────────────────")

# ─────────────────────────────────────────────
#  FIGURE 1 — OBSTACLE MAP
# ─────────────────────────────────────────────
print("\nSaving figures ...")

fig0, ax0 = plt.subplots(figsize=(6, 6))
ax0.set_title(f"Obstacle Layout  ({len(OBSTACLES)} obstacles, arena {ARENA_S:.0f}×{ARENA_S:.0f} m)",
              fontsize=11, pad=8)
ax0.set_xlim(0, ARENA_W); ax0.set_ylim(0, ARENA_H); ax0.set_aspect('equal')
ax0.add_patch(plt.Rectangle((0, 0), ARENA_W, ARENA_H,
                              lw=1.5, edgecolor='#333399', facecolor='none', zorder=5))
for (x0, y0, x1, y1) in OBSTACLES:
    ax0.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0,
                                 facecolor='#cc4444', edgecolor='#992222',
                                 lw=1.0, alpha=0.85, zorder=3))
# Mark spawn zone
spawn_r = min(1.5, ARENA_S * 0.04)
ax0.add_patch(plt.Circle((ARENA_W / 2, ARENA_H / 2), spawn_r * 2,
                           facecolor='none', edgecolor='#00aa66',
                           ls='--', lw=1.2, alpha=0.8, zorder=4))
ax0.text(ARENA_W / 2, ARENA_H / 2, 'spawn', color='#00aa66',
         ha='center', va='center', fontsize=7)
plt.tight_layout(pad=1.2)
obs_path = os.path.join(OUT_DIR, "obstacles.png")
fig0.savefig(obs_path, dpi=150, bbox_inches='tight', facecolor=fig0.get_facecolor())
plt.close(fig0)
print(f"Obstacle map   → {obs_path}")

# ─────────────────────────────────────────────
#  FIGURE 2 — BOXPLOTS
# ─────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(14, 5))

metric_labels  = [ 'TT (steps)', 'G (m)', 'O (m/s)']
metric_colours = [ '#ff9f43', '#229954', '#e74c8b']
metric_data    = [metrics[k] for k in metric_labels]

jitter_rng = np.random.default_rng(0)
for ax, data, label, colour in zip(axes, metric_data, metric_labels, metric_colours):
    bp = ax.boxplot(data, patch_artist=True, widths=0.5,
                    medianprops=dict(color='black', linewidth=2),
                    whiskerprops=dict(color='#333333', linewidth=1.2),
                    capprops=dict(color='#333333', linewidth=1.2),
                    flierprops=dict(marker='o', markerfacecolor=colour,
                                    markeredgecolor='none', markersize=4, alpha=0.6),
                    boxprops=dict(facecolor=colour, alpha=0.35,
                                  edgecolor=colour, linewidth=1.5))
    jitter = jitter_rng.uniform(-0.12, 0.12, len(data))
    ax.scatter(1 + jitter, data, color=colour, alpha=0.45, s=18, zorder=3)
    mean, std = np.mean(data), np.std(data)
    ax.text(0.97, 0.97, f"μ = {mean:.2f}\nσ = {std:.2f}",
            transform=ax.transAxes, ha='right', va='top', color='black', fontsize=8.5,
            bbox=dict(boxstyle='round,pad=0.3', facecolor='#f0f0f0', alpha=0.8))
    ax.set_title(label, fontsize=11, pad=6)
    ax.set_xticks([])

fig.suptitle(
    f"{ALGO_LABELS[ALGO]}  —  {N_RUNS} runs  |  "
    f"{N_BURGER} Burger + {N_PIONEER} Pioneer  |  "
    f"{ARENA_S:.0f}×{ARENA_S:.0f} m arena",
    fontsize=11, y=1.01)
plt.tight_layout()
bp_path = os.path.join(OUT_DIR, "boxplots.png")
fig.savefig(bp_path, dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
plt.close(fig)
print(f"Boxplots       → {bp_path}")

# ─────────────────────────────────────────────
#  FIGURE 3 — COVERAGE CURVES
# ─────────────────────────────────────────────
fig2, ax2 = plt.subplots(figsize=(10, 5))

max_len = max(len(c) for c in all_curves)
padded  = [c + [c[-1]] * (max_len - len(c)) for c in all_curves]

for curve in all_curves:
    ax2.plot(curve, color='#3399ff', alpha=0.12, lw=0.8)

median_curve = np.median(padded, axis=0)
p25_curve    = np.percentile(padded, 25, axis=0)
p75_curve    = np.percentile(padded, 75, axis=0)
steps        = np.arange(max_len)

ax2.fill_between(steps, p25_curve, p75_curve,
                  color='#3399ff', alpha=0.20, label='IQR (25th–75th %ile)')
ax2.plot(median_curve, color='#111111', lw=2, label='Median coverage', zorder=4)

for target, col in zip([20, 50, 80, 100],
                       ['#e6b800', '#e07b00', '#cc2200', '#229954']):
    cross = next((i for i, v in enumerate(median_curve) if v >= target), None)
    ax2.axhline(target, color=col, ls='--', lw=0.9, alpha=0.6)
    if cross is not None:
        ax2.axvline(cross, color=col, ls='--', lw=0.9, alpha=0.6)
        ax2.scatter([cross], [target], color=col, s=50, zorder=5)
        ax2.annotate(f"{target}% (step {cross})",
                     xy=(cross, target),
                     xytext=(cross + max_len * 0.02, target + 3),
                     color=col, fontsize=8,
                     arrowprops=dict(arrowstyle='->', color=col, lw=0.7),
                     bbox=dict(boxstyle='round,pad=0.2', facecolor='white',
                               edgecolor=col, alpha=0.9))

ax2.set_xlabel("Step", fontsize=11)
ax2.set_ylabel("Coverage (%)", fontsize=11)
ax2.set_title(f"{ALGO_LABELS[ALGO]}  —  {N_RUNS} runs  "
              f"({N_BURGER}B + {N_PIONEER}P, {ARENA_S:.0f}×{ARENA_S:.0f} m)",
              fontsize=11, pad=10)
ax2.set_ylim(0, 108)
ax2.set_xlim(0, max_len * 1.05)
ax2.legend(fontsize=9, loc='lower right')

plt.tight_layout()
curves_path = os.path.join(OUT_DIR, "coverage_curves.png")
fig2.savefig(curves_path, dpi=150, bbox_inches='tight', facecolor=fig2.get_facecolor())
plt.close(fig2)
print(f"Coverage curves → {curves_path}")

print(f"\n  Output folder: {OUT_DIR}/")
print("  Done.")