from collections import deque
from dataclasses import dataclass, field
from multiprocessing import Pool, cpu_count
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# ============================================================
# Frontier-led Swarming (paper-inspired implementation)
# Based on:
# Tran et al., "Frontier-led swarming: Robust multi-robot
# coverage of unknown environments", 2022.
#
# This version preserves the paper's distributed architecture:
# - each robot maintains its own local coverage-obstacle matrix
# - robots exchange local maps only with neighbours in range
# - each robot selects frontier regions from its own local map
# It also runs repeated simulations and saves a PNG plot of
# coverage over steps.
# ============================================================

# -----------------------------
# World and simulation settings
# -----------------------------
H, W = 80, 80
N_ROBOTS = 50
TARGET_COVERAGE = 1.0
DT = 1
N_RUNS = int(os.environ.get("FRONTIER_RUNS", "100"))
MAX_STEPS = int(os.environ.get("FRONTIER_MAX_STEPS", "1000"))  # Allow longer runs for 100% coverage
BASE_SEED = 4
OUTPUT_PNG = Path(__file__).with_name("frontier_led_swarm_coverage.png")

# Cell states in each robot's local CO matrix
UNCOVERED = 0
COVERED = 1
OBSTACLE = 2

# -----------------------------
# Parameters inspired by paper
# -----------------------------
W_a = 0.5
W_c = 0.23
W_s = 1.1
W_w = 1.1
W_f = 0.08
W_av = 1.1
W_rand = 0.18

psi_D = 0.001
psi_S = 1.0

R_a = 1.5
R_c = 1.5
R_s = 0.65
R_comm = 1.5
R_av = 1.7
R_sense = 1.7
WALL_MARGIN = 1.5

V_MAX = 0.25
BENCHMARKS = (0.2, 0.5, 0.8, 1.0)


@dataclass
class FrontierLedSwarmSimulation:
    rng: np.random.Generator
    world: np.ndarray = field(init=False)
    positions: np.ndarray = field(init=False)
    velocities: np.ndarray = field(init=False)
    explore_bias: np.ndarray = field(init=False)
    co_mats: list[np.ndarray] = field(init=False)
    free_mask: np.ndarray = field(init=False)
    total_free_cells: int = field(init=False)

    def __post_init__(self):
        self.world = self._create_world()
        self.free_mask = self.world == 0
        self.total_free_cells = int(np.count_nonzero(self.free_mask))

        cy, cx = H // 2, W // 2
        self.positions = np.array(
            [
                [cy + self.rng.uniform(-1.5, 1.5), cx + self.rng.uniform(-1.5, 1.5)]
                for _ in range(N_ROBOTS)
            ],
            dtype=float,
        )
        self.velocities = self.rng.uniform(-0.3, 0.3, size=(N_ROBOTS, 2))
        self.explore_bias = self.rng.uniform(-1.0, 1.0, size=(N_ROBOTS, 2))
        self.co_mats = [np.zeros((H, W), dtype=np.int8) for _ in range(N_ROBOTS)]

    def _create_world(self):
        world = np.zeros((H, W), dtype=np.int8)
        for _ in range(10):
            rh = self.rng.integers(3, 8)
            rw = self.rng.integers(4, 10)
            y = self.rng.integers(1, H - rh - 1)
            x = self.rng.integers(1, W - rw - 1)
            world[y : y + rh, x : x + rw] = 1

        cy, cx = H // 2, W // 2
        world[cy - 3 : cy + 4, cx - 3 : cx + 4] = 0
        return world

    # -----------------------------
    # Utility helpers
    # -----------------------------
    def in_bounds(self, y, x):
        return 0 <= y < H and 0 <= x < W

    def wrap_position(self, pos):
        return np.array([pos[0] % H, pos[1] % W], dtype=float)

    def toroidal_delta(self, src, dst):
        delta = np.array(dst, dtype=float) - np.array(src, dtype=float)
        if delta[0] > H / 2:
            delta[0] -= H
        elif delta[0] < -H / 2:
            delta[0] += H
        if delta[1] > W / 2:
            delta[1] -= W
        elif delta[1] < -W / 2:
            delta[1] += W
        return delta

    def grid_index(self, pos):
        return int(round(pos[0])), int(round(pos[1]))

    def norm(self, v):
        n = np.linalg.norm(v)
        return v / (n + 1e-9)

    def clip_speed(self, v, vmax):
        s = np.linalg.norm(v)
        if s > vmax:
            return v * (vmax / s)
        return v

    def pairwise_geometry(self):
        deltas = np.array([[self.toroidal_delta(self.positions[i], self.positions[j]) 
                           for j in range(N_ROBOTS)] for i in range(N_ROBOTS)])
        dist_sq = np.sum(deltas * deltas, axis=2)
        np.fill_diagonal(dist_sq, np.inf)
        return deltas, dist_sq

    # -----------------------------
    # Sensing and local CO update
    # -----------------------------
    def sense_and_mark(self):
        reach = int(np.ceil(R_sense)) + 1

        for i in range(N_ROBOTS):
            ry, rx = self.positions[i]
            gy, gx = self.grid_index(self.wrap_position((ry, rx)))
            gy, gx = gy % H, gx % W

            if self.world[gy, gx] == 0:
                self.co_mats[i][gy, gx] = COVERED

            for dy in range(-reach, reach + 1):
                for dx in range(-reach, reach + 1):
                    if dy**2 + dx**2 > R_sense**2:
                        continue
                    y = (gy + dy) % H
                    x = (gx + dx) % W
                    if self.world[y, x] == 1:
                        self.co_mats[i][y, x] = OBSTACLE

    def exchange_maps(self, comm_mask):
        old_maps = [co.copy() for co in self.co_mats]
        new_maps = []

        for i in range(N_ROBOTS):
            merged = old_maps[i].copy()
            for k in np.flatnonzero(comm_mask[i]):
                merged = np.maximum(merged, old_maps[k])
            new_maps.append(merged)

        self.co_mats = new_maps

    # -----------------------------
    # Frontier extraction
    # -----------------------------
    def is_frontier_cell(self, co, y, x):
        y, x = y % H, x % W
        if co[y, x] != UNCOVERED:
            return False

        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ny = (y + dy) % H
            nx = (x + dx) % W
            if co[ny, nx] == COVERED:
                return True
        return False

    def connected_frontier_region(self, co, start):
        q = deque([start])
        visited = {start}
        frontier_cells = []

        while q:
            y, x = q.popleft()
            frontier_cells.append((y, x))

            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dy == 0 and dx == 0:
                        continue
                    ny = (y + dy) % H
                    nx = (x + dx) % W
                    if (ny, nx) in visited:
                        continue
                    if not self.is_frontier_cell(co, ny, nx):
                        continue
                    visited.add((ny, nx))
                    q.append((ny, nx))

        return frontier_cells

    def frontier_regions_from_current_cell(self, co, start):
        sy, sx = start
        sy, sx = sy % H, sx % W
        if co[sy, sx] != COVERED:
            return []

        search_q = deque([(sy, sx)])
        visited_free = {(sy, sx)}
        assigned_frontiers = set()
        regions = []

        while search_q:
            y, x = search_q.popleft()

            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ny = (y + dy) % H
                nx = (x + dx) % W

                if co[ny, nx] == COVERED and (ny, nx) not in visited_free:
                    visited_free.add((ny, nx))
                    search_q.append((ny, nx))

                if self.is_frontier_cell(co, ny, nx) and (ny, nx) not in assigned_frontiers:
                    frontier_cells = self.connected_frontier_region(co, (ny, nx))
                    assigned_frontiers.update(frontier_cells)
                    regions.append(frontier_cells)

        return regions

    def choose_best_frontier_region(self, i):
        co = self.co_mats[i]
        start = self.grid_index(self.positions[i])
        regions = self.frontier_regions_from_current_cell(co, start)
        if not regions:
            return None, None

        p = self.positions[i]
        best_region = None
        best_score = np.inf
        best_target = None

        for frontier_cells in regions:
            frontier_pts = np.array(frontier_cells, dtype=float)
            deltas = np.array([self.toroidal_delta(p, pt) for pt in frontier_pts])
            dists = np.linalg.norm(deltas, axis=1)
            closest_idx = int(np.argmin(dists))
            D = float(dists[closest_idx])
            S = len(frontier_cells)
            score = psi_D * D - psi_S * S
            centroid = frontier_pts[closest_idx]  # Use closest point as target

            if score < best_score:
                best_score = score
                best_region = frontier_cells
                best_target = centroid

        return best_region, best_target

    # -----------------------------
    # Boid forces
    # -----------------------------
    def cohesion_force(self, i, cohesion_mask):
        nbrs = cohesion_mask[i]
        if not np.any(nbrs):
            return np.zeros(2)
        center = self.positions[nbrs].mean(axis=0)
        return center - self.positions[i]

    def alignment_force(self, i, alignment_mask):
        nbrs = alignment_mask[i]
        if not np.any(nbrs):
            return np.zeros(2)
        return self.velocities[nbrs].mean(axis=0)

    def separation_force(self, i, separation_mask, pairwise_deltas, pairwise_dist_sq):
        nbrs = separation_mask[i]
        if not np.any(nbrs):
            return np.zeros(2)
        diff = -pairwise_deltas[i, nbrs]
        d_sq = pairwise_dist_sq[i, nbrs][:, None] + 1e-9
        return np.sum(diff / d_sq, axis=0)

    def wall_force(self, i):
        """
        Toroidal world: there are no hard boundaries to avoid.
        """
        return np.zeros(2)

    def obstacle_force(self, i):
        p = self.positions[i]
        force = np.zeros(2)
        closest_d = np.inf

        center_y, center_x = self.grid_index(self.positions[i])
        center_y, center_x = center_y % H, center_x % W
        reach = int(np.ceil(R_av)) + 1
        for dy in range(-reach, reach + 1):
            for dx in range(-reach, reach + 1):
                y = (center_y + dy) % H
                x = (center_x + dx) % W
                if self.world[y, x] != 1:
                    continue

                diff = self.toroidal_delta(p, np.array([y, x], dtype=float))
                d = np.linalg.norm(diff) + 1e-9
                if d < closest_d:
                    closest_d = d
                if d <= R_av:
                    force += diff / (d * d)

        delta = 0.0
        if closest_d < R_av:
            delta = (R_av - closest_d) / max(R_comm, 1e-9)
            delta = max(0.0, min(delta, 1.0))

        scaled = {
            "W_av": W_av * delta if delta > 0 else 0.0,
            "W_a": W_a * max(1 - 2 * delta, 0.0),
            "W_c": W_c * max(1 - 2 * delta, 0.0),
            "W_f": W_f * max(1 - 2 * delta, 0.0),
            "delta": delta,
        }
        return force, scaled

    def exploration_force(self, i):
        self.explore_bias[i] = self.norm(
            0.92 * self.explore_bias[i] + 0.08 * self.rng.uniform(-1.0, 1.0, size=2)
        )
        return self.explore_bias[i]

    def frontier_force(self, i, frontier_centroid, too_close_to_robot):
        if frontier_centroid is None or too_close_to_robot:
            return np.zeros(2)
        return frontier_centroid - self.positions[i]

    def coverage(self):
        merged = np.maximum.reduce(self.co_mats)
        covered_free = np.count_nonzero((merged == COVERED) & self.free_mask)
        if self.total_free_cells == 0:
            return 1.0
        return covered_free / self.total_free_cells

    # -----------------------------
    # Dynamics step
    # -----------------------------
    def step(self):
        self.sense_and_mark()
        pairwise_deltas, pairwise_dist_sq = self.pairwise_geometry()

        separation_mask = pairwise_dist_sq < R_s**2
        cohesion_mask = pairwise_dist_sq < R_c**2
        alignment_mask = pairwise_dist_sq < R_a**2
        comm_mask = pairwise_dist_sq < R_comm**2

        self.exchange_maps(comm_mask)

        new_positions = self.positions.copy()
        new_velocities = self.velocities.copy()

        for i in range(N_ROBOTS):
            _, centroid = self.choose_best_frontier_region(i)

            sep = self.separation_force(i, separation_mask, pairwise_deltas, pairwise_dist_sq)
            coh = self.cohesion_force(i, cohesion_mask)
            ali = self.alignment_force(i, alignment_mask)
            wall = self.wall_force(i)
            obs, scales = self.obstacle_force(i)
            rnd = self.exploration_force(i)

            too_close = bool(np.any(separation_mask[i]))
            fr = self.frontier_force(i, centroid, too_close)

            if scales["delta"] > 0.5:
                v_flock = (
                    W_s * self.norm(sep)
                    + scales["W_av"] * self.norm(obs)
                    + W_w * self.norm(wall)
                )
                v_frontier = np.zeros(2)
            else:
                v_flock = (
                    scales["W_c"] * self.norm(coh)
                    + scales["W_a"] * self.norm(ali)
                    + W_s * self.norm(sep)
                    + W_w * self.norm(wall)
                    + scales["W_av"] * self.norm(obs)
                    + W_rand * rnd
                )
                v_frontier = scales["W_f"] * fr

            new_v = 0.65 * self.velocities[i] + 0.35 * (v_flock + v_frontier)
            new_v = self.clip_speed(new_v, V_MAX)

            cand = self.positions[i] + new_v * DT
            cand = self.wrap_position(cand)
            cy, cx = self.grid_index(cand)
            cy, cx = cy % H, cx % W

            if self.world[cy, cx] == 1:
                bounce_v = -0.2 * new_v
                bounce_cand = self.wrap_position(self.positions[i] + bounce_v * DT)
                by, bx = self.grid_index(bounce_cand)
                by, bx = by % H, bx % W
                if self.world[by, bx] == 0:
                    new_positions[i] = bounce_cand
                    new_velocities[i] = bounce_v
                else:
                    new_velocities[i] = np.zeros(2)
                continue

            new_positions[i] = cand
            new_velocities[i] = new_v

        self.positions[:] = new_positions
        self.velocities[:] = new_velocities

        self.sense_and_mark()
        _, pairwise_dist_sq = self.pairwise_geometry()
        self.exchange_maps(pairwise_dist_sq < R_comm**2)
        return self.coverage()


def run_single_simulation(seed=BASE_SEED):
    sim = FrontierLedSwarmSimulation(rng=np.random.default_rng(seed))
    coverage_history = []
    step_num = 0
    while True:
        coverage = sim.step()
        coverage_history.append(coverage)
        if step_num % 10 == 0:  # Print every 10 steps
            print(f"\rStep {step_num} | Coverage: {coverage:.1%}", end="", flush=True)
        if coverage >= TARGET_COVERAGE:
            print(f"\rStep {step_num} | Coverage: {coverage:.1%} ✓")  # Final print
            break
        step_num += 1
    return coverage_history


def _run_simulation_worker(args):
    run_idx, base_seed = args
    history = run_single_simulation(seed=base_seed + run_idx)
    return run_idx, history


def run_multiple_simulations(n_runs=N_RUNS, base_seed=BASE_SEED, processes=None):
    histories_list = [None] * n_runs
    
    print(f"Running {n_runs} simulations sequentially to show progress...")
    for run_idx in range(n_runs):
        print(f"\n--- Starting run {run_idx + 1}/{n_runs} ---")
        history = run_single_simulation(seed=base_seed + run_idx)
        histories_list[run_idx] = history
        print(f"Run {run_idx + 1:03d}/{n_runs} complete | Steps: {len(history)} | Final coverage: {history[-1]:.1%}")

    # Find max length and pad histories
    max_len = max(len(h) for h in histories_list)
    histories = np.full((n_runs, max_len), np.nan, dtype=float)
    for i, h in enumerate(histories_list):
        histories[i, :len(h)] = h
        histories[i, len(h):] = h[-1]  # Pad with final coverage

    return histories


def plot_coverage_over_steps(histories, output_path=OUTPUT_PNG):
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    mean_coverage = histories.mean(axis=0)
    low_band = np.percentile(histories, 10, axis=0)
    high_band = np.percentile(histories, 90, axis=0)
    steps = np.arange(1, histories.shape[1] + 1)

    fig, ax = plt.subplots(figsize=(11, 6))
    ax.plot(
        steps,
        mean_coverage,
        color="#0b5d8f",
        linewidth=2.5,
        label=f"Mean coverage ({histories.shape[0]} runs)",
    )
    ax.fill_between(
        steps,
        low_band,
        high_band,
        color="#8ecae6",
        alpha=0.35,
        label="10th-90th percentile",
    )

    benchmark_colors = {
        0.2: "#e76f51",
        0.5: "#f4a261",
        0.8: "#2a9d8f",
        1.0: "#264653",
    }
    for benchmark in BENCHMARKS:
        ax.axhline(
            benchmark,
            color=benchmark_colors[benchmark],
            linestyle="--",
            linewidth=1.4,
            label=f"{int(benchmark * 100)}% benchmark",
        )

    ax.set_title("Frontier-Led Swarm Coverage Over Steps")
    ax.set_xlabel("Step")
    ax.set_ylabel("Coverage")
    ax.set_xlim(1, histories.shape[1])
    ax.set_ylim(0, 1.05)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0))
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_final_map(sim, output_path):
    """Plot the fully explored map with robots and obstacles."""
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Merge all robot maps for visualization
    merged_co = np.maximum.reduce(sim.co_mats)
    
    # Create display: obstacles = black, covered = white, uncovered = gray
    display = np.full((H, W), 0.5, dtype=float)  # gray for uncovered
    display[merged_co == COVERED] = 1.0  # white for covered
    display[sim.world == 1] = 0.0  # black for obstacles
    
    ax.imshow(display, cmap='gray', origin='upper', extent=[0, W, H, 0])
    
    # Plot robot positions
    ax.scatter(sim.positions[:, 1], sim.positions[:, 0], 
               s=50, c='red', marker='o', label='Robots', zorder=10)
    
    ax.set_title("Fully Explored Map")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_aspect('equal')
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close(fig)


def main():
    print(f"Running {N_RUNS} simulations until 100% coverage...")
    histories = run_multiple_simulations()
    coverage_png = Path(__file__).with_name("coverage_over_steps.png")
    plot_coverage_over_steps(histories, coverage_png)
    print(f"Saved coverage plot to: {coverage_png}")
    
    # Calculate average metrics across runs
    final_coverages = [h[-1] for h in histories]
    steps_to_completion = []
    for h in histories:
        # Find first step where coverage >= TARGET_COVERAGE
        for i, c in enumerate(h):
            if c >= TARGET_COVERAGE:
                steps_to_completion.append(i + 1)
                break
        else:
            steps_to_completion.append(MAX_STEPS)  # If didn't reach
    
    avg_cp = np.mean(final_coverages) * 100
    avg_ttg = np.mean(steps_to_completion)
    # Obstacles are the same for all runs, so take from one
    sim = FrontierLedSwarmSimulation(rng=np.random.default_rng(BASE_SEED))
    o = np.count_nonzero(sim.world == 1)
    
    print("\n" + "="*50)
    print("AVERAGE SIMULATION RESULTS (100 runs)")
    print("="*50)
    print(f"{'Metric':<15} {'Average Value':<15}")
    print("-"*30)
    print(f"{'CP (%)':<15} {avg_cp:<15.1f}")
    print(f"{'TTG (steps)':<15} {avg_ttg:<15.1f}")
    print(f"{'O (obstacles)':<15} {o:<15}")
    print("="*50)


if __name__ == "__main__":
    main()
