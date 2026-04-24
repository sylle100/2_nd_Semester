import numpy as np
from collections import deque
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.animation import FuncAnimation

# ============================================================
# Swarm exploration without frontier guidance
# Based on the same paper-inspired boid and map-sharing setup,
# but with the frontier attraction removed.
# ============================================================

# -----------------------------
# World and simulation settings
# -----------------------------
H, W = 80, 80
N_ROBOTS = 50
TARGET_COVERAGE = 1.0
DT = 1.0
OUTPUT_FILE = "Bio_inspired_systems/swarm_no_frontier_output.mp4"

np.random.seed(4)

# Cell states in each robot's CO matrix (paper-style)
UNCOVERED = 0
COVERED = 1
OBSTACLE = 2

# Ground-truth world: 0 free, 1 obstacle
world = np.zeros((H, W), dtype=np.int8)

# Add random rectangular obstacles
for _ in range(10):
    rh = np.random.randint(3, 8)
    rw = np.random.randint(4, 10)
    y = np.random.randint(1, H - rh - 1)
    x = np.random.randint(1, W - rw - 1)
    world[y:y+rh, x:x+rw] = 1

# Spawn region clear
cy, cx = H // 2, W // 2
world[cy-3:cy+4, cx-3:cx+4] = 0

# -----------------------------
# Parameters inspired by paper
# -----------------------------
# Boid weights
W_a = 0.5    # alignment
W_c = 0.23   # cohesion
W_s = 1.10   # separation
W_w = 0.0    # wall avoidance (not used in toroidal)
W_av = 1.10  # obstacle avoidance
W_rand = 0.18  # exploration jitter without frontier guidance

# Radii
R_a = 6.0    # alignment radius
R_c = 6.0    # cohesion radius
R_s = 2.2    # separation radius
R_comm = 6.0 # communication radius
R_av = 3.0   # obstacle avoidance radius
R_sense = 3.0

V_MAX = 1.0

# -----------------------------
# Robot state
# -----------------------------
positions = np.array([
    [cy + np.random.uniform(-1.5, 1.5), cx + np.random.uniform(-1.5, 1.5)]
    for _ in range(N_ROBOTS)
], dtype=float)

velocities = np.random.uniform(-0.3, 0.3, size=(N_ROBOTS, 2))
explore_bias = np.random.uniform(-1.0, 1.0, size=(N_ROBOTS, 2))

# Each robot has its own local CO matrix
co_mats = [np.zeros((H, W), dtype=np.int8) for _ in range(N_ROBOTS)]


# -----------------------------
# Utility helpers
# -----------------------------
def in_bounds(y, x):
    return 0 <= y < H and 0 <= x < W

def wrap_index(y, x):
    return int(y) % H, int(x) % W

def wrap_position(pos):
    return np.array([pos[0] % H, pos[1] % W], dtype=float)

def toroidal_delta(src, dst):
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

def norm(v):
    n = np.linalg.norm(v)
    return v / (n + 1e-9)

def clip_speed(v, vmax):
    s = np.linalg.norm(v)
    if s > vmax:
        return v * (vmax / s)
    return v

def is_free_world(pos):
    y, x = wrap_index(round(pos[0]), round(pos[1]))
    return world[y, x] == 0

def neighbors_of(i, radius):
    return [k for k in range(N_ROBOTS) if k != i and np.linalg.norm(toroidal_delta(positions[i], positions[k])) < radius]


# -----------------------------
# Sensing and local CO update
# -----------------------------
def sense_and_mark():
    """
    Paper Section 3.1:
    traversed free cells become COVERED and sensed obstacle cells
    become OBSTACLE.
    """
    for i in range(N_ROBOTS):
        ry, rx = positions[i]

        # mark current cell covered
        gy, gx = wrap_index(round(ry), round(rx))
        if world[gy, gx] == 0:
            co_mats[i][gy, gx] = COVERED

        # mark sensed neighborhood
        center_y, center_x = wrap_index(round(ry), round(rx))
        reach = int(np.ceil(R_sense)) + 1
        for dy in range(-reach, reach + 1):
            for dx in range(-reach, reach + 1):
                y, x = wrap_index(center_y + dy, center_x + dx)
                if np.linalg.norm(toroidal_delta(np.array([ry, rx]), np.array([y, x]))) <= R_sense:
                    if world[y, x] == 1:
                        co_mats[i][y, x] = OBSTACLE


def exchange_maps():
    """
    Paper Eq. (17): phi_i(X,Y,t+1) = max(phi_i(...), phi_k(...))
    Only robots within communication radius exchange maps.
    """
    for i in range(N_ROBOTS):
        for k in neighbors_of(i, R_comm):
            co_mats[i] = np.maximum(co_mats[i], co_mats[k])


# -----------------------------
# Boid forces
# -----------------------------
def cohesion_force(i):
    nbrs = neighbors_of(i, R_c)
    if not nbrs:
        return np.zeros(2)
    center = positions[nbrs].mean(axis=0)
    return toroidal_delta(positions[i], center)

def alignment_force(i):
    nbrs = neighbors_of(i, R_a)
    if not nbrs:
        return np.zeros(2)
    return velocities[nbrs].mean(axis=0)

def separation_force(i):
    nbrs = neighbors_of(i, R_s)
    if not nbrs:
        return np.zeros(2)
    repulse = np.zeros(2)
    for k in nbrs:
        diff = -toroidal_delta(positions[i], positions[k])
        d = np.linalg.norm(diff) + 1e-9
        repulse += diff / (d * d)
    return repulse

def wall_force(i):
    """
    Toroidal world: there are no hard boundaries to avoid.
    """
    return np.zeros(2)

def obstacle_force(i):
    """
    Obstacle avoidance within R_av, paper-inspired Eq. (12).
    """
    p = positions[i]
    force = np.zeros(2)

    closest_d = np.inf
    center_y, center_x = wrap_index(round(p[0]), round(p[1]))
    reach = int(np.ceil(R_av)) + 1
    for dy in range(-reach, reach + 1):
        for dx in range(-reach, reach + 1):
            y, x = wrap_index(center_y + dy, center_x + dx)
            if world[y, x] != 1:
                continue
            diff = -toroidal_delta(p, np.array([y, x], dtype=float))
            d = np.linalg.norm(diff) + 1e-9
            if d < closest_d:
                closest_d = d
            if d <= R_av:
                force += diff / (d * d)

    # dynamic scaling factor like paper Eqs. (23)-(27)
    delta = 0.0
    if closest_d < R_av:
        delta = (R_av - closest_d) / max(R_comm, 1e-9)
        delta = max(0.0, min(delta, 1.0))

    scaled = {
        "W_av": W_av * delta if delta > 0 else 0.0,
        "W_a": W_a * max(1 - 2 * delta, 0.0),
        "W_c": W_c * max(1 - 2 * delta, 0.0),
        "delta": delta,
    }

    return force, scaled


def exploration_force(i):
    """
    Persistent low-amplitude random steering to encourage exploration
    when no frontier term is used.
    """
    global explore_bias

    explore_bias[i] = norm(0.92 * explore_bias[i] + 0.08 * np.random.uniform(-1.0, 1.0, size=2))
    return explore_bias[i]


# -----------------------------
# Dynamics step
# -----------------------------
def step():
    sense_and_mark()
    exchange_maps()

    new_positions = positions.copy()
    new_velocities = velocities.copy()
    exploration_targets = []

    for i in range(N_ROBOTS):
        exploration_targets.append(None)

        sep = separation_force(i)
        coh = cohesion_force(i)
        ali = alignment_force(i)
        wall = wall_force(i)
        obs, scales = obstacle_force(i)
        rnd = exploration_force(i)

        if scales["delta"] > 0.5:
            v_r = W_s * norm(sep) + scales["W_av"] * norm(obs) + W_w * norm(wall)
        else:
            v_r = (
                scales["W_c"] * norm(coh) +
                scales["W_a"] * norm(ali) +
                W_s * norm(sep) +
                W_w * norm(wall) +
                scales["W_av"] * norm(obs) +
                W_rand * rnd
            )
        new_v = 0.65 * velocities[i] + 0.35 * v_r
        new_v = clip_speed(new_v, V_MAX)

        cand = wrap_position(positions[i] + new_v * DT)

        cy_, cx_ = wrap_index(round(cand[0]), round(cand[1]))
        if world[cy_, cx_] == 1:
            new_v *= -0.2
            cand = wrap_position(positions[i] + new_v * DT)

        if world[wrap_index(round(cand[0]), round(cand[1]))] == 0:
            new_positions[i] = cand

        new_velocities[i] = new_v

    positions[:] = new_positions
    velocities[:] = new_velocities
    sense_and_mark()
    exchange_maps()

    # Count only free cells for coverage
    merged = np.maximum.reduce(co_mats)
    free_mask = world == 0
    covered_free = np.count_nonzero((merged == COVERED) & free_mask)
    total_free = np.count_nonzero(free_mask)
    explored = covered_free / total_free if total_free > 0 else 1.0

    return exploration_targets, explored


# -----------------------------
# Visualization
# -----------------------------
fig, ax = plt.subplots(figsize=(10, 7))

def draw(frame, exploration_targets, explored):
    ax.clear()
    print(f"\rStep {frame} | explored={explored:.1%}", end="", flush=True)

    # Merge local maps for visualization only
    merged = np.maximum.reduce(co_mats)

    # display: unknown=0.65, free-covered=1.0, obstacle=0.0
    disp = np.full((H, W), 0.65, dtype=float)
    disp[merged == COVERED] = 1.0
    disp[merged == OBSTACLE] = 0.0

    ax.imshow(disp, cmap="gray", origin="upper", vmin=0, vmax=1)

    # robots
    ax.scatter(positions[:, 1], positions[:, 0], s=60, label="robots")

    # velocity arrows
    for i in range(N_ROBOTS):
        y, x = positions[i]
        vy, vx = velocities[i]
        ax.arrow(x, y, vx * 1.2, vy * 1.2, head_width=0.6, head_length=0.8,
                 length_includes_head=True)

    ax.set_title(f"Swarm Exploration Without Frontier | step={frame} | explored={explored:.1%}")
    ax.set_xlim(0, W - 1)
    ax.set_ylim(H - 1, 0)
    ax.set_aspect("equal")
    ax.legend(loc="upper right")

videowriter = animation.FFMpegWriter(fps=12)
frame = 0
explored = 0.0
with videowriter.saving(fig, OUTPUT_FILE, dpi=fig.dpi):
    while explored < TARGET_COVERAGE:
        frame += 1
        exploration_targets, explored = step()
        draw(frame, exploration_targets, explored)
        fig.canvas.draw()
        videowriter.grab_frame()

print()
plt.close(fig)
