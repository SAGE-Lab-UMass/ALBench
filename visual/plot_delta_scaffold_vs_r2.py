# import json
# from pathlib import Path
# import numpy as np
# import matplotlib.pyplot as plt


# # =========================================================
# # CONFIG
# # =========================================================
# RESULTS_FILE = Path(
#     "/work/pi_annagreen_umass_edu/nelson/ALBench/results/freesolv_rdkit_entropy_gp/results.json"
# )

# # ✅ NEW SAVE LOCATION
# OUT_DIR = Path("/work/pi_annagreen_umass_edu/nelson/ALBench/plots/scaffold_r2_correlations")
# OUT_DIR.mkdir(parents=True, exist_ok=True)

# OUT_TRAJ = OUT_DIR / "entropy_scaffold_and_r2_trajectories.png"
# OUT_SCAT = OUT_DIR / "diversity_performance_coupling.png"
# OUT_TS   = OUT_DIR / "entropy_scaffold_gain_and_r2_gain_timeseries.png"

# FONT = 18
# LW = 3.0
# DPI = 300


# # =========================================================
# # Helpers
# # =========================================================
# def safe_float_array(recs, key):
#     arr = []
#     for r in recs:
#         v = r.get(key, None)
#         arr.append(np.nan if v is None else float(v))
#     return np.array(arr, dtype=float)


# def align_runs_to_maxlen(arrs):
#     max_len = max(len(a) for a in arrs)
#     out = np.full((len(arrs), max_len), np.nan, dtype=float)
#     for i, a in enumerate(arrs):
#         out[i, :len(a)] = a
#     return out


# def nanmean_std(X):
#     return np.nanmean(X, axis=0), np.nanstd(X, axis=0)


# # =========================================================
# # Load
# # =========================================================
# with open(RESULTS_FILE, "r") as f:
#     runs = json.load(f)

# assert isinstance(runs, list), "Expected results.json to be a list of runs."


# # =========================================================
# # Collect trajectories
# # =========================================================
# scaff_runs = []
# r2_runs = []

# for run in runs:
#     recs = run.get("results", [])
#     if not recs:
#         continue

#     scaff = safe_float_array(recs, "scaffold_retrieval")
#     r2 = safe_float_array(recs, "R2_test")

#     scaff_runs.append(scaff)
#     r2_runs.append(r2)

# if len(scaff_runs) == 0:
#     raise ValueError("No runs with results found in the JSON file.")

# S = align_runs_to_maxlen(scaff_runs)
# R = align_runs_to_maxlen(r2_runs)

# n_runs, T = S.shape
# rounds = np.arange(1, T + 1)


# # =========================================================
# # Plot 1 — RAW TRAJECTORIES
# # =========================================================
# mean_S, std_S = nanmean_std(S)
# mean_R, std_R = nanmean_std(R)

# plt.figure(figsize=(12, 6))

# plt.plot(rounds, mean_S, linewidth=LW, label="Scaffold retrieval (mean)")
# plt.fill_between(rounds, mean_S - std_S, mean_S + std_S, alpha=0.25)

# plt.plot(rounds, mean_R, linewidth=LW, label="Test R² (mean)")
# plt.fill_between(rounds, mean_R - std_R, mean_R + std_R, alpha=0.25)

# plt.xlabel("Active learning round", fontsize=FONT)
# plt.ylabel("Metric value", fontsize=FONT)
# plt.title("Scaffold Diversity and Performance Trajectories (Entropy)", fontsize=FONT + 2)
# plt.legend(fontsize=FONT - 2)

# plt.tight_layout()
# plt.savefig(OUT_TRAJ, dpi=DPI)
# print("Saved:", OUT_TRAJ)


# # =========================================================
# # Lagged coupling calculation
# # =========================================================
# dS = S[:, 1:] - S[:, :-1]
# dR = R[:, 1:] - R[:, :-1]

# dS_for_pair = dS[:, :-1]
# dR_next = dR[:, 1:]

# x = dS_for_pair.flatten()
# y = dR_next.flatten()

# mask = np.isfinite(x) & np.isfinite(y)
# x = x[mask]
# y = y[mask]


# # =========================================================
# # Plot 2 — DIVERSITY–PERFORMANCE COUPLING
# # =========================================================
# plt.figure(figsize=(8, 7))
# plt.scatter(x, y, s=40, alpha=0.7)

# if len(x) >= 2 and np.std(x) > 0:
#     m, b = np.polyfit(x, y, 1)
#     xs = np.linspace(np.min(x), np.max(x), 200)
#     plt.plot(xs, m * xs + b, linewidth=LW)

#     r = np.corrcoef(x, y)[0, 1]
#     txt = f"Linear fit: y = {m:.3g}x + {b:.3g}\nPearson r = {r:.3g}\nN = {len(x)}"
# else:
#     txt = f"N = {len(x)}"

# plt.axhline(0, linestyle="--", linewidth=2)
# plt.axvline(0, linestyle="--", linewidth=2)

# plt.xlabel("Scaffold Gain (t−1 → t)", fontsize=FONT)
# plt.ylabel("Subsequent R² Gain (t → t+1)", fontsize=FONT)
# plt.title("Diversity–Performance Coupling", fontsize=FONT + 2)

# plt.text(
#     0.02, 0.98, txt,
#     transform=plt.gca().transAxes,
#     ha="left", va="top",
#     fontsize=FONT - 6
# )

# plt.tight_layout()
# plt.savefig(OUT_SCAT, dpi=DPI)
# print("Saved:", OUT_SCAT)


# # =========================================================
# # Plot 3 — TIME SERIES OF GAINS
# # =========================================================
# pair_rounds = np.arange(2, T)

# mean_dS, std_dS = nanmean_std(dS_for_pair)
# mean_dR, std_dR = nanmean_std(dR_next)

# plt.figure(figsize=(12, 6))

# plt.plot(pair_rounds, mean_dS, linewidth=LW, label="Scaffold Gain")
# plt.fill_between(pair_rounds, mean_dS - std_dS, mean_dS + std_dS, alpha=0.25)

# plt.plot(pair_rounds, mean_dR, linewidth=LW, label="Subsequent R² Gain")
# plt.fill_between(pair_rounds, mean_dR - std_dR, mean_dR + std_dR, alpha=0.25)

# plt.axhline(0, linestyle="--", linewidth=2)

# plt.xlabel("Active learning round", fontsize=FONT)
# plt.ylabel("Δ value", fontsize=FONT)
# plt.title("Diversity–Performance Dynamics Across Active Learning Rounds", fontsize=FONT + 2)
# plt.legend(fontsize=FONT - 2)

# plt.tight_layout()
# plt.savefig(OUT_TS, dpi=DPI)
# print("Saved:", OUT_TS)


# print("\n✅ All figures saved to:", OUT_DIR)

# =========================================================
# ONE IMAGE: GRID OF COUPLING PLOTS (one subplot per seed)
# =========================================================
import json
from pathlib import Path
import math
import numpy as np
import matplotlib.pyplot as plt

RESULTS_FILE = Path(
    "/work/pi_annagreen_umass_edu/nelson/ALBench/results/Lipo_Chemprop_rdkit_entropy_gp_gnn_retrain/results.json"
    #"/work/pi_annagreen_umass_edu/nelson/ALBench/results/Lipo_Chemprop_entropy_gp_gnn_retrain/results.json"
    #"/work/pi_annagreen_umass_edu/nelson/ALBench/results/Lipo_rdkit_entropy_gp/results.json"

)

OUT_DIR = Path("/work/pi_annagreen_umass_edu/nelson/ALBench/plots/scaffold_r2_correlations")
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_COUPLING_GRID = OUT_DIR / "per_seed_coupling_grid.png"

FONT = 18
LW = 3.0
DPI = 300


def safe_float_array(recs, key):
    arr = []
    for r in recs:
        v = r.get(key, None)
        arr.append(np.nan if v is None else float(v))
    return np.array(arr, dtype=float)


def align_runs_to_maxlen(arrs):
    max_len = max(len(a) for a in arrs)
    out = np.full((len(arrs), max_len), np.nan, dtype=float)
    for i, a in enumerate(arrs):
        out[i, :len(a)] = a
    return out


def get_seed(run, fallback_idx):
    for k in ["seed", "random_state", "rng_seed"]:
        if k in run and run[k] is not None:
            return str(run[k])
    for parent in ["config", "args", "params", "metadata"]:
        if isinstance(run.get(parent, None), dict):
            for k in ["seed", "random_state", "rng_seed"]:
                v = run[parent].get(k, None)
                if v is not None:
                    return str(v)
    return f"run_{fallback_idx:03d}"


def nice_grid(n):
    r = int(math.floor(math.sqrt(n)))
    c = int(math.ceil(n / r)) if r > 0 else 1
    while r * c < n:
        c += 1
    return r, c


# ---- Load
with open(RESULTS_FILE, "r") as f:
    runs = json.load(f)

assert isinstance(runs, list), "Expected results.json to be a list of runs."

# ---- Group runs by seed
seed_to_runs = {}
for i, run in enumerate(runs):
    recs = run.get("results", [])
    if not recs:
        continue
    seed = get_seed(run, i)
    seed_to_runs.setdefault(seed, []).append(run)

if len(seed_to_runs) == 0:
    raise ValueError("No runs with results found in the JSON file.")

seeds = sorted(seed_to_runs.keys(), key=lambda x: (x.startswith("run_"), x))

# ---- Make grid
n = len(seeds)
rows, cols = nice_grid(n)

fig, axes = plt.subplots(rows, cols, figsize=(6.2 * cols, 5.8 * rows))
axes = np.array(axes).reshape(-1)

# Turn off unused
for ax in axes[n:]:
    ax.axis("off")

for idx, seed in enumerate(seeds):
    ax = axes[idx]
    runs_for_seed = seed_to_runs[seed]

    scaff_runs, r2_runs = [], []
    for run in runs_for_seed:
        recs = run.get("results", [])
        scaff_runs.append(safe_float_array(recs, "scaffold_retrieval"))
        r2_runs.append(safe_float_array(recs, "R2_test"))

    S = align_runs_to_maxlen(scaff_runs)
    R = align_runs_to_maxlen(r2_runs)

    # lagged coupling: dS(t-1->t) vs dR(t->t+1)
    dS = S[:, 1:] - S[:, :-1]
    dR = R[:, 1:] - R[:, :-1]

    dS_for_pair = dS[:, :-1]
    dR_next = dR[:, 1:]

    x = dS_for_pair.flatten()
    y = dR_next.flatten()
    msk = np.isfinite(x) & np.isfinite(y)
    x = x[msk]
    y = y[msk]

    ax.scatter(x, y, s=18, alpha=0.7)
    ax.axhline(0, linestyle="--", linewidth=1.5)
    ax.axvline(0, linestyle="--", linewidth=1.5)

    # fit + r
    if len(x) >= 2 and np.std(x) > 0:
        m, b = np.polyfit(x, y, 1)
        xs = np.linspace(np.min(x), np.max(x), 200)
        ax.plot(xs, m * xs + b, linewidth=2.5)

        r = np.corrcoef(x, y)[0, 1]
        txt = f"r={r:.2g}\nN={len(x)}"
    else:
        txt = f"N={len(x)}"

    ax.set_title(f"seed={seed}", fontsize=FONT - 2)
    ax.set_xlabel("Δ Scaffold (t−1→t)", fontsize=FONT - 6)
    ax.set_ylabel("Δ R² next (t→t+1)", fontsize=FONT - 6)
    ax.tick_params(labelsize=FONT - 8)
    ax.text(
        0.03, 0.97, txt,
        transform=ax.transAxes,
        ha="left", va="top",
        fontsize=FONT - 6
    )

fig.suptitle("Per-seed Diversity–Performance Coupling (Entropy)", fontsize=FONT + 4)
fig.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig(OUT_COUPLING_GRID, dpi=DPI)
plt.close(fig)

print("Saved:", OUT_COUPLING_GRID)
print("✅ Done. Grid contains one coupling plot per seed.")
