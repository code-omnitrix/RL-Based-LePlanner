"""Generate Figure 1 (two-panel horizon scaling plot) for the 2-page write-up."""
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 8.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

pusht_x = [25, 50, 100, 125]
pusht_series = {
    "LePlanner, far goals": [90, 78, 68, 66],
    "LePlanner (original)":        [96, 68, 24, 20],
    "SHAC, far goals":         [84, 64, 58, 52],
    "SHAC, far, no support":      [80, 56, 40, 36],
    "SHAC, far, no critic":          [82, 62, 18, 24],
    "PPO, far goals":                 [70, 58, 42, 30],
    "PPO, far, stabilized":       [62, 52, 30, 30],
}

tworoom_x = [25, 50, 75]
tworoom_series = {
    "LePlanner, far goals": [64, 58, 48],
    "LePlanner (original)":  [98, 88, 78],
    "SHAC, far goals":   [100, 98, 98],
    "SHAC, far, no critic":    [100, 98, 98],
    "PPO, far goals":    [100, 100, 98],
}

styles = {
    "LePlanner, far goals": dict(color="#111111", marker="D", ls="-",  lw=2.0),
    "LePlanner (original)":        dict(color="#777777", marker="s", ls="--", lw=1.6),
    "SHAC, far goals":         dict(color="#1b7837", marker="o", ls="-",  lw=2.1),
    "SHAC, far, no support":      dict(color="#a6dba0", marker="X", ls="-.", lw=1.6),
    "SHAC, far, no critic":          dict(color="#d95f02", marker="^", ls=":",  lw=1.7),
    "PPO, far goals":                 dict(color="#7570b3", marker="v", ls="--", lw=1.5),
    "PPO, far, stabilized":       dict(color="#2b83ba", marker="P", ls="-.", lw=1.5),
}

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.1), sharey=True)

for label, vals in pusht_series.items():
    xs = [x for x, v in zip(pusht_x, vals) if v is not None]
    ys = [v for v in vals if v is not None]
    ax1.plot(xs, ys, label=label, markersize=4.6, **styles[label])

ax1.axvline(25, color="#555555", lw=0.8, alpha=0.45)
ax1.axvline(100, color="#1b7837", lw=0.8, ls=":", alpha=0.55)
ax1.text(27, 4, "near-goal\ntraining max", fontsize=6.3, color="#555555")
ax1.text(104, 3, "far-goal\ntraining max", fontsize=6.3, color="#1b7837")
ax1.set_title("PushT", fontweight="bold")
ax1.set_xlabel("Goal distance (environment actions)")
ax1.set_ylabel("Real-simulator success (%)")
ax1.set_xticks(pusht_x)
ax1.set_ylim(0, 132)
ax1.set_yticks([0, 20, 40, 60, 80, 100])
ax1.legend(fontsize=5.6, loc="upper right", ncol=2, frameon=True, framealpha=0.95,
           handlelength=2.2, columnspacing=0.8, borderpad=0.3, labelspacing=0.25)

for label, vals in tworoom_series.items():
    ax2.plot(tworoom_x, vals, label=label, markersize=4.8, **styles[label])

ax2.axvline(25, color="#555555", lw=0.8, alpha=0.45)
ax2.annotate("SHAC +20 pts vs original (p=.002)\ncross-room: 36/37 vs 26/37",
             xy=(75, 98), xytext=(51, 6),
             fontsize=6.6, color="#1b7837",
             arrowprops=dict(arrowstyle="->", color="#1b7837", lw=0.9))
ax2.annotate("far-goal LePlanner\n(terminal-only loss)\nstalls near goal",
             xy=(50, 58), xytext=(30, 18),
             fontsize=6.6, color="#111111",
             arrowprops=dict(arrowstyle="->", color="#111111", lw=0.9))
ax2.set_title("TwoRooms", fontweight="bold")
ax2.set_xlabel("Goal distance (environment actions)")
ax2.set_xticks(tworoom_x)
ax2.legend(fontsize=5.6, loc="upper right", ncol=2, frameon=True, framealpha=0.95,
           handlelength=2.2, columnspacing=0.8, borderpad=0.3, labelspacing=0.25)

fig.tight_layout(pad=0.55)
fig.savefig("fig1_horizon_comparison.pdf", bbox_inches="tight")
fig.savefig("fig1_horizon_comparison.png", dpi=220, bbox_inches="tight")
print("Saved fig1_horizon_comparison.pdf and .png")
