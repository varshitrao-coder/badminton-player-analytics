"""Per-player summary JSON and matplotlib figures."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Mapping

import matplotlib

matplotlib.use("Agg")  # headless: figures are only ever written to disk
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from analytics.court import NET_SEGMENT, court_line_segments  # noqa: E402
from analytics.footwork import ZONES, FootworkResult  # noqa: E402

ROLE_COLORS = {"near": "#257de0", "far": "#f47230"}
TEXT = "#191919"
TEXT_MUTED = "#666666"
GRID = "#e6e6e6"
HEAT_CMAP = LinearSegmentedColormap.from_list(
    "heat_blue", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
)


def _round(x: float | None, nd: int = 3) -> float | None:
    return None if x is None or not np.isfinite(x) else round(float(x), nd)


def player_summary(res: FootworkResult) -> dict[str, object]:
    """JSON-serialisable summary of one player's metrics."""
    speed = res.speed[np.isfinite(res.speed)]
    accel = res.accel[np.isfinite(res.accel)]
    tracked = res.duration_s - res.zone_seconds["untracked"]
    recov = [r for r in res.recovery_s if r is not None]
    return {
        "role": res.role,
        "duration_s": _round(res.duration_s),
        "tracked_s": _round(tracked),
        "distance_m": _round(res.distance_m),
        "speed_mps": {
            "mean": _round(float(speed.mean())) if speed.size else None,
            "p95": _round(float(np.percentile(speed, 95))) if speed.size else None,
            "max": _round(float(speed.max())) if speed.size else None,
        },
        "accel_mps2": {
            "p95_accel": _round(float(np.percentile(accel, 95))) if accel.size else None,
            "p95_decel": _round(float(-np.percentile(accel, 5))) if accel.size else None,
        },
        "zone_seconds": {k: _round(v) for k, v in res.zone_seconds.items()},
        "zone_share_of_tracked": {
            z: _round(res.zone_seconds[z] / tracked) if tracked > 0 else None for z in ZONES
        },
        "split_steps": {
            "count": len(res.split_steps),
            "events": [{k: _round(v, 4) if isinstance(v, float) else v for k, v in asdict(s).items()} for s in res.split_steps],
        },
        "base_m": [_round(v) for v in res.base_m] if res.base_m else None,
        "recovery_s": {
            "per_hit": [_round(r) for r in res.recovery_s],
            "mean": _round(float(np.mean(recov))) if recov else None,
        },
    }


def _style(ax: plt.Axes) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT_MUTED)
    ax.tick_params(colors=TEXT_MUTED, labelsize=9)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _draw_court(ax: plt.Axes) -> None:
    for (x0, y0), (x1, y1) in court_line_segments():
        ax.plot([x0, x1], [y0, y1], color=TEXT_MUTED, linewidth=1)
    (x0, y0), (x1, y1) = NET_SEGMENT
    ax.plot([x0, x1], [y0, y1], color=TEXT, linewidth=2)


def plot_heatmap(res: FootworkResult, path: Path) -> None:
    """Top-down court with time-in-cell shading and the player's base position."""
    x_edges, y_edges = res.heatmap_edges
    fig, ax = plt.subplots(figsize=(4.2, 7.5))
    data = np.ma.masked_equal(res.heatmap.T, 0)
    mesh = ax.pcolormesh(x_edges, y_edges, data, cmap=HEAT_CMAP, shading="flat")
    _draw_court(ax)
    if res.base_m:
        ax.plot(*res.base_m, marker="o", markersize=8, color=ROLE_COLORS.get(res.role, TEXT),
                markeredgecolor="white", markeredgewidth=2, linestyle="none", label="base (median position)")
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.1), frameon=False, fontsize=8)
    ax.set_xlim(x_edges[0], x_edges[-1])
    ax.set_ylim(y_edges[-1], y_edges[0])  # far baseline at the top, like the broadcast view
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(f"{res.role.capitalize()} player - court coverage", color=TEXT, fontsize=11)
    cbar = fig.colorbar(mesh, ax=ax, fraction=0.05, pad=0.02)
    cbar.set_label(f"seconds per {x_edges[1] - x_edges[0]:.2f} m cell", color=TEXT_MUTED, fontsize=8)
    cbar.ax.tick_params(labelsize=8, colors=TEXT_MUTED)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_speed(results: Mapping[str, FootworkResult], path: Path) -> None:
    """Speed over time, one panel per player on a shared y-scale (split steps marked)."""
    fig, axes = plt.subplots(len(results), 1, figsize=(10, 2.6 * len(results)), sharex=True, sharey=True, squeeze=False)
    for ax, (role, res) in zip(axes[:, 0], results.items()):
        t = np.arange(len(res.speed)) / res.fps
        color = ROLE_COLORS.get(role, TEXT)
        ax.plot(t, res.speed, color=color, linewidth=1.5, label=f"{role} speed")
        for s in res.split_steps:
            ax.axvline(s.peak / res.fps, color=TEXT_MUTED, linewidth=0.8, linestyle=":")
        _style(ax)
        ax.set_ylabel("speed (m/s)", color=TEXT_MUTED, fontsize=9)
        ax.set_title(f"{role.capitalize()} player", loc="left", color=TEXT, fontsize=10)
    axes[-1, 0].set_xlabel("time (s)   dotted lines = detected split steps", color=TEXT_MUTED, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def plot_zones(results: Mapping[str, FootworkResult], path: Path) -> None:
    """Grouped bars: share of tracked time in front / mid / rear court per player."""
    fig, ax = plt.subplots(figsize=(6, 3.6))
    width = 0.8 / max(1, len(results))
    x = np.arange(len(ZONES))
    for i, (role, res) in enumerate(results.items()):
        tracked = sum(res.zone_seconds[z] for z in ZONES)
        share = [100 * res.zone_seconds[z] / tracked if tracked else 0 for z in ZONES]
        bars = ax.bar(x + (i - (len(results) - 1) / 2) * width, share, width * 0.92,
                      color=ROLE_COLORS.get(role, TEXT), label=role)
        ax.bar_label(bars, fmt="%.0f%%", fontsize=8, color=TEXT_MUTED, padding=2)
    ax.set_xticks(x, [z.capitalize() for z in ZONES])
    ax.set_ylabel("% of tracked time", color=TEXT_MUTED, fontsize=9)
    ax.set_title("Time by court zone (distance from net)", loc="left", color=TEXT, fontsize=11)
    _style(ax)
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def write_report(results: Mapping[str, FootworkResult], out_dir: str | Path) -> dict[str, Path]:
    """Write ``summary.json`` and all figures to ``out_dir``; returns name -> path."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {"summary": out / "summary.json"}
    summary = {role: player_summary(res) for role, res in results.items()}
    paths["summary"].write_text(json.dumps(summary, indent=2))
    for role, res in results.items():
        paths[f"heatmap_{role}"] = out / f"heatmap_{role}.png"
        plot_heatmap(res, paths[f"heatmap_{role}"])
    paths["speed"] = out / "speed.png"
    plot_speed(results, paths["speed"])
    paths["zones"] = out / "zones.png"
    plot_zones(results, paths["zones"])
    return paths
