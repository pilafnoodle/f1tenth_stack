#!/usr/bin/env python3
"""
compare_runs.py

Takes two odom CSV logs and plots speed vs distance on the same graph.

Input CSV format (no header assumed, columns: time, x, y):
    0.05, 0.012, 0.003
    0.10, 0.031, 0.007
    ...

Usage:
    python3 compare_runs.py "run log 1 good.csv" "run log straightness reward.csv"
"""

import math
import csv
import sys
import os


def load_csv(path: str) -> list:
    """Load time, x, y rows. Handles both headered and headerless CSVs."""
    rows = []
    with open(path, newline='') as f:
        sample = f.read(1024)
        f.seek(0)
        # Check if first row is a header
        has_header = not sample.lstrip()[0].replace('.','').replace('-','').isdigit()
        reader = csv.reader(f)
        if has_header:
            next(reader)  # skip header
        for line in reader:
            if len(line) < 3:
                continue
            try:
                rows.append((float(line[0]), float(line[1]), float(line[2])))
            except ValueError:
                continue  # skip malformed rows
    if not rows:
        print(f"ERROR: No data found in {path}")
        sys.exit(1)
    return rows


def compute_speed_trace(rows: list, max_jump: float = 1.0):
    """Returns (distances, speeds) lists."""
    distances = [0.0]
    speeds    = [0.0]
    cumulative_dist = 0.0

    for i in range(1, len(rows)):
        t,  x,  y  = rows[i]
        pt, px, py = rows[i - 1]

        dt   = t - pt
        step = math.sqrt((x - px)**2 + (y - py)**2)

        if step > max_jump or dt <= 0.0:
            continue

        cumulative_dist += step
        distances.append(round(cumulative_dist, 4))
        speeds.append(round(step / dt, 4))

    return distances, speeds


def smooth(values: list, window: int = 10) -> list:
    """Simple moving average to reduce noise in speed signal."""
    out = []
    for i in range(len(values)):
        lo = max(0, i - window // 2)
        hi = min(len(values), i + window // 2 + 1)
        out.append(sum(values[lo:hi]) / (hi - lo))
    return out


def main():
    if len(sys.argv) < 3:
        print("Usage: python3 compare_runs.py <file1.csv> <file2.csv>")
        sys.exit(1)

    path1 = sys.argv[1]
    path2 = sys.argv[2]

    for p in [path1, path2]:
        if not os.path.exists(p):
            print(f"ERROR: File not found: {p}")
            sys.exit(1)

    try:
        import matplotlib.pyplot as plt
        import matplotlib.ticker as ticker
    except ImportError:
        print("matplotlib not installed. Run: pip install matplotlib")
        sys.exit(1)

    # Load and process both runs
    rows1 = load_csv(path1)
    rows2 = load_csv(path2)

    dist1, spd1 = compute_speed_trace(rows1)
    dist2, spd2 = compute_speed_trace(rows2)

    # Clip both traces to the shorter run
    min_dist = min(dist1[-1], dist2[-1])
    dist1, spd1 = zip(*[(d, s) for d, s in zip(dist1, spd1) if d <= min_dist])
    dist2, spd2 = zip(*[(d, s) for d, s in zip(dist2, spd2) if d <= min_dist])
    dist1, spd1 = list(dist1), list(spd1)
    dist2, spd2 = list(dist2), list(spd2)

    # Smooth to reduce per-step noise
    spd1_smooth = smooth(spd1, window=15)
    spd2_smooth = smooth(spd2, window=15)

    label1 = os.path.splitext(os.path.basename(path1))[0]
    label2 = os.path.splitext(os.path.basename(path2))[0]

    print(f"\n{label1}:")
    print(f"  Total distance : {dist1[-1]:.2f} m")
    print(f"  Max speed      : {max(spd1):.2f} m/s")
    print(f"  Avg speed      : {sum(spd1)/len(spd1):.2f} m/s")

    print(f"\n{label2}:")
    print(f"  Total distance : {dist2[-1]:.2f} m")
    print(f"  Max speed      : {max(spd2):.2f} m/s")
    print(f"  Avg speed      : {sum(spd2)/len(spd2):.2f} m/s")

    # Plot
    fig, ax = plt.subplots(figsize=(14, 6))

    ax.plot(dist1, spd1_smooth, color='steelblue',  linewidth=1.8, label=label1)
    ax.plot(dist2, spd2_smooth, color='orangered',  linewidth=1.8, label=label2)

    ax.set_xlabel('Distance (m)', fontsize=12)
    ax.set_ylabel('Speed (m/s)',  fontsize=12)
    ax.set_title('Speed vs Distance — Run Comparison', fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.xaxis.set_minor_locator(ticker.AutoMinorLocator())
    ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())

    plt.tight_layout()

    # Save next to the input files
    out_dir  = os.path.dirname(os.path.abspath(path1))
    out_path = os.path.join(out_dir, 'run_comparison.png')
    plt.savefig(out_path, dpi=150)
    print(f"\nPlot saved: {out_path}")
    plt.show()


if __name__ == '__main__':
    main()