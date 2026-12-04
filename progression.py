import csv
import matplotlib.pyplot as plt
from .config import RESULTS_DIR

LABELS = {0: "Alert", 1: "Mild Fatigue", 2: "Severe Fatigue"}

def build_progression(fatigue_levels, frames_per_interval=60):
    """
    Group sequential frame-level fatigue levels into fixed-size intervals.
    Each interval is represented by the mean level, rounded to the nearest
    stage. Example: 60 frames per interval can represent one minute at 1 FPS.
    Set frames_per_interval according to the actual frame sampling rate.
    """
    if frames_per_interval < 1:
        raise ValueError("frames_per_interval must be at least 1")
    if not fatigue_levels:
        raise ValueError("fatigue_levels cannot be empty")
    if any(level not in (0, 1, 2) for level in fatigue_levels):
        raise ValueError("Each fatigue level must be 0, 1, or 2")

    intervals = []
    for start in range(0, len(fatigue_levels), frames_per_interval):
        chunk = fatigue_levels[start:start + frames_per_interval]
        average = sum(chunk) / len(chunk)
        stage = int(round(average))
        intervals.append({
            "interval": len(intervals) + 1,
            "average_level": average,
            "fatigue_level": stage,
            "fatigue_label": LABELS[stage],
        })
    return intervals

def save_progression(intervals, csv_name="fatigue_progression.csv",
                     plot_name="fatigue_progression.png"):
    csv_path = RESULTS_DIR / csv_name
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(intervals[0].keys()))
        writer.writeheader()
        writer.writerows(intervals)

    x = [item["interval"] for item in intervals]
    y = [item["average_level"] for item in intervals]
    plt.figure(figsize=(9, 4))
    plt.plot(x, y, marker="o")
    plt.yticks([0, 1, 2], ["Alert", "Mild Fatigue", "Severe Fatigue"])
    plt.xlabel("Time interval")
    plt.ylabel("Fatigue level")
    plt.title("Driver Fatigue Progression")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plot_path = RESULTS_DIR / plot_name
    plt.savefig(plot_path)
    plt.close()
    return csv_path, plot_path
