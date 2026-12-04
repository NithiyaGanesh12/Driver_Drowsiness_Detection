import argparse
from modules.train import train_all
from modules.evaluate import evaluate_one, plot_training_history
from modules.progression import build_progression, save_progression

def main():
    parser = argparse.ArgumentParser(description="Driver Drowsiness Detection")
    parser.add_argument("--mode", choices=["train", "evaluate", "demo-progression"],
                        default="train")
    parser.add_argument("--epochs", type=int, default=15)
    args = parser.parse_args()

    if args.mode == "train":
        train_all(args.epochs)
    elif args.mode == "evaluate":
        for task in ("eye_state", "mouth_state"):
            for architecture in ("cnn", "mobilenetv2"):
                evaluate_one(task, architecture)
                plot_training_history(task, architecture)
    else:
        # Demonstration sequence only; replace with actual frame predictions.
        sample_levels = [0] * 120 + [1] * 90 + [2] * 60
        intervals = build_progression(sample_levels, frames_per_interval=60)
        csv_path, plot_path = save_progression(intervals)
        print("Demo progression saved:", csv_path, plot_path)
        for item in intervals:
            print(item)

if __name__ == "__main__":
    main()
