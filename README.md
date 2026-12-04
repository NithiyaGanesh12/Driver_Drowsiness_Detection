# Driver Drowsiness Detection

A modular implementation of the GUVI-HCL project brief:
**Driver Drowsiness Detection using Eye Closure and Yawning Analysis with Deep Learning.**

## 1. Dataset folder structure

Place the supplied dataset images in the following folders. Each split must contain
one subfolder per class.

```text
dataset/
  eye_state/
    train/open/         train/closed/
    validation/open/    validation/closed/
    test/open/          test/closed/
  mouth_state/
    train/no_yawn/      train/yawn/
    validation/no_yawn/ validation/yawn/
    test/no_yawn/       test/yawn/
```

If your supplied dataset has different folder names or is arranged as four classes
in one folder, reorganize it into this structure or adjust `TASKS` and the loader.

## 2. Install dependencies

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Google Colab users can run `!pip install -r requirements.txt` after uploading
the project folder or cloning it from GitHub.

## 3. Train all models

```bash
python main.py --mode train --epochs 15
```

This trains four binary classifiers:
- Eye state with a custom CNN
- Eye state with MobileNetV2 transfer learning
- Mouth state with a custom CNN
- Mouth state with MobileNetV2 transfer learning

The best models are saved under `saved_models/`; training histories are saved
under `results/`.

## 4. Evaluate models

```bash
python main.py --mode evaluate
```

Evaluation produces test loss, accuracy, precision, recall, classification reports,
confusion matrices, and training/validation curves.

## 5. Fatigue decision logic

The project brief specifies this rule:
- Eyes open + no yawn -> 0, Alert

The eye model uses class order `[open, closed]`, so its sigmoid output is the probability of `closed`. The mouth model uses `[no_yawn, yawn]`, so its sigmoid output is the probability of `yawn`.
- Yawn -> 1, Mild Fatigue
- Eyes closed -> 2, Severe Fatigue

If both a yawn and closed eyes are predicted, closed eyes take priority and the
result is Severe Fatigue. This is a simplified project rule, not a validated
medical or vehicle-safety assessment.

## 6. Progression graph demonstration

```bash
python main.py --mode demo-progression
```

This creates an example progression CSV and graph. The sample sequence is only
a demonstration. For a real analysis, pass sequential predictions from actual
video frames into `build_progression()`.

`frames_per_interval` must be chosen based on the actual sampling rate. For
example, 60 frames is one minute only when sampling one frame per second.

## 7. Important limitations

- The provided project brief describes image classification and a simulated
  sequential session; it does not specify a complete live camera application.
- A single closed-eye or yawn image cannot reliably establish driver fatigue.
  Real deployments should use temporal measures (such as sustained eye closure),
  robust face/landmark tracking, careful testing across lighting and demographics,
  and fail-safe alerting.
- Do not use this prototype as a real vehicle safety system.
- Compare CNN and MobileNetV2 using the same data splits and report actual measured
  results. Do not invent accuracy figures.
