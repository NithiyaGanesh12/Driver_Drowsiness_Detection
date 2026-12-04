def classify_fatigue(eye_state, mouth_state):
    """
    Map two binary predictions into the project's three fatigue stages.
    eye_state: 'open' or 'closed'
    mouth_state: 'no_yawn' or 'yawn'

    Priority follows the project brief: closed -> severe; otherwise yawn -> mild;
    otherwise open + no_yawn -> alert.
    """
    eye_state = eye_state.lower().strip()
    mouth_state = mouth_state.lower().strip()

    if eye_state not in {"open", "closed"}:
        raise ValueError("eye_state must be 'open' or 'closed'")
    if mouth_state not in {"yawn", "no_yawn"}:
        raise ValueError("mouth_state must be 'yawn' or 'no_yawn'")

    if eye_state == "closed":
        return 2, "Severe Fatigue"
    if mouth_state == "yawn":
        return 1, "Mild Fatigue"
    return 0, "Alert"

def classify_from_probabilities(eye_closed_probability, yawn_probability,
                                threshold=0.5):
    eye = "closed" if eye_closed_probability >= threshold else "open"
    mouth = "yawn" if yawn_probability >= threshold else "no_yawn"
    level, label = classify_fatigue(eye, mouth)
    return {
        "eye_state": eye,
        "mouth_state": mouth,
        "fatigue_level": level,
        "fatigue_label": label,
    }
