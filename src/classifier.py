def classify(rms_value, threshold=0.5):
    if rms_value > threshold:
        return "GRASP"
    else:
        return "RELAX"
