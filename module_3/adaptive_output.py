def display_adaptive_output(threat, confidence, status, level):

    print("\n========================================")
    print("      ADAPTIVE THREAT DETECTION")
    print("========================================")

    print("Detected Threat   :", threat)
    print("Confidence Score  :", round(confidence, 4))
    print("Detection Status  :", status)
    print("Detection Level   :", level)

    if status == "THREAT DETECTED":
        print("Adaptive Action   : Update Threat Profile")
    else:
        print("Adaptive Action   : Continue Monitoring")

    print("========================================")


if __name__ == "__main__":

    threat = "malware"
    confidence = 0.87
    status = "THREAT DETECTED"
    level = "HIGH"

    display_adaptive_output(
        threat,
        confidence,
        status,
        level
    )