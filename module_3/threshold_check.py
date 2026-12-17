def check_threshold(confidence, threshold=0.70):
    print("\n================================")
    print("       THRESHOLD CHECK")
    print("================================")

    print("Confidence Score :", round(confidence, 4))
    print("Threshold Value  :", threshold)

    if confidence >= threshold:
        result = "THREAT DETECTED"
        level = "HIGH"
    else:
        result = "LOW CONFIDENCE"
        level = "LOW"

    print("Status           :", result)
    print("Detection Level  :", level)

    return result, level


if __name__ == "__main__":

    confidence = 0.87

    result, level = check_threshold(confidence)

    print("\n================================")
    print("Final Result     :", result)
    print("Final Level      :", level)
    print("================================")