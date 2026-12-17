import os
import json
from datetime import datetime


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

PROFILE_PATH = os.path.join(
    BASE_DIR,
    "adaptive_threat_profile.json"
)


def update_threat_profile(threat, confidence, status):

    # Load existing profile
    if os.path.exists(PROFILE_PATH):

        with open(PROFILE_PATH, "r") as file:
            profile = json.load(file)

    else:

        profile = {
            "total_predictions": 0,
            "confirmed_threats": 0,
            "low_confidence_cases": 0,
            "threats": {}
        }


    # Update total prediction count
    profile["total_predictions"] += 1


    # Update detection statistics
    if status == "THREAT DETECTED":
        profile["confirmed_threats"] += 1
    else:
        profile["low_confidence_cases"] += 1


    # Create threat entry if it does not exist
    if threat not in profile["threats"]:

        profile["threats"][threat] = {
            "count": 0,
            "last_confidence": 0,
            "last_updated": ""
        }


    # Update threat information
    profile["threats"][threat]["count"] += 1

    profile["threats"][threat]["last_confidence"] = round(
        confidence,
        4
    )

    profile["threats"][threat]["last_updated"] = (
        datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    )


    # Save updated profile
    with open(PROFILE_PATH, "w") as file:

        json.dump(
            profile,
            file,
            indent=4
        )


    # Display adaptive update
    print("\n========================================")
    print("        ADAPTIVE PROFILE UPDATE")
    print("========================================")

    print("Threat Profile   :", threat)
    print("Confidence       :", round(confidence, 4))
    print("Profile Updated  : YES")
    print("Status           :", status)

    print("========================================")
    