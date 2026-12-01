
import json
import urllib.request

from .config import (
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    TRANSITION_TIME_THRESHOLD,
    HORIZONTAL_PERSISTENCE_THRESHOLD,
    LOW_MOVEMENT_PROPORTION_THRESHOLD
)


# ============================================================
# GENERATE AI INCIDENT REPORT
# ============================================================

def generate_incident_report(
    incident_details,
    ollama_url=OLLAMA_BASE_URL,
    model=OLLAMA_MODEL
):

    # Only generate a report for confirmed falls
    if not bool(incident_details["confirmed_fall"]):
        return "No incident report generated: fall not confirmed."

    report_fields = [
        "video_name",
        "track_id",
        "horizontal_start_sec",
        "horizontal_end_sec",
        "horizontal_duration_sec",
        "transition_duration_sec",
        "potential_fall",
        "persistence_met",
        "max_rolling_low_movement",
        "low_movement_met",
        "confirmed_fall"
    ]

    # Check that all required fields exist
    missing_fields = [
        field for field in report_fields
        if field not in incident_details.index
    ]

    if missing_fields:
        raise ValueError(
            f"Missing incident fields: {missing_fields}"
        )

    # Extract verified results from Python
    video_name = incident_details["video_name"]
    track_id = incident_details["track_id"]

    start_sec = float(incident_details["horizontal_start_sec"])
    end_sec = float(incident_details["horizontal_end_sec"])

    transition_duration = float(
        incident_details["transition_duration_sec"]
    )

    horizontal_duration = float(
        incident_details["horizontal_duration_sec"]
    )

    low_movement_proportion = float(
        incident_details["max_rolling_low_movement"]
    )

    # Detection thresholds defined by FallGuard
    transition_threshold = TRANSITION_TIME_THRESHOLD
    persistence_threshold = HORIZONTAL_PERSISTENCE_THRESHOLD
    low_movement_threshold = LOW_MOVEMENT_PROPORTION_THRESHOLD

    low_movement_percentage = low_movement_proportion * 100

    required_low_movement_percentage = (
        low_movement_threshold * 100
    )

    # --------------------------------------------------------
    # OLLAMA: Generate a plain-language explanation
    # --------------------------------------------------------

    evidence_for_ai = {
        "posture_transition": "upright to horizontal",
        "transition_duration_seconds": round(
            transition_duration, 2
        ),
        "transition_limit_seconds": transition_threshold,
        "horizontal_duration_seconds": round(
            horizontal_duration, 2
        ),
        "required_horizontal_duration_seconds":
            persistence_threshold,
        "low_movement_percentage": round(
            low_movement_percentage, 1
        ),
        "required_low_movement_percentage": round(
            required_low_movement_percentage, 1
        ),
        "all_detection_conditions_met": True
    }

    prompt = f"""
You are FallGuard's AI explanation assistant.

Python has already analyzed the video, performed all calculations,
checked the thresholds, and confirmed the detection result.

Your ONLY task is to explain in simple everyday language
why the combination of observations is important.

Verified observations:
{json.dumps(evidence_for_ai, indent=2)}

Explain that:
- A person changed rapidly from an upright to a horizontal posture.
- The person remained horizontal for longer than the required duration.
- Very little movement was detected afterward.

Explain why this combination may indicate a fall and why
it is important for the system to raise an alert.

STRICT INSTRUCTIONS:
- Write only 2 or 3 sentences.
- Use simple language suitable for a non-technical person.
- Do not include any numerical values or thresholds.
- Do not calculate or compare measurements.
- Do not change or question the confirmed detection result.
- Never reverse the direction of the posture change.
- Never describe the movement as horizontal to upright.
- Do not invent actions, identity, injuries, or medical conditions.
- Do not claim that an injury occurred.
- Do not write a report heading, disclaimer, or bullet points.
- Return only the explanation paragraph.
"""

    ai_explanation = ""

    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.1,
            "num_predict": 120
        }
    }

    request = urllib.request.Request(
        f"{ollama_url}/api/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    try:

        with urllib.request.urlopen(
            request, timeout=180
        ) as response:

            result = json.loads(
                response.read().decode("utf-8")
            )

        ai_explanation = result.get("response", "").strip()

        # Basic safeguards against unsuitable AI output
        explanation_lower = ai_explanation.lower()

        incorrect_phrases = [
            "horizontal to upright",
            "horizontal-to-vertical",
            "horizontal to vertical",
            "upright to horizontal did not",
            "did not meet",
            "not a fall",
            "no fall"
        ]

        if (
            not ai_explanation
            or any(
                phrase in explanation_lower
                for phrase in incorrect_phrases
            )
            or any(char.isdigit() for char in ai_explanation)
        ):
            ai_explanation = ""

    except Exception as e:

        print(
            f"Ollama explanation unavailable: {str(e)}"
        )

    # Fallback if Ollama is unavailable or produces unsuitable text
    if not ai_explanation:

        ai_explanation = (
            "A rapid change from an upright to a horizontal position, "
            "followed by very little movement, is a pattern that may "
            "indicate a fall. These observations are important because "
            "the person may need assistance."
        )

    # --------------------------------------------------------
    # PYTHON: Assemble the final verified incident report
    # --------------------------------------------------------

    report = f"""
Incident Status:
Confirmed Fall Alert

Video Reference:
{video_name}

Tracked Person:
Person ID: {track_id}

Approximate Event Timeline:
The incident occurred from {start_sec:.2f} to {end_sec:.2f} seconds into the video.

Evidence Supporting the Alert:

1. Rapid Posture Change:
The person moved from an upright position to a horizontal position in {transition_duration:.2f} seconds. This is within the allowed transition time of {transition_threshold:.2f} seconds, indicating a potential fall.

2. Remaining in a Horizontal Position:
The person remained in a horizontal position for approximately {horizontal_duration:.2f} seconds, exceeding the required duration of {persistence_threshold:.2f} seconds.

3. Little Movement Afterward:
Following the initial horizontal period, the system detected low movement in {low_movement_percentage:.1f}% of the observations in the evaluated 1-second window. This exceeds the required {required_low_movement_percentage:.1f}%, indicating that the person showed very little movement afterward.

AI-Generated Explanation:
{ai_explanation}

Brief Incident Summary:
FallGuard detected a rapid change from an upright to a horizontal position, followed by the person remaining horizontal with very little subsequent movement. All three detection conditions were satisfied, resulting in a Confirmed Fall Alert.

Disclaimer:
This is an automated detection result based on video analysis. It does not confirm an injury or determine the person's medical condition.
"""

    return report.strip()
