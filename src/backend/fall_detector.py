
import numpy as np
import pandas as pd

from .config import (
    UPRIGHT_ANGLE_THRESHOLD,
    HORIZONTAL_ANGLE_THRESHOLD,
    HORIZONTAL_BBOX_RATIO,
    TRANSITION_TIME_THRESHOLD,
    HIP_INACTIVITY_THRESHOLD,
    KEYPOINT_INACTIVITY_THRESHOLD,
    HORIZONTAL_PERSISTENCE_THRESHOLD,
    LOW_MOVEMENT_PROPORTION_THRESHOLD,
    MOVEMENT_OBSERVATION_WINDOW
)


# ============================================================
# FINAL FALL DETECTION EVALUATION
# ============================================================

def evaluate_fall_detection(combined_features_df):

    evaluation_features_df = combined_features_df.copy()

    evaluation_features_df = (
        evaluation_features_df
        .sort_values(["video_name", "track_id", "timestamp"])
        .reset_index(drop=True)
    )

    # --------------------------------------------------------
    # 1. Identify horizontal posture and low movement
    # --------------------------------------------------------

    evaluation_features_df["horizontal_posture"] = (
        (
            evaluation_features_df["torso_angle_smooth"]
            >= HORIZONTAL_ANGLE_THRESHOLD
        )
        &
        (
            evaluation_features_df["bbox_aspect_ratio_smooth"]
            >= HORIZONTAL_BBOX_RATIO
        )
    )

    evaluation_features_df["low_movement"] = (
        (
            evaluation_features_df["abs_hip_velocity_smooth"]
            < HIP_INACTIVITY_THRESHOLD
        )
        &
        (
            evaluation_features_df["keypoint_movement_smooth"]
            < KEYPOINT_INACTIVITY_THRESHOLD
        )
    )

    # --------------------------------------------------------
    # 2. Evaluate horizontal runs for each video and track
    # --------------------------------------------------------

    evaluation_results = []

    for (video_name, track_id), track in evaluation_features_df.groupby(
        ["video_name", "track_id"]
    ):

        track = (
            track.sort_values("timestamp")
            .reset_index(drop=True)
            .copy()
        )

        intervals = track["timestamp"].diff().dropna()

        if intervals.empty:
            continue

        median_interval = intervals.median()

        max_gap = max(
            1.75 * median_interval,
            pd.Timedelta(
                MOVEMENT_OBSERVATION_WINDOW
            ).total_seconds() / 2
        )

        horizontal = (
            track[track["horizontal_posture"]]
            .copy()
            .sort_values("timestamp")
            .reset_index(drop=True)
        )

        if horizontal.empty:
            continue

        horizontal["new_run"] = (
            horizontal["timestamp"].diff() > max_gap
        ).fillna(True)

        horizontal["run_id"] = (
            horizontal["new_run"].cumsum()
        )

        # ----------------------------------------------------
        # 3. Evaluate each horizontal run
        # ----------------------------------------------------

        for run_id, run in horizontal.groupby("run_id"):

            run = run.sort_values("timestamp").copy()

            run_start = run["timestamp"].iloc[0]
            run_end = run["timestamp"].iloc[-1]

            horizontal_duration = (
                run_end - run_start + median_interval
            )

            persistence_met = (
                horizontal_duration
                >= HORIZONTAL_PERSISTENCE_THRESHOLD
            )

            # Check for an upright-to-horizontal transition
            previous_upright = track[
                (track["timestamp"] < run_start)
                &
                (
                    track["torso_angle_smooth"]
                    < UPRIGHT_ANGLE_THRESHOLD
                )
            ]

            if not previous_upright.empty:

                upright_time = previous_upright["timestamp"].iloc[-1]

                transition_duration = run_start - upright_time

                potential_fall = (
                    0 <= transition_duration
                    <= TRANSITION_TIME_THRESHOLD
                )

            else:

                transition_duration = np.nan
                potential_fall = False

            # Calculate rolling low-movement proportion
            run_indexed = run.set_index(
                pd.to_timedelta(run["timestamp"], unit="s")
            )

            rolling_proportion = (
                run_indexed["low_movement"]
                .rolling(
                    MOVEMENT_OBSERVATION_WINDOW,
                    min_periods=1
                )
                .mean()
            )

            evaluation_start = pd.to_timedelta(
                run_start + HORIZONTAL_PERSISTENCE_THRESHOLD,
                unit="s"
            )

            valid_windows = rolling_proportion[
                rolling_proportion.index >= evaluation_start
            ]

            max_rolling_proportion = (
                valid_windows.max()
                if not valid_windows.empty
                else 0.0
            )

            low_movement_met = (
                max_rolling_proportion
                >= LOW_MOVEMENT_PROPORTION_THRESHOLD
            )

            confirmed_fall = (
                potential_fall
                and persistence_met
                and low_movement_met
            )

            evaluation_results.append({
                "video_name": video_name,
                "track_id": track_id,
                "run_id": run_id,
                "horizontal_start_sec": run_start,
                "horizontal_end_sec": run_end,
                "horizontal_duration_sec": horizontal_duration,
                "transition_duration_sec": transition_duration,
                "potential_fall": potential_fall,
                "persistence_met": persistence_met,
                "max_rolling_low_movement": max_rolling_proportion,
                "low_movement_met": low_movement_met,
                "confirmed_fall": confirmed_fall
            })

    # --------------------------------------------------------
    # 4. Detailed evaluation results
    # --------------------------------------------------------

    evaluation_columns = [
        "video_name",
        "track_id",
        "run_id",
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

    consolidated_evaluation_df = pd.DataFrame(
        evaluation_results,
        columns=evaluation_columns
    )

    if not consolidated_evaluation_df.empty:

        consolidated_evaluation_df = (
            consolidated_evaluation_df
            .sort_values(["video_name", "track_id", "run_id"])
            .reset_index(drop=True)
        )

    # --------------------------------------------------------
    # 5. Consolidated summary
    # --------------------------------------------------------

    all_video_names = evaluation_features_df[
        "video_name"
    ].unique()

    summary_results = []

    for video_name in all_video_names:

        video_results = consolidated_evaluation_df[
            consolidated_evaluation_df["video_name"] == video_name
        ]

        summary_results.append({
            "video_name": video_name,
            "horizontal_runs": len(video_results),
            "potential_fall_detected": (
                video_results["potential_fall"].any()
                if not video_results.empty else False
            ),
            "confirmed_fall_detected": (
                video_results["confirmed_fall"].any()
                if not video_results.empty else False
            )
        })

    consolidated_summary_df = pd.DataFrame(summary_results)

    return (
        evaluation_features_df,
        consolidated_evaluation_df,
        consolidated_summary_df
    )
