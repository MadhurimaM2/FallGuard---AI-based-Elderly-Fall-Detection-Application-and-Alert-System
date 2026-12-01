
import numpy as np
import pandas as pd

from .config import (
    MOVEMENT_KEYPOINTS,
    SMOOTHING_WINDOW,
    SMOOTHING_COLUMNS
)


# ============================================================
# POSTURE FEATURE CALCULATION
# ============================================================

def calculate_posture_features(pose_records):

    all_posture_records = []

    for record in pose_records:

        keypoints = np.array(record["keypoints"])
        confidences = np.array(record["keypoint_conf"])

        required_indices = [5, 6, 11, 12]
        required_conf = confidences[required_indices]

        if np.any(required_conf < 0.4):
            continue

        shoulder_mid = np.mean(keypoints[[5, 6]], axis=0)
        hip_mid = np.mean(keypoints[[11, 12]], axis=0)

        dx = hip_mid[0] - shoulder_mid[0]
        dy = hip_mid[1] - shoulder_mid[1]

        torso_angle = np.degrees(
            np.arctan2(abs(dx), abs(dy))
        )

        x1, y1, x2, y2 = record["bbox"]

        bbox_width = x2 - x1
        bbox_height = y2 - y1

        bbox_aspect_ratio = (
            bbox_width / bbox_height
            if bbox_height > 0 else np.nan
        )

        all_posture_records.append({
            "video_name": record["video_name"],
            "frame": record["frame"],
            "timestamp": record["timestamp"],
            "track_id": record["track_id"],
            "torso_angle": torso_angle,
            "bbox_width": bbox_width,
            "bbox_height": bbox_height,
            "bbox_aspect_ratio": bbox_aspect_ratio,
            "avg_keypoint_conf": np.mean(required_conf),
            "hip_x": hip_mid[0],
            "hip_y": hip_mid[1],
            "shoulder_x": shoulder_mid[0],
            "shoulder_y": shoulder_mid[1]
        })

    return pd.DataFrame(all_posture_records)


# ============================================================
# MOVEMENT FEATURE CALCULATION
# ============================================================

def calculate_movement_features(all_pose_df):

    movement_records = []

    for (video_name, track_id), group in all_pose_df.groupby(
        ["video_name", "track_id"]
    ):

        group = group.sort_values("frame").reset_index(drop=True)

        for i in range(len(group)):

            current = group.iloc[i]

            current_keypoints = np.array(current["keypoints"])
            current_conf = np.array(current["keypoint_conf"])

            hip_y = (
                current_keypoints[11, 1] +
                current_keypoints[12, 1]
            ) / 2

            x1, y1, x2, y2 = current["bbox"]
            bbox_height = max(y2 - y1, 1)

            hip_velocity = np.nan
            normalized_hip_velocity = np.nan
            keypoint_movement = np.nan

            if i > 0:

                previous = group.iloc[i - 1]

                frame_gap = current["frame"] - previous["frame"]

                if frame_gap == 1:

                    dt = current["timestamp"] - previous["timestamp"]

                    previous_keypoints = np.array(
                        previous["keypoints"]
                    )

                    previous_conf = np.array(
                        previous["keypoint_conf"]
                    )

                    previous_hip_y = (
                        previous_keypoints[11, 1] +
                        previous_keypoints[12, 1]
                    ) / 2

                    previous_bbox = previous["bbox"]

                    previous_height = max(
                        previous_bbox[3] - previous_bbox[1], 1
                    )

                    if dt > 0:

                        hip_velocity = (
                            hip_y - previous_hip_y
                        ) / dt

                        normalized_hip_velocity = (
                            (hip_y - previous_hip_y)
                            / previous_height / dt
                        )

                        valid_joints = [
                            j for j in MOVEMENT_KEYPOINTS
                            if current_conf[j] >= 0.4
                            and previous_conf[j] >= 0.4
                        ]

                        if len(valid_joints) >= 4:

                            displacements = np.linalg.norm(
                                current_keypoints[valid_joints]
                                - previous_keypoints[valid_joints],
                                axis=1
                            )

                            keypoint_movement = (
                                np.mean(displacements)
                                / previous_height / dt
                            )

            movement_records.append({
                "video_name": video_name,
                "frame": current["frame"],
                "timestamp": current["timestamp"],
                "track_id": track_id,
                "hip_y": hip_y,
                "hip_velocity_px_sec": hip_velocity,
                "normalized_hip_velocity": normalized_hip_velocity,
                "keypoint_movement": keypoint_movement
            })

    return pd.DataFrame(movement_records)


# ============================================================
# COMBINING FEATURES AND SMOOTHING
# ============================================================

def build_combined_features(all_posture_df, movement_df):

    combined_features_df = pd.merge(
        all_posture_df,
        movement_df,
        on=["video_name", "frame", "timestamp", "track_id"],
        how="left",
        validate="one_to_one",
        suffixes=("_posture", "_movement")
    )

    # Retain one hip_y column
    if "hip_y_posture" in combined_features_df.columns:
        combined_features_df = combined_features_df.rename(
            columns={"hip_y_posture": "hip_y"}
        )

    if "hip_y_movement" in combined_features_df.columns:
        combined_features_df = combined_features_df.drop(
            columns=["hip_y_movement"]
        )

    combined_features_df = combined_features_df.sort_values(
        ["video_name", "track_id", "timestamp"]
    ).reset_index(drop=True)

    for col in SMOOTHING_COLUMNS:
        combined_features_df[f"{col}_smooth"] = np.nan

    for (video_name, track_id), group in combined_features_df.groupby(
        ["video_name", "track_id"]
    ):

        group = group.sort_values("timestamp")

        time_indexed = group.set_index(
            pd.to_timedelta(group["timestamp"], unit="s")
        )

        smoothed = time_indexed[SMOOTHING_COLUMNS].rolling(
            SMOOTHING_WINDOW,
            min_periods=1
        ).median()

        for col in SMOOTHING_COLUMNS:
            combined_features_df.loc[
                group.index, f"{col}_smooth"
            ] = smoothed[col].to_numpy()

    # Absolute velocity prevents positive and negative
    # movements from cancelling each other out.
    combined_features_df["abs_hip_velocity"] = (
        combined_features_df["normalized_hip_velocity"].abs()
    )

    combined_features_df["abs_hip_velocity_smooth"] = np.nan

    for (video_name, track_id), group in combined_features_df.groupby(
        ["video_name", "track_id"]
    ):

        group = group.sort_values("timestamp")

        time_indexed = group.set_index(
            pd.to_timedelta(group["timestamp"], unit="s")
        )

        smoothed_velocity = time_indexed[
            "abs_hip_velocity"
        ].rolling(
            "500ms",
            min_periods=1
        ).median()

        combined_features_df.loc[
            group.index, "abs_hip_velocity_smooth"
        ] = smoothed_velocity.to_numpy()

    return combined_features_df
