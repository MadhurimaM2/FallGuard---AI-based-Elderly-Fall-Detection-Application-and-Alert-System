
import cv2
import pandas as pd

from ultralytics import YOLO

from .config import (
    MODEL_PATH,
    DEVICE
)

from .feature_extractor import (
    calculate_posture_features,
    calculate_movement_features,
    build_combined_features
)

from .fall_detector import evaluate_fall_detection


# ============================================================
# MODEL LOADING AND POSE EXTRACTION
# ============================================================

def load_pose_model(model_path=MODEL_PATH, device=DEVICE):

    pose_model = YOLO(str(model_path))
    pose_model.to(device)

    return pose_model


def extract_video_pose_records(
    video_name,
    video_path,
    pose_model,
    device=DEVICE,
    track_ids=None
):

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print(f"Could not open {video_name}. Skipping.")
        return []

    video_fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()

    if video_fps <= 0:
        print(f"Invalid FPS for {video_name}. Skipping.")
        return []

    pose_records = []
    frame_index = 0

    allowed_track_ids = (
        set(track_ids) if track_ids is not None else None
    )

    tracking_stream = pose_model.track(
        source=str(video_path),
        stream=True,
        persist=False,
        tracker="bytetrack.yaml",
        conf=0.25,
        imgsz=640,
        device=device,
        verbose=False
    )

    for track_result in tracking_stream:

        if (
            track_result.boxes is not None
            and track_result.boxes.id is not None
        ):

            current_track_ids = (
                track_result.boxes.id.cpu().numpy().astype(int)
            )

            keypoints = track_result.keypoints.xy.cpu().numpy()

            keypoint_conf = (
                track_result.keypoints.conf.cpu().numpy()
            )

            boxes = track_result.boxes.xyxy.cpu().numpy()

            for i, track_id in enumerate(current_track_ids):

                if (
                    allowed_track_ids is not None
                    and track_id not in allowed_track_ids
                ):
                    continue

                pose_records.append({
                    "video_name": video_name,
                    "frame": frame_index,
                    "timestamp": frame_index / video_fps,
                    "track_id": int(track_id),
                    "bbox": boxes[i].tolist(),
                    "keypoints": keypoints[i].tolist(),
                    "keypoint_conf": keypoint_conf[i].tolist()
                })

        frame_index += 1

    print(f"\nVideo: {video_name}")
    print("Frames processed:", frame_index)
    print("Pose records:", len(pose_records))

    print(
        "Tracking IDs:",
        sorted(set(r["track_id"] for r in pose_records))
    )

    return pose_records


# ============================================================
# PROCESS ONE VIDEO
# ============================================================

def process_video(
    video_name,
    video_path,
    pose_model,
    device=DEVICE,
    track_ids=None
):

    # 1. Extract pose records
    pose_records = extract_video_pose_records(
        video_name=video_name,
        video_path=video_path,
        pose_model=pose_model,
        device=device,
        track_ids=track_ids
    )

    if not pose_records:
        print(f"No tracked person detections for {video_name}.")
        return pd.DataFrame()

    # 2. Create pose dataframe
    all_pose_df = pd.DataFrame(pose_records)

    # 3. Calculate posture features
    all_posture_df = calculate_posture_features(
        pose_records
    )

    if all_posture_df.empty:
        print(f"No valid posture features for {video_name}.")
        return pd.DataFrame()

    # 4. Calculate movement features
    movement_df = calculate_movement_features(
        all_pose_df
    )

    # 5. Merge features and apply smoothing
    combined_features_df = build_combined_features(
        all_posture_df,
        movement_df
    )

    print(
        f"Completed feature extraction for {video_name}:",
        combined_features_df.shape
    )

    return combined_features_df


# ============================================================
# PROCESS MULTIPLE VIDEOS
# ============================================================

def process_videos(
    video_files,
    pose_model,
    device=DEVICE,
    track_ids_by_video=None
):

    feature_datasets = []

    for video_name, video_path in video_files.items():

        selected_track_ids = (
            track_ids_by_video.get(video_name)
            if track_ids_by_video is not None
            else None
        )

        video_features = process_video(
            video_name=video_name,
            video_path=video_path,
            pose_model=pose_model,
            device=device,
            track_ids=selected_track_ids
        )

        if not video_features.empty:
            feature_datasets.append(video_features)

    if not feature_datasets:
        raise ValueError(
            "No valid video features were generated."
        )

    all_video_features_df = pd.concat(
        feature_datasets,
        ignore_index=True
    )

    (
        evaluation_features_df,
        consolidated_evaluation_df,
        consolidated_summary_df
    ) = evaluate_fall_detection(all_video_features_df)

    return (
        all_video_features_df,
        evaluation_features_df,
        consolidated_evaluation_df,
        consolidated_summary_df
    )
