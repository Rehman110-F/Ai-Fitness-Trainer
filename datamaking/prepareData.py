import numpy as np
import cv2
from pathlib import Path
from dataset_creation.datamaking.posedetector import PoseDetector

detector = PoseDetector()


ROOT_DIR = Path(r"C:\Users\Zohaib\Desktop\datafolder\exercisedataset")   # main folder with subfolders (JumpingJacks/, Squats/, etc.)
OUTPUT_ROOT = Path(r"C:\Users\Zohaib\Desktop\datafolder\exercisedataset_npy")   # output folder
TARGET_FRAMES = 150          # fixed frame length for ML
FEATURE_SIZE = 33*3 + 20     # 33 landmarks × 3 + 20 angle features
# ----------------------

OUTPUT_ROOT.mkdir(exist_ok=True)
file_counter = 1  # start numbering for this exercise folder
print("\n========== DATASET EXTRACTION STARTED ==========\n")

for exercise_dir in ROOT_DIR.iterdir():

    if not exercise_dir.is_dir():
        continue

    exercise_name = exercise_dir.name
    print(f"\n Processing Exercise Folder: {exercise_name}")

    exercise_output = OUTPUT_ROOT / exercise_name
    exercise_output.mkdir(exist_ok=True)

    # Process each video inside this exercise folder
    for video_path in exercise_dir.glob("*.mp4"):

        print(f"\n    Video: {video_path.name}")

        cap = cv2.VideoCapture(str(video_path))
        data = []

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # Optional: Resize for better consistency
            frame = cv2.resize(frame, (480, 480))

            features = detector.make_dataformat(frame)

            if features is None:
                print("      No pose detected → skipping frame")
                continue

            # Validate feature length
            if len(features) != FEATURE_SIZE:
                print(f"      Feature length mismatch ({len(features)}), skipping frame")
                continue

            data.append(features)

        cap.release()

        # Convert to NumPy
        data = np.array(data, dtype=np.float32)
        num_frames = data.shape[0]

        print(f"    Raw Frames Collected: {num_frames}")

       

        if num_frames >= TARGET_FRAMES:
            # Trim to exact number
            data = data[:TARGET_FRAMES]
            print(f"    Trimmed to {TARGET_FRAMES} frames")

        else:
            # Pad missing frames with zeros
            padding = np.zeros((TARGET_FRAMES - num_frames, FEATURE_SIZE), dtype=np.float32)
            data = np.vstack([data, padding])
            print(f"    Padded to {TARGET_FRAMES} frames (added {TARGET_FRAMES - num_frames})")

        
        output_path = exercise_output / f"{file_counter}.npy"
        np.save(output_path, data)
        file_counter += 1  # increment for next video

        print(f"    Saved: {output_path}   Final Shape: {data.shape}")

print("\n========== DATASET EXTRACTION COMPLETED SUCCESSFULLY ==========\n")
