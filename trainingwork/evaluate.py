import torch
import cv2
import numpy as np
from pathlib import Path
from collections import deque

from dataset_creation.trainingwork.models.lstmModel import RegressionLSTM
from dataset_creation.datamaking.posedetector import PoseDetector
from dataset_creation.trainingwork import config
from dataset_creation.trainingwork.feedback import feedbackFun

# Load Model
model = RegressionLSTM()
model.load_state_dict(
    torch.load(
        r"C:\Users\Zohaib\Desktop\exercise_lstm_regression.pth",
        map_location=config.DEVICE
    )
)
model.to(config.DEVICE)
model.eval()

detector = PoseDetector()


# Video setup

video_path = Path(r"C:\Users\Zohaib\Desktop\datafolder\my_test_video_1\squat\squat_2.mp4")
cap = cv2.VideoCapture(str(video_path))

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter('output_inference.mp4', fourcc, fps, (width, height))

# function for inference
# =========================
def inference():
    window = deque(maxlen=30)
    frame_idx = 0

    prev_features = None  # used to compare prediction with current frame

    with torch.no_grad():
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_resized = cv2.resize(frame, (480, 480))
            curr_features = detector.make_dataformat(frame_resized)

            # Always add current features to sliding window
            window.append(curr_features)

            # If we have a prediction from previous iteration, compare it with actual frame
            if prev_features is not None:
                # Compare last 20 angle features only
                angle_pred = prev_features[-20:]
                angle_actual = curr_features[-20:]

                feedback_result = feedbackFun(angle_pred, angle_actual)

                print(f"Frame {frame_idx}: Feedback = {feedback_result}")

                cv2.putText(frame, f"Feedback: {feedback_result}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            # Now if sliding window has 30 frames → predict next frame (for next iteration)
            if len(window) == 30:
                input_tensor = torch.tensor(list(window), dtype=torch.float32)\
                    .unsqueeze(0).to(config.DEVICE)

                predicted_features = model(input_tensor).squeeze(0).cpu().numpy()

                # store prediction for next iteration feedback
                prev_features = predicted_features
                frame_idx += 1

            out.write(frame)

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print("Inference complete.")


if __name__ == "__main__":
    inference()
