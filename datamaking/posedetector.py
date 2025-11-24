import mediapipe as mp
import cv2
from dataset_creation.datamaking.utils import angleFind, normalize_z

class PoseDetector:
    def __init__(self):
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=True,
            model_complexity=2,
            smooth_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

    def detect_pose(self, frame):
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.pose.process(img_rgb)
        return results.pose_landmarks

    def make_dataformat(self, frame):

        landmarks = self.detect_pose(frame)
        feature_list = []

        # total features = 33 landmarks * 3 coords + 20 angles
        FEATURE_SIZE = 33*3 + 20

        if not landmarks:
            return [0] * FEATURE_SIZE

        # Shoulders for Z-normalization
        ls = landmarks.landmark[11]
        rs = landmarks.landmark[12]

        # 1) Landmark coordinates (with normalized Z)
        for lm in landmarks.landmark:
            nz = normalize_z(lm.z, ls, rs)
            feature_list.extend([lm.x, lm.y, nz])

        # 2) Joint angles (APPEND, not extend)
        # Shoulder–angles
        feature_list.append(angleFind(landmarks.landmark[13], landmarks.landmark[11], landmarks.landmark[23]))
        feature_list.append(angleFind(landmarks.landmark[14], landmarks.landmark[12], landmarks.landmark[24]))

        # Elbow angles
        feature_list.append(angleFind(landmarks.landmark[11], landmarks.landmark[13], landmarks.landmark[15]))
        feature_list.append(angleFind(landmarks.landmark[12], landmarks.landmark[14], landmarks.landmark[16]))

        # Hip angles
        feature_list.append(angleFind(landmarks.landmark[11], landmarks.landmark[23], landmarks.landmark[25]))
        feature_list.append(angleFind(landmarks.landmark[12], landmarks.landmark[24], landmarks.landmark[26]))

        # Knee angles
        feature_list.append(angleFind(landmarks.landmark[23], landmarks.landmark[25], landmarks.landmark[27]))
        feature_list.append(angleFind(landmarks.landmark[24], landmarks.landmark[26], landmarks.landmark[28]))

        # Ankle angles
        feature_list.append(angleFind(landmarks.landmark[25], landmarks.landmark[27], landmarks.landmark[31]))
        feature_list.append(angleFind(landmarks.landmark[26], landmarks.landmark[28], landmarks.landmark[32]))

        # 3) Ground angles using 2D vertical vector
        vertical = type('', (), {})()
        vertical.x = 0
        vertical.y = -1   # straight up

        # shoulder-ground angles
        feature_list.append(angleFind(landmarks.landmark[13], landmarks.landmark[11], vertical))
        feature_list.append(angleFind(landmarks.landmark[14], landmarks.landmark[12], vertical))

        # elbow-ground
        feature_list.append(angleFind(landmarks.landmark[15], landmarks.landmark[13], vertical))
        feature_list.append(angleFind(landmarks.landmark[16], landmarks.landmark[14], vertical))

        # hip-ground
        feature_list.append(angleFind(landmarks.landmark[25], landmarks.landmark[23], vertical))
        feature_list.append(angleFind(landmarks.landmark[26], landmarks.landmark[24], vertical))

        # knee-ground
        feature_list.append(angleFind(landmarks.landmark[27], landmarks.landmark[25], vertical))
        feature_list.append(angleFind(landmarks.landmark[28], landmarks.landmark[26], vertical))

        # ankle-ground
        feature_list.append(angleFind(landmarks.landmark[31], landmarks.landmark[27], vertical))
        feature_list.append(angleFind(landmarks.landmark[32], landmarks.landmark[28], vertical))

        # final check (safety)
        if len(feature_list) != FEATURE_SIZE:
            print("WARNING: feature size mismatch:", len(feature_list))
            return [0] * FEATURE_SIZE

        return feature_list
