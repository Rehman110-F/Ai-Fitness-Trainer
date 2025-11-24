import numpy as np

def feedbackFun(pred_angles, user_angles, threshold=30):

    feedbackList = [
        "Fix your left shoulder", "Fix your right shoulder",
        "Fix your left elbow", "Fix your right elbow",
        "Fix your left hip", "Fix your right hip",
        "Fix your left knee", "Fix your right knee",
        "Fix your left ankle", "Fix your right ankle",

        "Adjust your left shoulder", "Adjust your right shoulder",
        "Adjust your left elbow", "Adjust your right elbow",
        "Adjust your left hip", "Adjust your right hip",
        "Adjust your left knee", "Adjust your right knee",
        "Adjust your left ankle", "Adjust your right ankle"
    ]

    if len(pred_angles) != len(user_angles):
        return "Angle length mismatched."

    difference = np.abs(pred_angles - user_angles)
    feedback_results = []

    for i in range(len(difference)):
        if difference[i] > threshold:
            feedback_results.append(feedbackList[i])

    if len(feedback_results) == 0:
        return "Good posture! Keep it up!"

    return feedback_results[0]
