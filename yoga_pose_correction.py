import cv2
import mediapipe as mp
import numpy as np

# Initialize MediaPipe
mp_pose = mp.solutions.pose
pose = mp_pose.Pose()
mp_drawing = mp.solutions.drawing_utils

# Angle calculation function
def calculate_angle(a, b, c):
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)

    cosine_angle = np.dot(a-b, c-b) / (
        np.linalg.norm(a-b) * np.linalg.norm(c-b) + 1e-6
    )
    angle = np.degrees(np.arccos(np.clip(cosine_angle, -1.0, 1.0)))
    return angle

# Start webcam
cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Convert color
    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(image)
    frame = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    pose_name = "Detecting..."
    feedback = "Stand in position"

    if results.pose_landmarks:
        landmarks = results.pose_landmarks.landmark

        # LEFT SIDE
        l_shoulder = [landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x,
                      landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y]

        l_elbow = [landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].x,
                   landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].y]

        l_wrist = [landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].x,
                   landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].y]

        l_hip = [landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].x,
                 landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].y]

        l_knee = [landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value].x,
                  landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value].y]

        l_ankle = [landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value].x,
                   landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value].y]

        # RIGHT SIDE
        r_shoulder = [landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].x,
                      landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].y]

        r_elbow = [landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].x,
                   landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].y]

        r_wrist = [landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].x,
                   landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].y]

        r_hip = [landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].x,
                 landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].y]

        r_knee = [landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value].x,
                  landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value].y]

        r_ankle = [landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value].x,
                   landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value].y]

        # ANGLES
        left_elbow = calculate_angle(l_shoulder, l_elbow, l_wrist)
        right_elbow = calculate_angle(r_shoulder, r_elbow, r_wrist)

        left_knee = calculate_angle(l_hip, l_knee, l_ankle)
        right_knee = calculate_angle(r_hip, r_knee, r_ankle)

        elbow_angle = (left_elbow + right_elbow) / 2
        knee_angle = (left_knee + right_knee) / 2

        # -------- POSE LOGIC -------- #

        # 1. Tadasana
        if knee_angle > 170 and elbow_angle > 160:
            pose_name = "Tadasana"
            feedback = "Good posture"

        # 2. Warrior Pose
        elif knee_angle < 140:
            pose_name = "Warrior Pose"
            if knee_angle < 90:
                feedback = "Don't bend knee too much"
            elif knee_angle > 130:
                feedback = "Bend your knee more"
            else:
                feedback = "Good Warrior Pose"

        # 3. Chair Pose
        elif 90 < knee_angle < 140:
            pose_name = "Chair Pose"
            feedback = "Sit lower like chair"

        # 4. Tree Pose
        elif (left_knee < 160 and right_knee > 170) or \
             (right_knee < 160 and left_knee > 170):
            pose_name = "Tree Pose"
            feedback = "Balance your body"

        # 5. Hands Up Pose
        elif elbow_angle > 160 and (l_shoulder[1] < l_hip[1]):
            pose_name = "Hands Up Pose"
            feedback = "Stretch your arms fully"

        # 6. Cobra Pose (approx)
        elif l_hip[1] < l_shoulder[1]:
            pose_name = "Cobra Pose"
            feedback = "Lift your chest more"

        else:
            pose_name = "Unknown Pose"
            feedback = "Adjust your posture"

        # Draw skeleton
        mp_drawing.draw_landmarks(
            frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

    # Display
    cv2.putText(frame, f'Pose: {pose_name}', (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

    cv2.putText(frame, f'Feedback: {feedback}', (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    cv2.imshow("Yoga Pose Correction System", frame)

    if cv2.waitKey(10) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()