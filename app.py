import cv2
import json
import os
from datetime import datetime
import numpy as np
import mediapipe as mp
from flask import Flask, render_template, Response, jsonify

app = Flask(__name__)

# Path to the JSON file where records will be stored
WORKOUT_FILE = 'workout_records.json'

# Check if the file exists, if not, create it
if not os.path.exists(WORKOUT_FILE):
    with open(WORKOUT_FILE, 'w') as file:
        json.dump([], file)  # Initialize the file with an empty list

# Initialize MediaPipe Pose and Drawing Utilities
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

cap = None  # Webcam capture will be initialized when requested

# Constants
CALORIES_PER_REP = 0.05  # Estimated calories burned per repetition

# Function to calculate angle between shoulder, elbow, and wrist
def calculate_angle(a, b, c):
    a = np.array(a)  # First
    b = np.array(b)  # Second
    c = np.array(c)  # End

    radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(a[1] - b[1], a[0] - b[0])
    angle = np.abs(radians * 180.0 / np.pi)

    if angle > 180.0:
        angle = 360 - angle
    return angle

# Function to save a new workout record to the file
def save_workout_record(reps, calories_burned):
    record = {
        "timestamp": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        "reps": reps,
        "calories_burned": calories_burned
    }

    # Read existing data from the file
    with open(WORKOUT_FILE, 'r') as file:
        records = json.load(file)

    # Append the new record
    records.append(record)

    # Write the updated data back to the file
    with open(WORKOUT_FILE, 'w') as file:
        json.dump(records, file, indent=4)

# Video feed for streaming the webcam feed
def gen_frames():
    global cap
    with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
        count = 0
        stage = None
        calories_burned = 0.0
        last_time = datetime.now()  # Track last time the count was updated
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image.flags.writeable = False
            results = pose.process(image)

            image.flags.writeable = True
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

            try:
                landmarks = results.pose_landmarks.landmark

                # Left arm landmarks
                left_shoulder = [landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x,
                                 landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y]
                left_elbow = [landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].x,
                              landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].y]
                left_wrist = [landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].x,
                              landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].y]

                # Right arm landmarks
                right_shoulder = [landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].x,
                                  landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].y]
                right_elbow = [landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].x,
                               landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].y]
                right_wrist = [landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].x,
                               landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].y]

                # Calculate angle for left and right arms
                left_angle = calculate_angle(left_shoulder, left_elbow, left_wrist)
                right_angle = calculate_angle(right_shoulder, right_elbow, right_wrist)

                frame_width, frame_height = frame.shape[1], frame.shape[0]

                # Display angles and track reps for both arms
                cv2.putText(image, f"Left Angle: {int(left_angle)}", 
                            tuple(np.multiply(left_elbow, [frame_width, frame_height]).astype(int)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)
                
                cv2.putText(image, f"Right Angle: {int(right_angle)}", 
                            tuple(np.multiply(right_elbow, [frame_width, frame_height]).astype(int)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)

                # Track reps for left arm
                if left_angle > 160:
                    stage = "down"
                if left_angle < 35 and stage == 'down':
                    stage = "up"
                    count += 1
                    calories_burned = count * CALORIES_PER_REP
                    last_time = datetime.now()  # Reset the timer when count increases

                # Check if the count hasn't increased for 5 seconds
                if (datetime.now() - last_time).total_seconds() > 5:
                    # Display the "Keep Exercising" message
                    cv2.putText(image, "Keep Exercising", (frame_width // 2 - 100, frame_height // 2),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2, cv2.LINE_AA)

            except Exception as e:
                print(e)

            # Draw Reps count in a box
            cv2.rectangle(image, (0, 0), (255, 73), (245, 117, 16), -1)
            cv2.putText(image, 'REPS', (15, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
            cv2.putText(image, str(count), (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 2, cv2.LINE_AA)

            # Draw Calories burned in a blue box
            cv2.rectangle(image, (0, 80), (255, 140), (33, 150, 243), -1)
            cv2.putText(image, 'Calories Burned', (15, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(image, f"{calories_burned:.2f} cal", (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)

            # Draw Pose landmarks
            mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS,
                                      mp_drawing.DrawingSpec(color=(245, 117, 66), thickness=2, circle_radius=2),
                                      mp_drawing.DrawingSpec(color=(245, 66, 230), thickness=2, circle_radius=2))

            ret, buffer = cv2.imencode('.jpg', image)
            frame = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n\r\n')

# Routes
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/timer')
def timer():
    return render_template('timer.html')

@app.route('/record')
def record():
    # Read the saved workout records from the file
    with open(WORKOUT_FILE, 'r') as file:
        records = json.load(file)
    return render_template('record.html', records=records)

@app.route('/start_camera')
def start_camera():
    global cap
    if cap is None:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            return jsonify({"error": "Unable to access camera"}), 400
        return jsonify({"message": "Camera started"}), 200
    return jsonify({"message": "Camera is already running"}), 200

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/stop_camera')
def stop_camera():
    global cap
    if cap is not None:
        cap.release()
        cap = None
    return jsonify({"message": "Camera stopped"}), 200

@app.route('/workout_record')
def workout_record():
    # Read the saved workout records from the file
    with open(WORKOUT_FILE, 'r') as file:
        records = json.load(file)
    return jsonify(records)

if __name__ == '__main__':
    app.run(debug=True)
