"""
Advanced Hand Detection & Gesture Recognition
-----------------------------------------------
Builds on basic MediaPipe hand-detection with:
  - Left/Right hand labeling
  - Per-hand finger counting (0-5)
  - Named gesture recognition (Fist, Open Palm, Peace, Thumbs Up, OK)
  - Pinch distance measurement (thumb tip <-> index tip)
  - FPS counter
  - Gesture-triggered screenshot capture (Thumbs Up, with cooldown)
  - Optional landmark CSV logging (press 'L' to toggle) - useful if you
    later want to train your own gesture classifier (KNN/SVM) on the data.

Controls:
  Q - Quit
  L - Toggle landmark CSV logging on/off
  S - Manually save a screenshot
"""

import cv2
import mediapipe as mp
import time
import math
import os
import csv
from datetime import datetime
from google.protobuf.json_format import MessageToDict

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------
mpHands = mp.solutions.hands
mpDraw = mp.solutions.drawing_utils
mpDrawStyles = mp.solutions.drawing_styles

hands = mpHands.Hands(
    static_image_mode=False,
    model_complexity=1,
    min_detection_confidence=0.75,
    min_tracking_confidence=0.75,
    max_num_hands=2,
)

# Landmark indices for fingertips and their corresponding lower joints
TIP_IDS = [4, 8, 12, 16, 20]        # thumb, index, middle, ring, pinky tips
PIP_IDS = [3, 6, 10, 14, 18]        # joints just below each tip

# Output folders
SCREENSHOT_DIR = "screenshots"
LOG_DIR = "logs"
os.makedirs(SCREENSHOT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------
def count_fingers(hand_landmarks, label):
    """Return number of extended fingers (0-5) for one hand."""
    lm = hand_landmarks.landmark
    fingers = []

    # Thumb: compare x-coordinates (direction differs for left/right hand)
    if label == "Right":
        fingers.append(1 if lm[TIP_IDS[0]].x < lm[PIP_IDS[0]].x else 0)
    else:  # Left hand
        fingers.append(1 if lm[TIP_IDS[0]].x > lm[PIP_IDS[0]].x else 0)

    # Other 4 fingers: compare y-coordinates (tip above joint = extended)
    for i in range(1, 5):
        fingers.append(1 if lm[TIP_IDS[i]].y < lm[PIP_IDS[i]].y else 0)

    return fingers  # list of 5 (0/1), sum() gives total count


def classify_gesture(fingers):
    """Map a finger pattern [thumb, index, middle, ring, pinky] to a named gesture."""
    total = sum(fingers)

    if fingers == [0, 0, 0, 0, 0]:
        return "Fist"
    if fingers == [1, 1, 1, 1, 1]:
        return "Open Palm"
    if fingers == [0, 1, 1, 0, 0]:
        return "Peace"
    if fingers == [1, 0, 0, 0, 0]:
        return "Thumbs Up"
    if total == 5:
        return "Open Palm"
    return f"{total} Fingers"


def pinch_distance(hand_landmarks, img_w, img_h):
    """Euclidean distance (in pixels) between thumb tip and index tip."""
    lm = hand_landmarks.landmark
    x1, y1 = lm[4].x * img_w, lm[4].y * img_h
    x2, y2 = lm[8].x * img_w, lm[8].y * img_h
    return math.hypot(x2 - x1, y2 - y1), (int(x1), int(y1)), (int(x2), int(y2))


def save_screenshot(img, tag="manual"):
    filename = os.path.join(
        SCREENSHOT_DIR, f"{tag}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
    )
    cv2.imwrite(filename, img)
    print(f"[Saved] {filename}")


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------
def main():
    cap = cv2.VideoCapture(0)

    prev_time = 0
    logging_enabled = False
    csv_writer = None
    csv_file = None

    # Cooldown so a held Thumbs Up doesn't spam screenshots
    last_gesture_shot_time = 0
    GESTURE_SHOT_COOLDOWN = 3  # seconds

    if not cap.isOpened():
        print("Error: Could not access webcam.")
        return

    while True:
        success, img = cap.read()
        if not success:
            break

        img = cv2.flip(img, 1)
        img_h, img_w, _ = img.shape
        imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = hands.process(imgRGB)

        if results.multi_hand_landmarks and results.multi_handedness:
            for hand_landmarks, handedness in zip(
                results.multi_hand_landmarks, results.multi_handedness
            ):
                label = MessageToDict(handedness)["classification"][0]["label"]
                score = MessageToDict(handedness)["classification"][0]["score"]

                # Draw skeleton - different color per hand
                color = (0, 255, 0) if label == "Right" else (255, 0, 255)
                mpDraw.draw_landmarks(
                    img,
                    hand_landmarks,
                    mpHands.HAND_CONNECTIONS,
                    mpDraw.DrawingSpec(color=color, thickness=2, circle_radius=3),
                    mpDraw.DrawingSpec(color=(255, 255, 255), thickness=2),
                )

                # Finger count + gesture
                fingers = count_fingers(hand_landmarks, label)
                gesture = classify_gesture(fingers)

                # Position label near the wrist
                wrist_x = int(hand_landmarks.landmark[0].x * img_w)
                wrist_y = int(hand_landmarks.landmark[0].y * img_h)
                text = f"{label} ({score:.2f}) - {gesture}"
                cv2.putText(
                    img, text, (wrist_x - 50, wrist_y + 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2,
                )

                # Pinch distance
                dist, p1, p2 = pinch_distance(hand_landmarks, img_w, img_h)
                cv2.line(img, p1, p2, (0, 200, 255), 2)
                cv2.circle(img, p1, 6, (0, 200, 255), cv2.FILLED)
                cv2.circle(img, p2, 6, (0, 200, 255), cv2.FILLED)
                cv2.putText(
                    img, f"Pinch: {int(dist)}px", (wrist_x - 50, wrist_y + 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1,
                )

                # Gesture-triggered screenshot (Thumbs Up), with cooldown
                if gesture == "Thumbs Up":
                    now = time.time()
                    if now - last_gesture_shot_time > GESTURE_SHOT_COOLDOWN:
                        save_screenshot(img, tag="thumbsup")
                        last_gesture_shot_time = now

                # Optional CSV logging of raw landmarks (for training your own model)
                if logging_enabled and csv_writer:
                    row = [time.time(), label, gesture]
                    for point in hand_landmarks.landmark:
                        row.extend([point.x, point.y, point.z])
                    csv_writer.writerow(row)

            # "Both Hands" banner if two hands detected
            if len(results.multi_hand_landmarks) == 2:
                cv2.putText(
                    img, "Both Hands Detected", (150, 30),
                    cv2.FONT_HERSHEY_COMPLEX, 0.8, (0, 255, 0), 2,
                )

        # FPS counter
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time) if prev_time else 0
        prev_time = curr_time
        cv2.putText(
            img, f"FPS: {int(fps)}", (img_w - 120, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2,
        )

        # Logging status indicator
        if logging_enabled:
            cv2.putText(
                img, "REC (logging landmarks)", (10, img_h - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2,
            )

        cv2.imshow("Advanced Hand Detection", img)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            save_screenshot(img, tag="manual")
        elif key == ord('l'):
            logging_enabled = not logging_enabled
            if logging_enabled:
                log_path = os.path.join(
                    LOG_DIR, f"landmarks_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
                )
                csv_file = open(log_path, "w", newline="")
                csv_writer = csv.writer(csv_file)
                header = ["timestamp", "hand", "gesture"]
                for i in range(21):
                    header.extend([f"x{i}", f"y{i}", f"z{i}"])
                csv_writer.writerow(header)
                print(f"[Logging started] {log_path}")
            else:
                if csv_file:
                    csv_file.close()
                    csv_file = None
                    csv_writer = None
                print("[Logging stopped]")

    if csv_file:
        csv_file.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
