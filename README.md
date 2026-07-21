# Hand Gesture Detection Project

Two ways to run hand-gesture detection: a desktop Python app and a browser-based web app.

## 1. advanced_hand_detection.py (Desktop / OpenCV)

Requirements (already matches your working install order):
    pip install mediapipe==0.10.21 numpy==1.26.4 protobuf==4.25.8 opencv-contrib-python==4.11.0.86 --no-cache-dir

Run:
    python advanced_hand_detection.py

Controls:
    Q - quit
    S - save a manual screenshot (saved to ./screenshots)
    L - toggle landmark CSV logging (saved to ./logs)

Features: left/right hand labeling, per-hand finger counting, named gesture
recognition (Fist, Open Palm, Peace, Thumbs Up), pinch-distance measurement,
FPS counter, and gesture-triggered screenshot capture.

## 2. hand_scanner.html (Browser / MediaPipe JS)

No install needed. Just open the file in Chrome or Edge:
    double-click hand_scanner.html

If your browser blocks camera access for a local file, serve it instead:
    python -m http.server 8000
    then open http://localhost:8000/hand_scanner.html

Note: this page loads the MediaPipe model from a CDN (cdn.jsdelivr.net) the
first time it runs, so it needs a brief internet connection. After that, all
video processing happens locally in your browser -- nothing is uploaded.

Features: same gesture set as the Python version, illustrated "field guide"
themed UI, live hand-pose icons drawn from the actual finger data, screenshot
capture ("Capture Plate"), and CSV landmark export ("Export Field Notes") in
the same column format as the Python script's log, so data from both can be
combined for training a custom gesture classifier later.

## Suggested next steps
- Virtual mouse control (map index fingertip to cursor position)
- Volume control via pinch distance (pycaw, Windows)
- Train a custom KNN/SVM classifier on the logged landmark CSVs for gestures
  beyond the built-in set
