# Blink detection with MediaPipe

[The Python demo](deepfake_liveness_detector.py) tracks facial landmarks in a webcam feed and uses changes in the eye aspect ratio to count blinks. The video window shows the current status.

A blink alone cannot establish that a person is present. Recorded or generated faces can blink too. Treat the status as a demonstration of the heuristic and avoid using it for authentication.

## Run locally

Use Python 3.11 with a webcam and a desktop display. The script uses the legacy MediaPipe Solutions API.

```bash
python -m pip install "mediapipe==0.10.21"
python deepfake_liveness_detector.py
```

Allow camera access when prompted. Look toward the camera and blink, then press **Q** in the video window to quit.
