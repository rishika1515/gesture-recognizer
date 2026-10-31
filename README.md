# Real-Time Hand Gesture Recognizer

Recognizes hand gestures (thumbs up, peace, fist, open palm) live from a webcam.

## How it works
1. **MediaPipe Hands** detects 21 landmarks on the hand.
2. Landmarks are normalized (wrist as origin, scaled by hand size) into 42 features, so the result does not depend on hand position or distance from the camera.
3. A **Random Forest** classifier predicts the gesture from those features.

## Dataset
Recorded by me using a webcam: 676 labeled samples.

| Gesture | Samples |
|---|---|
| fist | 153 |
| open_palm | 116 |
| peace | 102 |
| thumbs_up | 305 |

## Results
- Hold-out test accuracy (80/20 split): 100%
- 5-fold cross-validation accuracy: 84.5%
- Live speed: about 24 FPS on a laptop CPU

**Note:** the 100% hold-out score is optimistic. Samples were recorded as consecutive video frames, so near-identical frames end up in both the training and test sets. Cross-validation (84.5%) is the more realistic estimate. Future work: record more varied data (both hands, different lighting and angles), balance the classes, and split train/test by recording session.

![Demo](demo.png)

## Project files
- `features.py` turns landmarks into normalized features
- `collect_data.py` records labeled gesture samples
- `train.py` trains and evaluates the model
- `run_live.py` runs real-time recognition

## How to run
```
pip install -r requirements.txt
python collect_data.py
python train.py
python run_live.py
```
Press `q` to quit any window.

## Tools
Python 3.11, OpenCV, MediaPipe, scikit-learn, NumPy