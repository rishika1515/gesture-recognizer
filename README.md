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

## Model Performance and Evaluation

The gesture recognition model uses a Random Forest classifier with 200 estimators to classify four hand gestures: thumbs up, peace, fist, and open palm.

### Dataset

- Total samples: 676
- Number of gesture classes: 4
- Features per sample: 42 normalized hand landmark coordinates extracted using MediaPipe.
- Data was collected using a webcam in a single recording session.

### Evaluation Results

| Metric | Result |
|---|---:|
| Train-test split accuracy | 100% |
| 5-fold cross-validation accuracy | 84.46% |

The model achieved 100% accuracy on the random test split. However, the 5-fold cross-validation accuracy was approximately 84.46%.

Since the dataset was collected in a single session, consecutive frames may contain highly similar hand positions. Random splitting can therefore result in data leakage and overly optimistic test performance.

The results should be considered preliminary rather than evidence of generalization to completely new recording sessions.

### Future Improvements

- Collect gesture samples across multiple recording sessions.
- Balance the number of samples across gesture classes.
- Evaluate performance on independently collected data.
- Improve robustness under different lighting conditions, hand orientations, and camera distances.