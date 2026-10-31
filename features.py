import numpy as np

def get_features(hand_landmarks):
    pts = np.array([[p.x, p.y] for p in hand_landmarks.landmark])
    pts = pts - pts[0]              # make the wrist the origin
    scale = np.max(np.abs(pts))     # make hand size irrelevant
    if scale == 0:
        scale = 1
    pts = pts / scale
    return pts.flatten()            # 42 numbers describing the hand shape