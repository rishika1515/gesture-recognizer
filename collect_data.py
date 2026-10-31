import cv2
import csv
import mediapipe as mp
from features import get_features

GESTURES = {"1": "thumbs_up", "2": "peace", "3": "fist", "4": "open_palm"}
counts = {name: 0 for name in GESTURES.values()}

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
cap = cv2.VideoCapture(0)

with open("data.csv", "a", newline="") as f:
    writer = csv.writer(f)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        result = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        hand = result.multi_hand_landmarks[0] if result.multi_hand_landmarks else None

        if hand:
            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if hand and chr(key) in GESTURES:
            name = GESTURES[chr(key)]
            writer.writerow([name] + list(get_features(hand)))
            counts[name] += 1

        cv2.putText(frame, "1=thumbs_up 2=peace 3=fist 4=open_palm q=quit",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(frame, str(counts), (10, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        cv2.imshow("Collect", frame)

cap.release()
cv2.destroyAllWindows()