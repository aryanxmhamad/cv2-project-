import cv2
import numpy as np
import mediapipe as mp

# ------------------------
# Initialize MediaPipe
# ------------------------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7
)
mp_draw = mp.solutions.drawing_utils

# ------------------------
# Webcam
# ------------------------
cap = cv2.VideoCapture(0)

canvas = None

# Colors
colors = {
    "Blue": (255, 0, 0),
    "Green": (0, 255, 0),
    "Red": (0, 0, 255),
    "Eraser": (0, 0, 0)
}

color = colors["Blue"]

brush_thickness = 5
eraser_thickness = 30

xp, yp = 0, 0


# ------------------------
# Detect fingers
# ------------------------
def fingers_up(hand_landmarks):
    lm = hand_landmarks.landmark

    fingers = []

    # Index finger
    fingers.append(lm[8].y < lm[6].y)

    # Middle finger
    fingers.append(lm[12].y < lm[10].y)

    return fingers


# ------------------------
# Main Loop
# ------------------------
while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame = cv2.flip(frame, 1)

    if canvas is None:
        canvas = np.zeros_like(frame)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    result = hands.process(rgb)

    # Top menu
    cv2.rectangle(frame, (0, 0), (640, 80), (40, 40, 40), -1)

    cv2.putText(frame, "Blue", (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

    cv2.putText(frame, "Green", (130, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.putText(frame, "Red", (260, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    cv2.putText(frame, "Erase", (380, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    if result.multi_hand_landmarks:

        hand = result.multi_hand_landmarks[0]

        mp_draw.draw_landmarks(
            frame,
            hand,
            mp_hands.HAND_CONNECTIONS
        )

        lm = hand.landmark

        h, w, c = frame.shape

        x = int(lm[8].x * w)
        y = int(lm[8].y * h)

        fingers = fingers_up(hand)

        # Selection Mode
        if fingers[0] and fingers[1]:

            xp, yp = 0, 0

            if y < 80:

                if x < 100:
                    color = colors["Blue"]

                elif x < 220:
                    color = colors["Green"]

                elif x < 340:
                    color = colors["Red"]

                elif x < 500:
                    color = colors["Eraser"]

            cv2.circle(frame, (x, y), 15, color, -1)

        # Drawing Mode
        elif fingers[0]:

            cv2.circle(frame, (x, y), 10, color, -1)

            if xp == 0 and yp == 0:
                xp, yp = x, y

            thickness = eraser_thickness if color == colors["Eraser"] else brush_thickness

            cv2.line(canvas, (xp, yp), (x, y), color, thickness)

            xp, yp = x, y

        else:
            xp, yp = 0, 0

    # Merge canvas with webcam
    gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)

    _, inv = cv2.threshold(gray, 20, 255, cv2.THRESH_BINARY_INV)

    inv = cv2.cvtColor(inv, cv2.COLOR_GRAY2BGR)

    frame = cv2.bitwise_and(frame, inv)

    frame = cv2.bitwise_or(frame, canvas)

    cv2.imshow("Virtual Paint", frame)

    key = cv2.waitKey(1)

    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()