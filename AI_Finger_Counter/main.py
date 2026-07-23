import cv2
import time
from hand_tracking import HandDetector


# -----------------------------
# Webcam
# -----------------------------
cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# Optional FPS request
cap.set(cv2.CAP_PROP_FPS, 60)

detector = HandDetector(
    detectionCon=0.75,
    trackCon=0.75,
    maxHands=2
)

pTime = 0

while True:

    success, img = cap.read()

    if not success:
        break

    img = cv2.flip(img, 1)

    hands, img = detector.findHands(img)

    totalFingers = 0

    leftCount = 0
    rightCount = 0

    # ------------------------------------
    # Detect Every Hand
    # ------------------------------------

    if hands:

        for hand in hands:

            fingers = detector.fingersUp(hand)

            count = fingers.count(1)

            totalFingers += count

            x, y = hand["center"]

            handType = hand["type"]

            if handType == "Left":
                leftCount = count
                color = (255, 100, 0)

            else:
                rightCount = count
                color = (0, 200, 255)

            cv2.circle(
                img,
                (x, y),
                8,
                color,
                cv2.FILLED
            )

            cv2.putText(
                img,
                f"{handType}: {count}",
                (x - 50, y - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                2
            )

    # ------------------------------------
    # FPS
    # ------------------------------------

    cTime = time.time()

    fps = 1 / (cTime - pTime)

    pTime = cTime

    # ------------------------------------
    # UI Panel
    # ------------------------------------

    cv2.rectangle(img, (0, 0), (330, 170), (30, 30, 30), -1)

    cv2.putText(
        img,
        f"FPS : {int(fps)}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.putText(
        img,
        f"Left Hand : {leftCount}",
        (20, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 150, 0),
        2
    )

    cv2.putText(
        img,
        f"Right Hand : {rightCount}",
        (20, 115),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2
    )

    cv2.putText(
        img,
        f"Total Fingers : {totalFingers}",
        (20, 155),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    cv2.imshow("AI Finger Counter", img)

    key = cv2.waitKey(1)

    if key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()