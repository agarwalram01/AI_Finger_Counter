import cv2
import mediapipe as mp


class HandDetector:

    def __init__(
        self,
        mode=False,
        maxHands=2,
        modelComplexity=1,
        detectionCon=0.75,
        trackCon=0.75
    ):

        self.mode = mode
        self.maxHands = maxHands
        self.modelComplexity = modelComplexity
        self.detectionCon = detectionCon
        self.trackCon = trackCon

        self.mpHands = mp.solutions.hands

        self.hands = self.mpHands.Hands(
            static_image_mode=self.mode,
            max_num_hands=self.maxHands,
            model_complexity=self.modelComplexity,
            min_detection_confidence=self.detectionCon,
            min_tracking_confidence=self.trackCon
        )

        self.mpDraw = mp.solutions.drawing_utils

        self.tipIds = [4, 8, 12, 16, 20]

    # -------------------------------------------------------
    # Detect Hands
    # -------------------------------------------------------

    def findHands(self, img, draw=True):

        imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        self.results = self.hands.process(imgRGB)

        allHands = []

        if self.results.multi_hand_landmarks:

            for handedness, handLms in zip(
                    self.results.multi_handedness,
                    self.results.multi_hand_landmarks):

                lmList = []
                xList = []
                yList = []

                h, w, _ = img.shape

                for lm in handLms.landmark:

                    px = int(lm.x * w)
                    py = int(lm.y * h)

                    lmList.append([px, py])

                    xList.append(px)
                    yList.append(py)

                xmin = min(xList)
                xmax = max(xList)

                ymin = min(yList)
                ymax = max(yList)

                bbox = (xmin, ymin, xmax - xmin, ymax - ymin)

                center = (
                    xmin + (xmax - xmin) // 2,
                    ymin + (ymax - ymin) // 2
                )

                myHand = {

                    "lmList": lmList,

                    "bbox": bbox,

                    "center": center,

                    "type": handedness.classification[0].label
                }

                allHands.append(myHand)

                if draw:

                    self.mpDraw.draw_landmarks(
                        img,
                        handLms,
                        self.mpHands.HAND_CONNECTIONS,
                        self.mpDraw.DrawingSpec(
                            color=(0,255,0),
                            thickness=2,
                            circle_radius=3
                        ),
                        self.mpDraw.DrawingSpec(
                            color=(255,0,255),
                            thickness=2
                        )
                    )

                    cv2.rectangle(
                        img,
                        (xmin-15, ymin-15),
                        (xmax+15, ymax+15),
                        (0,255,0),
                        2
                    )

                    cv2.putText(
                        img,
                        handedness.classification[0].label,
                        (xmin, ymin-25),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0,255,255),
                        2
                    )

        return allHands, img

    # -------------------------------------------------------
    # Finger Counter
    # -------------------------------------------------------

    def fingersUp(self, hand):

        fingers = []

        lm = hand["lmList"]
        handType = hand["type"]

        # --------------------------
        # Thumb
        # --------------------------

        if handType == "Right":

            if lm[4][0] < lm[3][0]:
                fingers.append(1)
            else:
                fingers.append(0)

        else:

            if lm[4][0] > lm[3][0]:
                fingers.append(1)
            else:
                fingers.append(0)

        # --------------------------
        # Index
        # --------------------------

        fingers.append(
            1 if lm[8][1] < lm[6][1] else 0
        )

        # --------------------------
        # Middle
        # --------------------------

        fingers.append(
            1 if lm[12][1] < lm[10][1] else 0
        )

        # --------------------------
        # Ring
        # --------------------------

        fingers.append(
            1 if lm[16][1] < lm[14][1] else 0
        )

        # --------------------------
        # Pinky
        # --------------------------

        fingers.append(
            1 if lm[20][1] < lm[18][1] else 0
        )

        return fingers

    # -------------------------------------------------------
    # Count Fingers
    # -------------------------------------------------------

    def countFingers(self, hand):

        return sum(self.fingersUp(hand))