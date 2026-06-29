# =============================================================================
# detector.py  —  Step 7: All Hand Gestures added
# =============================================================================
# New this step:
#   • detect_victory()    ✌️
#   • detect_ok()         👌
#   • detect_fist()       👊
#   • detect_pointing()   👉
#   • detect_namaste()    🙏
#   • detect_thumbs_up()  👍
# Everything else identical to Step 6.
# =============================================================================

import cv2
import math
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python.vision import (
    FaceLandmarker, FaceLandmarkerOptions,
    HandLandmarker, HandLandmarkerOptions,
    RunningMode
)

# ── Face mesh drawing constants ───────────────────────────────────────────────
LEFT_EYE   = [33, 7, 163, 144, 145, 153, 154, 155, 133, 33]
RIGHT_EYE  = [263, 249, 390, 373, 374, 380, 381, 382, 362, 263]
LEFT_BROW  = [46, 53, 52, 65, 55]
RIGHT_BROW = [276, 283, 282, 295, 285]
LIPS_OUTER = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 308,
              324, 318, 402, 317, 14, 87, 178, 88, 95, 61]
NOSE       = [168, 6, 197, 195, 5, 4, 1, 19, 94, 2]
FACE_OVAL  = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361,
              288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149,
              150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103,
              67, 109, 10]

# ── Hand skeleton constants ───────────────────────────────────────────────────
HAND_CONNECTIONS = [
    [0, 1, 2, 3, 4],
    [0, 5, 6, 7, 8],
    [0, 9, 10, 11, 12],
    [0, 13, 14, 15, 16],
    [0, 17, 18, 19, 20],
    [5, 9, 13, 17],
]
FINGERTIPS = [4, 8, 12, 16, 20]
KNUCKLES   = [2, 5, 9, 13, 17]

# ── Detection thresholds ──────────────────────────────────────────────────────
SMILE_THRESHOLD      = 0.02
MOUTH_OPEN_THRESHOLD = 0.04
EAR_CLOSED           = 0.15
EAR_OPEN             = 0.20
OK_CIRCLE_RATIO      = 0.35   # thumb-index dist / hand_size < this → OK circle
NAMASTE_DIST_RATIO   = 0.60   # wrist-to-wrist dist / frame_width < this → hands together

# ── EAR landmark indices ──────────────────────────────────────────────────────
LEFT_EYE_EAR  = dict(p1=33,  p2=160, p3=158, p4=133, p5=153, p6=144)
RIGHT_EYE_EAR = dict(p1=263, p2=387, p3=385, p4=362, p5=380, p6=373)


class GestureDetector:

    def __init__(self,
                 face_model="face_landmarker.task",
                 hand_model="hand_landmarker.task"):
        self._init_face(face_model)
        self._init_hands(hand_model)

    # ── Initialisation ────────────────────────────────────────────────────────

    def _init_face(self, model_path):
        base = mp_python.BaseOptions(model_asset_path=model_path)
        opts = FaceLandmarkerOptions(
            base_options=base,
            running_mode=RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=0.7,
            min_face_presence_confidence=0.7,
            min_tracking_confidence=0.5,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False
        )
        self.face_landmarker = FaceLandmarker.create_from_options(opts)
        print(f"[GestureDetector] FaceLandmarker loaded: '{model_path}'")

    def _init_hands(self, model_path):
        base = mp_python.BaseOptions(model_asset_path=model_path)
        opts = HandLandmarkerOptions(
            base_options=base,
            running_mode=RunningMode.IMAGE,
            num_hands=2,
            min_hand_detection_confidence=0.7,
            min_hand_presence_confidence=0.7,
            min_tracking_confidence=0.5
        )
        self.hand_landmarker = HandLandmarker.create_from_options(opts)
        print(f"[GestureDetector] HandLandmarker loaded: '{model_path}'")

    # ── Core processing ───────────────────────────────────────────────────────

    def process_frame(self, frame):
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        face_result = self.face_landmarker.detect(mp_image)
        face_landmarks = []
        if face_result.face_landmarks:
            for lm in face_result.face_landmarks[0]:
                face_landmarks.append((int(lm.x * w), int(lm.y * h)))

        hand_result = self.hand_landmarker.detect(mp_image)
        hand_landmarks = []
        hand_labels    = []
        if hand_result.hand_landmarks:
            for i, hand in enumerate(hand_result.hand_landmarks):
                pts = [(int(lm.x * w), int(lm.y * h)) for lm in hand]
                hand_landmarks.append(pts)
                label = hand_result.handedness[i][0].category_name
                hand_labels.append(label)

        return face_landmarks, hand_landmarks, hand_labels

    # =========================================================================
    # FACE EXPRESSION DETECTORS
    # =========================================================================

    def detect_smile(self, face_lm):
        if not face_lm:
            return False
        mouth_width = math.dist(face_lm[61], face_lm[308])
        if mouth_width == 0:
            return False
        corner_y  = (face_lm[61][1]  + face_lm[308][1]) / 2.0
        lip_mid_y = (face_lm[13][1]  + face_lm[14][1])  / 2.0
        return (lip_mid_y - corner_y) / mouth_width > SMILE_THRESHOLD

    def detect_mouth_open(self, face_lm):
        if not face_lm:
            return False
        face_height = math.dist(face_lm[10], face_lm[152])
        if face_height == 0:
            return False
        return math.dist(face_lm[13], face_lm[14]) / face_height > MOUTH_OPEN_THRESHOLD

    def _compute_ear(self, face_lm, p1, p2, p3, p4, p5, p6):
        """Eye Aspect Ratio = (‖P2−P6‖ + ‖P3−P5‖) / (2×‖P1−P4‖)"""
        vert_A = math.dist(face_lm[p2], face_lm[p6])
        vert_B = math.dist(face_lm[p3], face_lm[p5])
        horiz  = math.dist(face_lm[p1], face_lm[p4])
        if horiz == 0:
            return 0.3
        return (vert_A + vert_B) / (2.0 * horiz)

    def detect_wink(self, face_lm):
        if not face_lm:
            return None
        l = self._compute_ear(face_lm, **LEFT_EYE_EAR)
        r = self._compute_ear(face_lm, **RIGHT_EYE_EAR)
        if l < EAR_CLOSED and r > EAR_OPEN:
            return "left"
        if r < EAR_CLOSED and l > EAR_OPEN:
            return "right"
        return None

    # =========================================================================
    # HAND GESTURE DETECTORS
    # =========================================================================

    def is_finger_extended(self, hand_lm, finger_idx):
        """
        True if fingertip is above its PIP (middle) joint.
        Uses y-coordinate: smaller y = higher on screen = extended.
        finger_idx: 0=Thumb 1=Index 2=Middle 3=Ring 4=Pinky
        """
        tip_indices = [4,  8, 12, 16, 20]
        pip_indices = [3,  6, 10, 14, 18]
        tip = hand_lm[tip_indices[finger_idx]]
        pip = hand_lm[pip_indices[finger_idx]]
        return tip[1] < pip[1]   # tip higher on screen than pip → extended

    def get_extended_fingers(self, hand_lm):
        """Returns [Thumb, Index, Middle, Ring, Pinky] as True/False."""
        return [self.is_finger_extended(hand_lm, i) for i in range(5)]

    def _hand_size(self, hand_lm):
        """
        Reference distance: wrist (lm0) to middle finger knuckle (lm9).
        Used to normalise all distance-based hand gesture checks so they
        work regardless of how close the hand is to the camera.
        """
        return math.dist(hand_lm[0], hand_lm[9])

    def detect_victory(self, hand_lm):
        """
        Victory / Peace ✌️
        Pattern: Index + Middle extended, Thumb + Ring + Pinky curled.

        Why check thumb curled?
          Without it, an open hand (all up) would also match because
          index and middle would both be True.
        """
        f = self.get_extended_fingers(hand_lm)
        # f[0]=Thumb f[1]=Index f[2]=Middle f[3]=Ring f[4]=Pinky
        return (not f[0]) and f[1] and f[2] and (not f[3]) and (not f[4])

    def detect_pointing(self, hand_lm):
        """
        Pointing 👉
        Pattern: ONLY Index finger extended, all others curled.

        Why check all others?
          Without strict checks, a thumbs-up or other gesture might
          accidentally have the index finger slightly raised.
        """
        f = self.get_extended_fingers(hand_lm)
        return (not f[0]) and f[1] and (not f[2]) and (not f[3]) and (not f[4])

    def detect_thumbs_up(self, hand_lm):
        """
        Thumbs Up 👍
        Pattern: Thumb extended, all other fingers curled.

        Extra check — thumb tip must be physically ABOVE the index knuckle:
          hand_lm[4]  = thumb tip
          hand_lm[5]  = index MCP knuckle (base of index finger)
          If thumb tip y < index knuckle y → thumb is pointing UP not sideways.

        Why this extra check?
          is_finger_extended() checks thumb tip vs lm3 (IP joint).
          Without the extra check, a fist with thumb sticking to the side
          could sometimes trigger this — the spatial check prevents that.
        """
        f = self.get_extended_fingers(hand_lm)
        # Thumb tip (lm4) must be above index knuckle (lm5) vertically
        thumb_pointing_up = hand_lm[4][1] < hand_lm[5][1]
        return (f[0] and
                not f[1] and not f[2] and not f[3] and not f[4] and
                thumb_pointing_up)

    def detect_fist(self, hand_lm):
        """
        Fist 👊
        Pattern: ALL five fingers curled / closed.

        not any(f) is True only when every element of f is False.
        This is the strictest gesture — requires all fingers down.
        """
        f = self.get_extended_fingers(hand_lm)
        return not any(f)   # all five must be curled

    def detect_ok(self, hand_lm):
        """
        OK Sign 👌
        Pattern: Thumb tip + Index tip form a small circle (close together),
                 Middle + Ring + Pinky are extended.

        Why distance check instead of finger extension?
          When making an OK sign, the thumb and index are BENT toward each
          other — is_finger_extended() would mark both as curled, which would
          conflict with other gestures. Instead we check the gap between tips.

        Normalisation:
          dist(thumb_tip, index_tip) / hand_size
          hand_size = dist(wrist lm0, middle knuckle lm9)
          This makes the ratio the same whether the hand is near or far.

        Threshold: ratio < OK_CIRCLE_RATIO (0.35)
          If the tips are within 35% of the hand size → circle formed.
        """
        f         = self.get_extended_fingers(hand_lm)
        tip_dist  = math.dist(hand_lm[4], hand_lm[8])   # thumb tip → index tip
        hand_size = self._hand_size(hand_lm)

        if hand_size == 0:
            return False

        ratio = tip_dist / hand_size

        # Circle formed AND middle/ring/pinky extended
        return ratio < OK_CIRCLE_RATIO and f[2] and f[3] and f[4]

    def detect_namaste(self, hand_landmarks, hand_labels, frame_width):
        """
        Namaste 🙏 — both palms pressed together.
        Requires TWO hands in frame, both fully open, wrists close together.

        Detection logic:
          1. Exactly 2 hands must be detected
          2. Both hands must have all fingers extended (open palms)
          3. The two wrists (lm0) must be close to each other
             — normalised by frame width so it works at any camera distance

        Args:
            hand_landmarks : list of hands (each = 21 (x,y) tuples)
            hand_labels    : ["Left","Right"] or similar
            frame_width    : width of frame in pixels (for normalisation)

        Returns:
            bool: True if Namaste detected
        """
        # Need exactly 2 hands
        if len(hand_landmarks) < 2:
            return False

        hand_lm_0 = hand_landmarks[0]
        hand_lm_1 = hand_landmarks[1]

        # Both hands must be fully open (all fingers extended)
        f0 = self.get_extended_fingers(hand_lm_0)
        f1 = self.get_extended_fingers(hand_lm_1)

        # all(f) is True only if every finger is extended
        if not (all(f0) and all(f1)):
            return False

        # Wrists must be close together
        # lm0 = wrist of each hand
        wrist_dist  = math.dist(hand_lm_0[0], hand_lm_1[0])
        wrist_ratio = wrist_dist / frame_width   # normalise by frame width

        # If wrists are within 60% of frame width → hands are together
        return wrist_ratio < NAMASTE_DIST_RATIO

    # =========================================================================
    # DRAWING HELPERS
    # =========================================================================

    def draw_face_mesh(self, frame, face_landmarks):
        if not face_landmarks:
            return frame

        def draw(indices, colour, thickness=1):
            pts = np.array(
                [face_landmarks[i] for i in indices if i < len(face_landmarks)],
                dtype=np.int32
            ).reshape((-1, 1, 2))
            cv2.polylines(frame, [pts], isClosed=False,
                          color=colour, thickness=thickness)

        draw(FACE_OVAL,  (180, 180, 180))
        draw(LEFT_EYE,   (255, 200,   0))
        draw(RIGHT_EYE,  (255, 200,   0))
        draw(LEFT_BROW,  (  0, 200, 255))
        draw(RIGHT_BROW, (  0, 200, 255))
        draw(LIPS_OUTER, ( 80,  80, 255))
        draw(NOSE,       (200, 255, 200))

        for idx in [1, 33, 263, 61, 308, 13, 14, 159, 145, 386, 374]:
            if idx < len(face_landmarks):
                cv2.circle(frame, face_landmarks[idx], 3, (0, 255, 0), -1)
        return frame

    def draw_hands(self, frame, hand_landmarks, hand_labels):
        hand_colours = [(0, 255, 150), (150, 100, 255)]
        for hand_idx, landmarks in enumerate(hand_landmarks):
            colour = hand_colours[hand_idx % len(hand_colours)]
            for chain in HAND_CONNECTIONS:
                for j in range(len(chain) - 1):
                    a, b = chain[j], chain[j + 1]
                    if a < len(landmarks) and b < len(landmarks):
                        cv2.line(frame, landmarks[a], landmarks[b], colour, 2)
            for idx, pt in enumerate(landmarks):
                if idx in FINGERTIPS:
                    cv2.circle(frame, pt, 8, colour, -1)
                    cv2.circle(frame, pt, 8, (255, 255, 255), 1)
                else:
                    cv2.circle(frame, pt, 4, colour, -1)
            if landmarks:
                wrist = landmarks[0]
                label = hand_labels[hand_idx] if hand_idx < len(hand_labels) else ""
                cv2.putText(frame, label,
                            (wrist[0] - 20, wrist[1] + 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2)
        return frame