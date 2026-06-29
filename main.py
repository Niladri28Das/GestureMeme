import os
import cv2
import numpy as np
from detector import GestureDetector


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MEME_DIR = os.path.join(BASE_DIR, "meme")

DISPLAY_WIDTH = 1280
DISPLAY_HEIGHT = 720
PANEL_WIDTH = DISPLAY_WIDTH // 2

MEME_FILES = {
    "victory": "victory.jpeg",
    "smile": "smile.jpeg",
    "fist": "punch.jpeg",
    "ok": "okHandSign.jpeg",
    "pointing": "pointing.jpeg",
    "namaste": "namaste.jpeg",
    "thumbs_up": "iAmGood.jpg",
    "mouth_open": "you.jpeg",
}


def load_memes(meme_dir=MEME_DIR):
    memes = {}

    for key, filename in MEME_FILES.items():
        path = os.path.join(meme_dir, filename)
        image = cv2.imread(path)

        if image is None:
            print(f"Warning: Could not load meme image: {path}")
            continue

        memes[key] = image

    print(f"Loaded {len(memes)} meme images")
    return memes


def create_no_meme_panel(panel_width, panel_height):
    panel = np.zeros((panel_height, panel_width, 3), dtype=np.uint8)
    panel[:] = (18, 18, 18)

    text = "No Meme"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 1.6
    thickness = 3

    (text_w, text_h), _ = cv2.getTextSize(text, font, font_scale, thickness)
    text_x = (panel_width - text_w) // 2
    text_y = (panel_height + text_h) // 2

    cv2.putText(
        panel,
        text,
        (text_x, text_y),
        font,
        font_scale,
        (220, 220, 220),
        thickness,
    )

    return panel


def resize_to_panel(image, panel_width, panel_height):
    if image is None:
        return create_no_meme_panel(panel_width, panel_height)

    img_h, img_w = image.shape[:2]

    if img_h == 0 or img_w == 0:
        return create_no_meme_panel(panel_width, panel_height)

    scale = min(panel_width / img_w, panel_height / img_h)
    new_w = max(1, int(img_w * scale))
    new_h = max(1, int(img_h * scale))

    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)

    panel = np.zeros((panel_height, panel_width, 3), dtype=np.uint8)
    panel[:] = (0, 0, 0)

    x_offset = (panel_width - new_w) // 2
    y_offset = (panel_height - new_h) // 2

    panel[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized

    return panel


def main():
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)

    detector = GestureDetector(
        face_model=os.path.join(BASE_DIR, "face_landmarker.task"),
        hand_model=os.path.join(BASE_DIR, "hand_landmarker.task"),
    )

    memes = load_memes()

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]

        face_landmarks, hand_landmarks, hand_labels = detector.process_frame(frame)

        mouth_open = detector.detect_mouth_open(face_landmarks)
        smiling = detector.detect_smile(face_landmarks)
        wink = detector.detect_wink(face_landmarks)

        hand = hand_landmarks[0] if hand_landmarks else None

        victory = detector.detect_victory(hand) if hand else False
        pointing = detector.detect_pointing(hand) if hand else False
        thumbs_up = detector.detect_thumbs_up(hand) if hand else False
        fist = detector.detect_fist(hand) if hand else False
        ok_sign = detector.detect_ok(hand) if hand else False

        namaste = detector.detect_namaste(hand_landmarks, hand_labels, w)

        detector.draw_face_mesh(frame, face_landmarks)
        detector.draw_hands(frame, hand_landmarks, hand_labels)

        if namaste:
            label, colour, meme_key = "NAMASTE", (180, 120, 0), "namaste"
        elif ok_sign:
            label, colour, meme_key = "OK SIGN", (0, 200, 150), "ok"
        elif victory:
            label, colour, meme_key = "VICTORY", (200, 180, 0), "victory"
        elif thumbs_up:
            label, colour, meme_key = "THUMBS UP", (0, 180, 255), "thumbs_up"
        elif fist:
            label, colour, meme_key = "FIST / PUNCH", (0, 0, 200), "fist"
        elif pointing:
            label, colour, meme_key = "POINTING", (200, 100, 0), "pointing"
        elif mouth_open:
            label, colour, meme_key = "MOUTH OPEN", (0, 140, 255), "mouth_open"
        elif wink == "left":
            label, colour, meme_key = "LEFT WINK", (180, 0, 180), None
        elif wink == "right":
            label, colour, meme_key = "RIGHT WINK", (180, 0, 180), None
        elif smiling:
            label, colour, meme_key = "SMILE", (0, 200, 0), "smile"
        else:
            label, colour, meme_key = None, None, None

        if label:
            cv2.rectangle(frame, (0, 0), (w, 65), colour, -1)
            cv2.putText(
                frame,
                label,
                (20, 46),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.3,
                (255, 255, 255),
                3,
            )
        else:
            cv2.rectangle(frame, (0, 0), (w, 45), (20, 20, 20), -1)
            info = f"Face: {'OK' if face_landmarks else 'none'}   Hands: {len(hand_landmarks)}"
            cv2.putText(
                frame,
                info,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 255, 0),
                2,
            )

        if hand:
            f = detector.get_extended_fingers(hand)
            symbols = ["T" if x else "_" for x in f]
            names = ["Th", "Ix", "Md", "Rg", "Pk"]
            parts = [f"{n}:{s}" for n, s in zip(names, symbols)]

            cv2.rectangle(frame, (0, h - 38), (w, h), (20, 20, 20), -1)
            cv2.putText(
                frame,
                "  ".join(parts),
                (10, h - 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (200, 200, 0),
                2,
            )

        meme_image = memes.get(meme_key) if meme_key else None

        display_frame = cv2.resize(
            frame,
            (PANEL_WIDTH, DISPLAY_HEIGHT),
            interpolation=cv2.INTER_AREA,
        )

        meme_panel = resize_to_panel(
            meme_image,
            PANEL_WIDTH,
            DISPLAY_HEIGHT,
        )

        combined = np.hstack((display_frame, meme_panel))

        cv2.imshow("GestureMeme", combined)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()