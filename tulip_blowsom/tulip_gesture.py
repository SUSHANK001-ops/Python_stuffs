


import cv2
import mediapipe as mp
import numpy as np
import math


# ─── MediaPipe Setup ────────────────────────────────────────────────────────

mp_hands = mp.solutions.hands
hands_model = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.6,
)


# ─── Gesture Calculations ────────────────────────────────────────────────────

def get_hand_openness(lms, frame_h, frame_w):
    """
    How open is the hand? 0 = fist, 1 = fully spread.
    Measured as average fingertip distance from wrist.
    """
    wrist = lms[0]
    tip_ids = [4, 8, 12, 16, 20]   # thumb, index, middle, ring, pinky tips
    total = 0.0
    for tid in tip_ids:
        dx = (lms[tid].x - wrist.x) * frame_w
        dy = (lms[tid].y - wrist.y) * frame_h
        total += math.sqrt(dx * dx + dy * dy)
    avg = total / len(tip_ids)
    # normalise: ~60 px closed, ~200 px fully open
    return max(0.0, min((avg - 60) / 140, 1.0))


def get_grow_value(lms):
    """
    How high is the hand? 0 = bottom of frame, 1 = top.
    Uses the wrist y position.
    """
    raw = 1.0 - lms[0].y          # mediapipe y: 0 = top, 1 = bottom
    return max(0.0, min(raw * 1.4, 1.0))   # scale so mid-frame ≈ 0.7


def get_thumb_index_distance(lms, frame_h, frame_w):
    """Distance between thumb tip and index tip, normalized to 0..1."""
    thumb = lms[4]
    index = lms[8]
    dx = (thumb.x - index.x) * frame_w
    dy = (thumb.y - index.y) * frame_h
    dist = math.sqrt(dx * dx + dy * dy)
    return max(0.0, min(dist / 180.0, 1.0))


# ─── Drawing Utilities ───────────────────────────────────────────────────────

def lerp_color(c1, c2, t):
    return tuple(int(c1[i] + (c2[i] - c1[i]) * t) for i in range(3))


def draw_stem(frame, base_x, base_y, tip_x, tip_y, thickness=5):
    steps = 20
    for i in range(steps):
        t0 = i / steps
        t1 = (i + 1) / steps
        x0 = int(base_x + (tip_x - base_x) * t0)
        y0 = int(base_y + (tip_y - base_y) * t0)
        x1 = int(base_x + (tip_x - base_x) * t1)
        y1 = int(base_y + (tip_y - base_y) * t1)
        color = lerp_color((20, 180, 20), (60, 220, 60), t0)
        cv2.line(frame, (x0, y0), (x1, y1), color, thickness)


def draw_leaf(frame, base_x, base_y, direction, size):
    """Draw one curved leaf on the stem."""
    pts = []
    for t in np.linspace(0, 1, 20):
        cx = int(base_x + direction * size * 2 * t)
        cy = int(base_y - size * 1.5 * math.sin(math.pi * t))
        pts.append([cx, cy])
    pts = np.array(pts, np.int32)
    cv2.polylines(frame, [pts], False, (40, 200, 40), 3)
    # fill leaf shape
    leaf_pts = np.array(
        [[base_x, base_y]] + pts.tolist() + [[base_x, base_y]], np.int32
    )
    cv2.fillPoly(frame, [leaf_pts], (35, 170, 35))


def draw_tulip_head(frame, cx, cy, petal_w, petal_h, bloom, hand_idx):
    """
    Draw a tulip: 6 petals in two rings.
    Tulip petals are elongated and cup-shaped.
    """
    # Colour themes per hand: red-pink for left, orange-yellow for right
    outer_colors = [
        (30,  30, 200),   # hand 0: deep red (BGR)
        (10, 100, 220),   # hand 1: orange-red
    ]
    inner_colors = [
        (80,  60, 240),   # hand 0: lighter red-pink
        (20, 180, 255),   # hand 1: lighter orange
    ]
    oc = outer_colors[hand_idx % 2]
    ic = inner_colors[hand_idx % 2]

    # Outer 3 petals
    for angle in [0, 120, 240]:
        rad = math.radians(angle - 90)
        ox = int(cx + petal_w * 0.45 * math.cos(rad))
        oy = int(cy + petal_w * 0.45 * math.sin(rad))
        cv2.ellipse(frame, (ox, oy), (petal_w // 2, petal_h // 2),
                    angle, 0, 360, oc, -1)

    # Inner 3 petals (slightly smaller, rotated 60°)
    for angle in [60, 180, 300]:
        rad = math.radians(angle - 90)
        inner_scale = 0.75
        ox = int(cx + petal_w * 0.3 * math.cos(rad))
        oy = int(cy + petal_w * 0.3 * math.sin(rad))
        cv2.ellipse(frame, (ox, oy),
                    (int(petal_w * inner_scale) // 2, int(petal_h * inner_scale) // 2),
                    angle, 0, 360, ic, -1)

    # Centre dot
    cv2.circle(frame, (cx, cy), max(4, petal_w // 6), (20, 20, 100), -1)


def draw_hand_points(frame, landmarks, frame_w, frame_h):
    """Draw hand landmarks as circles and connect key points."""
    if not landmarks:
        return

    for lm in landmarks:
        x = int(lm.x * frame_w)
        y = int(lm.y * frame_h)
        cv2.circle(frame, (x, y), 4, (255, 255, 255), -1)
        cv2.circle(frame, (x, y), 6, (80, 80, 220), 1)

    connections = [
        (0, 1), (1, 2), (2, 3), (3, 4),
        (0, 5), (5, 6), (6, 7), (7, 8),
        (5, 9), (9, 10), (10, 11), (11, 12),
        (9, 13), (13, 14), (14, 15), (15, 16),
        (13, 17), (17, 18), (18, 19), (19, 20),
        (0, 17)
    ]
    for a, b in connections:
        p1 = landmarks[a]
        p2 = landmarks[b]
        x1 = int(p1.x * frame_w)
        y1 = int(p1.y * frame_h)
        x2 = int(p2.x * frame_w)
        y2 = int(p2.y * frame_h)
        cv2.line(frame, (x1, y1), (x2, y2), (220, 220, 220), 1)


def draw_tulip(frame, wrist_x, wrist_y, grow, bloom, hand_idx, frame_h):
    """Full tulip: stem + leaves + flower head."""
    if grow < 0.05:
        return

    # Stem
    stem_max  = int(frame_h * 0.45)
    stem_len  = int(stem_max * grow)
    base_x    = wrist_x
    base_y    = min(wrist_y + 20, frame_h - 10)
    tip_x     = base_x
    tip_y     = base_y - stem_len

    draw_stem(frame, base_x, base_y, tip_x, tip_y, thickness=5)

    # Leaves appear once stem is ~40% grown
    if grow > 0.4:
        leaf_progress = (grow - 0.4) / 0.6
        leaf_y   = base_y - int(stem_len * 0.45)
        leaf_size = int(50 * leaf_progress)
        if leaf_size > 4:
            draw_leaf(frame, base_x, leaf_y, -1, leaf_size)   # left leaf
            draw_leaf(frame, base_x, leaf_y,  1, leaf_size)   # right leaf

    # Flower head appears once stem is ~70% grown
    if grow > 0.7:
        bloom_progress = bloom * ((grow - 0.7) / 0.3)
        bloom_progress = min(bloom_progress, 1.0)

        petal_w = int(18 + 40 * bloom_progress)
        petal_h = int(30 + 30 * bloom_progress)

        if petal_w > 6:
            draw_tulip_head(frame, tip_x, tip_y, petal_w, petal_h, bloom_progress, hand_idx)

    # HUD values (like in the original video)
    label_x = base_x + 15
    cv2.putText(frame, f"Grow:  {grow:.2f}",  (label_x, wrist_y - 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 230, 180), 1, cv2.LINE_AA)
    cv2.putText(frame, f"Bloom: {bloom:.2f}", (label_x, wrist_y - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 230), 1, cv2.LINE_AA)


# ─── Smooth Value Helper ─────────────────────────────────────────────────────

class Smoother:
    def __init__(self, alpha=0.25):
        self.alpha = alpha
        self.val   = 0.0

    def update(self, new_val):
        self.val = self.val * (1 - self.alpha) + new_val * self.alpha
        return self.val


# ─── Main Loop ───────────────────────────────────────────────────────────────

def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam. Check camera index.")
        return

    grow_smoother = Smoother(0.2)
    bloom_smoother = Smoother(0.2)

    print("Tulip Gesture running. Press Q to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Frame read failed.")
            break

        frame = cv2.flip(frame, 1)           # mirror like a selfie cam
        h, w  = frame.shape[:2]

        # Darken frame for dramatic effect
        dark = np.zeros_like(frame)
        frame = cv2.addWeighted(frame, 0.65, dark, 0.35, 0)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands_model.process(rgb)

        right_wx = right_wy = None
        left_wx = left_wy = None
        grow_raw = 0.0
        bloom_raw = 0.0

        if results.multi_hand_landmarks:
            handednesses = results.multi_handedness or []
            for idx, hand_lm in enumerate(results.multi_hand_landmarks[:2]):
                lms = hand_lm.landmark
                label = "right"
                if idx < len(handednesses):
                    label = handednesses[idx].classification[0].label.lower()

                thumb_index = get_thumb_index_distance(lms, h, w)
                draw_hand_points(frame, lms, w, h)

                if label == "right":
                    grow_raw = max(grow_raw, thumb_index)
                    right_wx = int(lms[0].x * w)
                    right_wy = int(lms[0].y * h)
                elif label == "left":
                    bloom_raw = max(bloom_raw, thumb_index)
                    left_wx = int(lms[0].x * w)
                    left_wy = int(lms[0].y * h)

        grow = grow_smoother.update(grow_raw)
        bloom = bloom_smoother.update(bloom_raw)

        if right_wx is not None and left_wx is not None:
            base_x = int((right_wx + left_wx) / 2)
            base_y = int((right_wy + left_wy) / 2)
        elif right_wx is not None:
            base_x, base_y = right_wx, right_wy
        elif left_wx is not None:
            base_x, base_y = left_wx, left_wy
        else:
            base_x, base_y = w // 2, h // 2

        draw_tulip(frame, base_x, base_y, grow, bloom, 0, h)

        cv2.putText(frame, "Right hand grows | Left hand blooms | Q = quit",
                    (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (140, 140, 140), 1, cv2.LINE_AA)

        cv2.namedWindow("Tulip Gesture", cv2.WINDOW_NORMAL)
        cv2.setWindowProperty("Tulip Gesture", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        cv2.imshow("Tulip Gesture", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    hands_model.close()


if __name__ == "__main__":
    main()