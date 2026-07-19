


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


def draw_petal(frame, cx, cy, length, width, angle_deg, color, tip_curve=0.22):
    """Draw one tulip petal with a softer, curved outline."""
    angle = math.radians(angle_deg)
    perp = angle + math.pi / 2

    base_left = (cx + math.cos(perp) * width * 0.45, cy + math.sin(perp) * width * 0.45)
    base_right = (cx - math.cos(perp) * width * 0.45, cy - math.sin(perp) * width * 0.45)
    tip = (cx + math.cos(angle) * length, cy + math.sin(angle) * length)

    def curve_point(t, side_sign):
        tip_bias = 1.0 - abs(2.0 * t - 1.0)
        curve = tip_curve * width * math.sin(math.pi * t)
        spread = width * (0.47 - 0.10 * t)
        x = cx + math.cos(angle) * (length * t) + math.cos(perp) * side_sign * (spread + curve * 0.35 * tip_bias)
        y = cy + math.sin(angle) * (length * t) + math.sin(perp) * side_sign * (spread + curve * 0.35 * tip_bias)
        if t > 0.72:
            droop = (t - 0.72) / 0.28
            x -= math.cos(angle) * length * 0.07 * droop
            y += math.sin(perp) * side_sign * width * 0.05 * droop
        return (int(x), int(y))

    left_side = [curve_point(t, 1) for t in np.linspace(0, 1, 8)]
    right_side = [curve_point(t, -1) for t in np.linspace(1, 0, 8)]
    pts = np.array([base_left] + left_side[1:-1] + [tip] + right_side[1:-1] + [base_right], np.int32)
    cv2.fillPoly(frame, [pts], color)
    cv2.polylines(frame, [pts], True, tuple(max(0, c - 35) for c in color), 1, cv2.LINE_AA)


def draw_tulip_head(frame, cx, cy, petal_w, petal_h, bloom, hand_idx):
    """
    Draw a tulip that stays closed when bloom is low and opens gradually.
    """
    pink_outer = (70, 45, 200)
    pink_mid = (110, 75, 220)
    pink_light = (165, 120, 240)
    pink_edge = (45, 20, 150)
    green = (35, 165, 35)

    bloom = max(0.0, min(bloom, 1.0))

    if bloom < 0.28:
        bud_h = int(petal_h * (0.90 + bloom * 0.25))
        bud_w = int(petal_w * 0.72)
        cv2.ellipse(frame, (cx, cy + 2), (max(7, bud_w // 2), max(11, bud_h // 2)), 0, 0, 360, pink_mid, -1)
        draw_petal(frame, cx - bud_w // 7, cy, int(bud_h * 0.84), int(bud_w * 0.78), -94, pink_outer)
        draw_petal(frame, cx + bud_w // 8, cy, int(bud_h * 0.88), int(bud_w * 0.78), -86, pink_light)
        cv2.ellipse(frame, (cx, cy + 1), (max(7, bud_w // 2), max(11, bud_h // 2)), 0, 0, 360, pink_edge, 2)
        cv2.line(frame, (cx - bud_w // 10, cy - bud_h // 7), (cx, cy - bud_h // 2), pink_light, 2, cv2.LINE_AA)
        cv2.line(frame, (cx + bud_w // 11, cy - bud_h // 8), (cx, cy - bud_h // 2), pink_light, 2, cv2.LINE_AA)
        return

    open_t = (bloom - 0.28) / 0.72
    open_t = max(0.0, min(open_t, 1.0))

    outer_length = int(petal_h * (0.92 + 0.25 * open_t))
    outer_width = int(petal_w * (0.92 + 0.08 * open_t))

    # Back petal gives the tulip its cup shape.
    draw_petal(frame, cx, cy, int(outer_length * 0.92), int(outer_width * 0.84), -90, pink_edge, tip_curve=0.20)

    # Side petals open gently rather than flaring out too much.
    side_angle = 12 + 20 * open_t
    draw_petal(frame, cx - int(outer_width * 0.10), cy + int(outer_length * 0.04), int(outer_length * 0.98), int(outer_width * 0.92), -104 + side_angle, pink_mid, tip_curve=0.21)
    draw_petal(frame, cx + int(outer_width * 0.08), cy + int(outer_length * 0.04), int(outer_length * 0.98), int(outer_width * 0.92), -76 - side_angle, pink_outer, tip_curve=0.21)

    # Front petal stays dominant, like the photo.
    front_open = 0.08 + 0.10 * open_t
    draw_petal(frame, cx, cy + int(outer_length * 0.03), int(outer_length * 1.02), int(outer_width * 0.98), -90, pink_light, tip_curve=front_open)

    # A smaller top petal becomes visible only as it opens.
    top_open = 6 + 18 * open_t
    draw_petal(frame, cx + int(outer_width * 0.01), cy - int(outer_length * 0.14), int(outer_length * 0.70), int(outer_width * 0.62), -90 - top_open, pink_light, tip_curve=0.14)

    # Inner highlight and center.
    cv2.ellipse(frame, (cx, cy + int(outer_length * 0.05)), (max(5, petal_w // 8), max(7, petal_h // 10)), 0, 0, 360, (120, 80, 180), -1)
    cv2.circle(frame, (cx, cy + int(outer_length * 0.11)), max(3, petal_w // 9), (70, 30, 120), -1)


def draw_hand_points(frame, landmarks, frame_w, frame_h):
    """Draw hand landmarks as a blue skeleton with visible joint points."""
    if not landmarks:
        return

    for lm in landmarks:
        x = int(lm.x * frame_w)
        y = int(lm.y * frame_h)
        cv2.circle(frame, (x, y), 5, (235, 235, 255), -1, cv2.LINE_AA)
        cv2.circle(frame, (x, y), 8, (220, 140, 70), 1, cv2.LINE_AA)

    connections = [
        (0, 1), (1, 2), (2, 3), (3, 4),
        (0, 5), (5, 6), (6, 7), (7, 8),
        (5, 9), (9, 10), (10, 11), (11, 12),
        (9, 13), (13, 14), (14, 15), (15, 16),
        (13, 17), (17, 18), (18, 19), (19, 20),
        (0, 17),
    ]
    for a, b in connections:
        p1 = landmarks[a]
        p2 = landmarks[b]
        x1 = int(p1.x * frame_w)
        y1 = int(p1.y * frame_h)
        x2 = int(p2.x * frame_w)
        y2 = int(p2.y * frame_h)
        cv2.line(frame, (x1, y1), (x2, y2), (255, 150, 70), 1, cv2.LINE_AA)

    for tip_id in [4, 8, 12, 16, 20]:
        tip = landmarks[tip_id]
        x = int(tip.x * frame_w)
        y = int(tip.y * frame_h)
        cv2.circle(frame, (x, y), 10, (255, 220, 140), 1, cv2.LINE_AA)


def draw_tulip(frame, wrist_x, wrist_y, grow, bloom, hand_idx, frame_h):
    """Full tulip: stem + leaves + flower head."""
    if grow < 0.05:
        return

    pink_outer = (65, 35, 185)
    pink_mid = (105, 65, 215)
    pink_light = (170, 115, 240)
    pink_edge = (45, 20, 135)

    stem_max = int(frame_h * 0.45)
    stem_len = int(stem_max * grow)
    base_x = wrist_x
    base_y = min(wrist_y + 20, frame_h - 10)
    tip_x = base_x
    tip_y = base_y - stem_len

    draw_stem(frame, base_x, base_y, tip_x, tip_y, thickness=5)

    # Leaves appear once stem is ~40% grown
    if grow > 0.4:
        leaf_progress = (grow - 0.4) / 0.6
        leaf_y = base_y - int(stem_len * 0.45)
        leaf_size = int(50 * leaf_progress)
        if leaf_size > 4:
            draw_leaf(frame, base_x, leaf_y, -1, leaf_size)
            draw_leaf(frame, base_x, leaf_y, 1, leaf_size)

    # Flower head appears once stem is ~70% grown
    if grow > 0.7:
        bloom_progress = bloom * ((grow - 0.7) / 0.3)
        bloom_progress = min(bloom_progress, 1.0)

        petal_w = int(18 + 40 * bloom_progress)
        petal_h = int(30 + 30 * bloom_progress)

        if bloom_progress < 0.28:
            bud_h = int(petal_h * 0.92)
            bud_w = int(petal_w * 0.64)
            cv2.ellipse(frame, (tip_x, tip_y + 2), (max(7, bud_w // 2), max(12, bud_h // 2)), 0, 0, 360, pink_mid, -1)
            draw_petal(frame, tip_x - bud_w // 7, tip_y + 1, int(bud_h * 0.90), int(bud_w * 0.80), -98, pink_outer, tip_curve=0.12)
            draw_petal(frame, tip_x + bud_w // 8, tip_y + 1, int(bud_h * 0.94), int(bud_w * 0.78), -82, pink_light, tip_curve=0.12)
            draw_petal(frame, tip_x, tip_y - 1, int(bud_h * 0.96), int(bud_w * 0.88), -90, pink_mid, tip_curve=0.10)
            cv2.ellipse(frame, (tip_x, tip_y + 1), (max(7, bud_w // 2), max(12, bud_h // 2)), 0, 0, 360, pink_edge, 2)
            cv2.line(frame, (tip_x - bud_w // 10, tip_y - bud_h // 7), (tip_x, tip_y - bud_h // 2), pink_light, 2, cv2.LINE_AA)
            cv2.line(frame, (tip_x + bud_w // 11, tip_y - bud_h // 8), (tip_x, tip_y - bud_h // 2), pink_light, 2, cv2.LINE_AA)
        else:
            open_t = (bloom_progress - 0.28) / 0.72
            open_t = max(0.0, min(open_t, 1.0))

            outer_length = int(petal_h * (0.98 + 0.18 * open_t))
            outer_width = int(petal_w * (0.86 + 0.06 * open_t))

            draw_petal(frame, tip_x, tip_y, int(outer_length * 0.98), int(outer_width * 0.80), -90, pink_edge, tip_curve=0.16)
            side_angle = 8 + 14 * open_t
            draw_petal(frame, tip_x - int(outer_width * 0.08), tip_y + int(outer_length * 0.04), int(outer_length * 0.96), int(outer_width * 0.86), -103 + side_angle, pink_mid, tip_curve=0.17)
            draw_petal(frame, tip_x + int(outer_width * 0.07), tip_y + int(outer_length * 0.04), int(outer_length * 0.96), int(outer_width * 0.86), -77 - side_angle, pink_outer, tip_curve=0.17)
            front_open = 0.06 + 0.05 * open_t
            draw_petal(frame, tip_x, tip_y + int(outer_length * 0.03), int(outer_length * 1.00), int(outer_width * 0.92), -90, pink_light, tip_curve=front_open)
            draw_petal(frame, tip_x + int(outer_width * 0.01), tip_y - int(outer_length * 0.12), int(outer_length * 0.68), int(outer_width * 0.58), -90 - (4 + 10 * open_t), pink_light, tip_curve=0.12)
            cv2.ellipse(frame, (tip_x, tip_y + int(outer_length * 0.08)), (max(5, petal_w // 8), max(7, petal_h // 12)), 0, 0, 360, (135, 85, 195), -1)
            cv2.circle(frame, (tip_x, tip_y + int(outer_length * 0.13)), max(3, petal_w // 10), (85, 35, 120), -1)


class Smoother:
    def __init__(self, alpha, initial=0.0):
        self.alpha = alpha
        self.val = initial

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