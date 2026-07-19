# pip install opencv-python mediapipe numpy

import cv2
import numpy as np
import mediapipe as mp
import math
import time


# ─────────────────────────────────────────────
# Exponential moving average smoother
# ─────────────────────────────────────────────
class Smoother:
    def __init__(self, alpha=0.2, initial=0.0):
        self.alpha = alpha
        self.value = initial

    def update(self, raw):
        self.value += self.alpha * (raw - self.value)
        return self.value


# ─────────────────────────────────────────────
# Bezier helpers (cubic)
# ─────────────────────────────────────────────
def _bezier_point(t, p0, p1, p2, p3):
    """Evaluate cubic bezier at parameter t."""
    u = 1 - t
    return (u**3 * p0 + 3 * u**2 * t * p1 +
            3 * u * t**2 * p2 + t**3 * p3)


def bezier_curve(p0, p1, p2, p3, steps=40):
    """Return array of (x,y) int points along a cubic bezier."""
    pts = []
    for i in range(steps + 1):
        t = i / steps
        x = int(_bezier_point(t, p0[0], p1[0], p2[0], p3[0]))
        y = int(_bezier_point(t, p0[1], p1[1], p2[1], p3[1]))
        pts.append((x, y))
    return np.array(pts, dtype=np.int32)


# ─────────────────────────────────────────────
# Flower renderer
# ─────────────────────────────────────────────
class FlowerRenderer:
    def __init__(self, base_x, base_y, frame_h, frame_w):
        self.base_x = base_x
        self.base_y = base_y
        self.frame_h = frame_h
        self.frame_w = frame_w
        self.start_time = time.time()
        # particles state
        self.particles = [
            {"angle": i * (2 * math.pi / 8),
             "speed": 0.4 + 0.15 * i,
             "phase": i * 0.7}
            for i in range(8)
        ]

    def _now(self):
        return time.time() - self.start_time

    # ── recursive blue branches ──────────────
    def draw_branches(self, canvas, depth, x, y, angle, length, width, t):
        if depth <= 0 or length < 4:
            return
        # slight animation
        angle += math.sin(t * 0.8) * 0.05
        ex = int(x + math.cos(angle) * length)
        ey = int(y + math.sin(angle) * length)
        # semi-transparent blue  (draw on canvas directly, colour already faded)
        blue = (255, 120, 80)  # BGR for rgb(80,120,255)
        alpha_scale = max(0.15, 0.4 - depth * 0.04)
        col = tuple(int(c * alpha_scale) for c in blue)
        w = max(1, int(width))
        cv2.line(canvas, (int(x), int(y)), (ex, ey), col, w, cv2.LINE_AA)
        # diamond at junctions depth >= 3
        if depth >= 3:
            sz = 6
            diamond = np.array([
                [ex, ey - sz], [ex + sz, ey],
                [ex, ey + sz], [ex - sz, ey]
            ], dtype=np.int32)
            cv2.polylines(canvas, [diamond], True, col, 1, cv2.LINE_AA)
        # recurse
        spread = math.radians(25)
        child_len = length * 0.62
        self.draw_branches(canvas, depth - 1, ex, ey,
                           angle - spread, child_len, width * 0.7, t)
        self.draw_branches(canvas, depth - 1, ex, ey,
                           angle + spread, child_len, width * 0.7, t)

    # ── stem (bezier curve) ──────────────────
    def draw_stem(self, canvas, grow):
        if grow <= 0.05:
            return (self.base_x, self.base_y)  # no stem visible
        max_h = self.frame_h * 0.55
        stem_h = max_h * grow
        bx, by = self.base_x, self.base_y
        tip_y = by - stem_h
        # control points give a gentle S-curve
        cp1 = (bx + 18, by - stem_h * 0.3)
        cp2 = (bx - 12, by - stem_h * 0.7)
        pts = bezier_curve((bx, by), cp1, cp2, (bx, int(tip_y)), steps=60)
        # gradient: dark green at base → bright green at tip
        n = len(pts)
        for i in range(n - 1):
            t = i / max(n - 1, 1)
            g = int(80 + 175 * t)
            col = (0, g, 20)
            cv2.line(canvas, tuple(pts[i]), tuple(pts[i + 1]), col, 5, cv2.LINE_AA)
        # stem glow (wider, dimmer)
        glow_layer = np.zeros_like(canvas)
        for i in range(n - 1):
            t = i / max(n - 1, 1)
            g = int(60 + 120 * t)
            cv2.line(glow_layer, tuple(pts[i]), tuple(pts[i + 1]),
                     (0, g, 10), 14, cv2.LINE_AA)
        cv2.addWeighted(canvas, 1.0, glow_layer, 0.25, 0, canvas)
        return (bx, int(tip_y))

    # ── leaves ───────────────────────────────
    def draw_leaf(self, canvas, stem_base, stem_tip, grow, side):
        if grow <= 0.35:
            return
        # leaf emerges at 40% up the stem
        frac = 0.40
        lx = int(stem_base[0] + frac * (stem_tip[0] - stem_base[0]))
        ly = int(stem_base[1] + frac * (stem_tip[1] - stem_base[1]))
        leaf_len = 40 + 60 * (grow - 0.35) / 0.65
        leaf_w = 12 + 18 * (grow - 0.35) / 0.65
        direction = side  # -1 left, +1 right
        # teardrop bezier shape
        tip = (int(lx + direction * leaf_len), int(ly - leaf_len * 0.3))
        cp1 = (int(lx + direction * leaf_len * 0.4), int(ly - leaf_w))
        cp2 = (int(lx + direction * leaf_len * 0.8), int(ly - leaf_w * 1.2))
        upper = bezier_curve((lx, ly), cp1, cp2, tip, steps=30)
        cp3 = (int(lx + direction * leaf_len * 0.8), int(ly + leaf_w * 0.6))
        cp4 = (int(lx + direction * leaf_len * 0.4), int(ly + leaf_w * 0.3))
        lower = bezier_curve(tip, cp3, cp4, (lx, ly), steps=30)
        shape = np.concatenate([upper, lower], axis=0)
        # medium green
        cv2.fillPoly(canvas, [shape], (30, 160, 50), cv2.LINE_AA)
        # glow
        glow = np.zeros_like(canvas)
        cv2.fillPoly(glow, [shape], (20, 120, 30), cv2.LINE_AA)
        cv2.addWeighted(canvas, 1.0, glow, 0.2, 0, canvas)

    # ── single petal (bezier flame shape) ────
    def _draw_single_petal(self, canvas, cx, cy, angle_deg, w, h,
                            color_tip, color_base, bloom, glow_canvas):
        """Draw one petal rotated around (cx, cy)."""
        # Build petal outline in local coords (origin at 0,0; petal points up -Y)
        steps = 30
        left_side = bezier_curve(
            (0, 0),
            (int(-w * 0.5), int(-h * 0.2)),
            (int(-w * 0.45), int(-h * 0.75)),
            (0, int(-h)),
            steps=steps
        )
        right_side = bezier_curve(
            (0, int(-h)),
            (int(w * 0.45), int(-h * 0.75)),
            (int(w * 0.5), int(-h * 0.2)),
            (0, 0),
            steps=steps
        )
        shape = np.concatenate([left_side, right_side], axis=0).astype(np.float64)
        # push outward based on bloom
        offset = w * 0.4 * bloom
        rad = math.radians(angle_deg)
        dx = math.sin(rad) * offset
        dy = -math.cos(rad) * offset
        # rotate
        cos_a = math.cos(rad)
        sin_a = math.sin(rad)
        rotated = np.zeros_like(shape)
        for i in range(len(shape)):
            px, py = float(shape[i][0]), float(shape[i][1])
            rotated[i][0] = px * cos_a - py * sin_a
            rotated[i][1] = px * sin_a + py * cos_a
        # translate to flower center + offset
        rotated[:, 0] += cx + dx
        rotated[:, 1] += cy + dy
        rotated = rotated.astype(np.int32)
        # gradient-ish fill: base colour, then overlay tip colour at top
        cv2.fillPoly(canvas, [rotated], color_base, cv2.LINE_AA)
        # draw petal outline with tip colour for gradient feel
        cv2.polylines(canvas, [rotated], True, color_tip, 1, cv2.LINE_AA)
        # glow on glow canvas
        cv2.fillPoly(glow_canvas, [rotated], color_tip, cv2.LINE_AA)

    # ── flower head ──────────────────────────
    def draw_flower_head(self, canvas, tip_x, tip_y, bloom):
        if bloom < 0.0:
            return
        pw = 15 + 40 * bloom
        ph = 35 + 45 * bloom
        glow_layer = np.zeros_like(canvas)

        # outer layer: 3 petals at 0, 120, 240
        outer_tip = (0, 17, 204)      # BGR for #cc1100
        outer_base = (34, 68, 255)    # BGR for #ff4422
        for angle in [0, 120, 240]:
            self._draw_single_petal(canvas, tip_x, tip_y, angle,
                                     pw, ph, outer_tip, outer_base,
                                     bloom, glow_layer)

        # inner layer: 3 petals at 60, 180, 300 (slightly smaller)
        inner_tip = (60, 50, 220)
        inner_base = (80, 100, 255)
        for angle in [60, 180, 300]:
            self._draw_single_petal(canvas, tip_x, tip_y, angle,
                                     pw * 0.85, ph * 0.85,
                                     inner_tip, inner_base,
                                     bloom, glow_layer)

        # apply petal glow
        cv2.addWeighted(canvas, 1.0, glow_layer, 0.3, 0, canvas)

    # ── stamens ──────────────────────────────
    def draw_stamens(self, canvas, tip_x, tip_y, bloom):
        if bloom <= 0.4:
            return
        t = self._now()
        stamen_color = (68, 221, 255)  # BGR for #ffdd44
        stamen_len = 15 + 35 * bloom
        for i in range(5):
            angle = math.radians(i * 72 - 90 + math.sin(t + i) * 5)
            ex = int(tip_x + math.cos(angle) * stamen_len)
            ey = int(tip_y + math.sin(angle) * stamen_len)
            cv2.line(canvas, (tip_x, tip_y), (ex, ey),
                     stamen_color, 1, cv2.LINE_AA)
            cv2.circle(canvas, (ex, ey), 3, stamen_color, -1, cv2.LINE_AA)

    # ── flower centre ────────────────────────
    def draw_flower_center(self, canvas, tip_x, tip_y, bloom):
        r = int(5 + 8 * bloom)
        # halo glow
        glow = np.zeros_like(canvas)
        cv2.circle(glow, (tip_x, tip_y), r + 10, (50, 100, 255), -1, cv2.LINE_AA)
        cv2.addWeighted(canvas, 1.0, glow, 0.3, 0, canvas)
        # centre disc
        cv2.circle(canvas, (tip_x, tip_y), r,
                   (136, 255, 255), -1, cv2.LINE_AA)  # #ffff88 BGR

    # ── particles ────────────────────────────
    def draw_particles(self, canvas, tip_x, tip_y, bloom):
        if bloom <= 0.55:
            return
        t = self._now()
        for i, p in enumerate(self.particles):
            a = p["angle"] + t * p["speed"]
            orbit_r = 60 + 30 * math.sin(t + p["phase"])
            px = int(tip_x + math.cos(a) * orbit_r)
            py = int(tip_y + math.sin(a) * orbit_r)
            sz = int(2 + 3 * (0.5 + 0.5 * math.sin(t * 2 + p["phase"])))
            # white-ish with orange tint
            col = (200, 220, 255)
            cv2.circle(canvas, (px, py), sz, col, -1, cv2.LINE_AA)
            # small glow
            cv2.circle(canvas, (px, py), sz + 3, (100, 140, 255), 1, cv2.LINE_AA)

    # ── pinch indicator lines ────────────────
    def draw_pinch_indicator(self, canvas, thumb, index, is_left, dist):
        if thumb is None or index is None:
            return
        color = (255, 160, 60) if is_left else (60, 140, 255)  # blue left, orange right (BGR)
        cv2.line(canvas, thumb, index, color, 2, cv2.LINE_AA)
        if dist < 0.2:
            mx = (thumb[0] + index[0]) // 2
            my = (thumb[1] + index[1]) // 2
            cv2.circle(canvas, (mx, my), 8, (255, 255, 255), -1, cv2.LINE_AA)
            glow = np.zeros_like(canvas)
            cv2.circle(glow, (mx, my), 16, color, -1, cv2.LINE_AA)
            cv2.addWeighted(canvas, 1.0, glow, 0.4, 0, canvas)

    # ── orchestrator ─────────────────────────
    def draw_all(self, canvas, grow, bloom, hands_detected):
        t = self._now()
        stem_base = (self.base_x, self.base_y)

        # blue branch lines (background decoration)
        if hands_detected:
            branch_len = 80 + 40 * grow
            self.draw_branches(canvas, 5, self.base_x, self.base_y,
                               math.pi / 2, branch_len, 3, t)
            # mirrored set angled to sides
            self.draw_branches(canvas, 5, self.base_x, self.base_y,
                               math.pi / 2 + 0.5, branch_len * 0.8, 2.5, t)
            self.draw_branches(canvas, 5, self.base_x, self.base_y,
                               math.pi / 2 - 0.5, branch_len * 0.8, 2.5, t)

        # stem
        stem_tip = self.draw_stem(canvas, grow)

        # leaves
        self.draw_leaf(canvas, stem_base, stem_tip, grow, -1)
        self.draw_leaf(canvas, stem_base, stem_tip, grow, 1)

        # flower head (only when stem is tall enough)
        if grow > 0.65:
            self.draw_flower_head(canvas, stem_tip[0], stem_tip[1], bloom)
            self.draw_stamens(canvas, stem_tip[0], stem_tip[1], bloom)
            self.draw_flower_center(canvas, stem_tip[0], stem_tip[1], bloom)
            self.draw_particles(canvas, stem_tip[0], stem_tip[1], bloom)


# ─────────────────────────────────────────────
# Pinch distance helper
# ─────────────────────────────────────────────
def get_pinch_distance(landmarks, W, H):
    """Return normalised 0-1 distance between thumb tip (4) and index tip (8),
       plus the raw pixel coords of both landmarks."""
    thumb = landmarks.landmark[4]
    index = landmarks.landmark[8]
    tx, ty = int(thumb.x * W), int(thumb.y * H)
    ix, iy = int(index.x * W), int(index.y * H)
    dist_px = math.hypot(tx - ix, ty - iy)
    normalised = max(0.0, min(1.0, (dist_px - 20) / (200 - 20)))
    return normalised, (tx, ty), (ix, iy)


# ─────────────────────────────────────────────
# Main loop
# ─────────────────────────────────────────────
def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Cannot open webcam.")
        return

    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.5,
    )

    grow_smoother = Smoother(alpha=0.2, initial=0.0)
    bloom_smoother = Smoother(alpha=0.2, initial=0.0)
    grow_val = 0.0
    bloom_val = 0.0

    renderer = None  # created once we know the frame size

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)  # mirror
        H, W, _ = frame.shape

        if renderer is None:
            renderer = FlowerRenderer(W // 2, H - 30, H, W)

        # darken feed
        frame = (frame.astype(np.float32) * 0.6).astype(np.uint8)

        # MediaPipe
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        raw_grow = 0.0
        raw_bloom = 0.0
        hands_detected = False

        left_thumb = left_index = right_thumb = right_index = None
        left_dist = right_dist = 0.0

        if results.multi_hand_landmarks and results.multi_handedness:
            hands_detected = True
            for hand_landmarks, hand_info in zip(
                    results.multi_hand_landmarks, results.multi_handedness):
                label = hand_info.classification[0].label  # "Left" or "Right"
                dist, thumb_pt, index_pt = get_pinch_distance(
                    hand_landmarks, W, H)
                # Note: MediaPipe labels are from the camera's perspective,
                # and we mirrored the frame, so "Left" in MediaPipe = user's left hand.
                if label == "Left":
                    raw_grow = dist
                    left_thumb, left_index = thumb_pt, index_pt
                    left_dist = dist
                else:
                    raw_bloom = dist
                    right_thumb, right_index = thumb_pt, index_pt
                    right_dist = dist

        grow_val = grow_smoother.update(raw_grow)
        bloom_val = bloom_smoother.update(raw_bloom)

        # overlay canvas
        overlay = np.zeros_like(frame)
        renderer.draw_all(overlay, grow_val, bloom_val, hands_detected)

        # pinch indicators on overlay
        renderer.draw_pinch_indicator(overlay, left_thumb, left_index,
                                       True, left_dist)
        renderer.draw_pinch_indicator(overlay, right_thumb, right_index,
                                       False, right_dist)

        # finger tracking dots on overlay
        dot_radius = 6
        for pt in [left_thumb, left_index]:
            if pt:
                cv2.circle(overlay, pt, dot_radius, (255, 200, 60), -1, cv2.LINE_AA)
                cv2.circle(overlay, pt, dot_radius + 2, (255, 255, 255), 1, cv2.LINE_AA)
        for pt in [right_thumb, right_index]:
            if pt:
                cv2.circle(overlay, pt, dot_radius, (60, 140, 255), -1, cv2.LINE_AA)
                cv2.circle(overlay, pt, dot_radius + 2, (255, 255, 255), 1, cv2.LINE_AA)

        # composite
        output = cv2.addWeighted(frame, 0.65, overlay, 1.0, 0)

        # HUD text
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(output, f"Grow:  {grow_val:.2f}", (20, H - 55),
                    font, 0.7, (100, 255, 100), 2, cv2.LINE_AA)
        cv2.putText(output, f"Bloom: {bloom_val:.2f}", (20, H - 25),
                    font, 0.7, (100, 180, 255), 2, cv2.LINE_AA)

        cv2.imshow("Hand Gesture Flower", output)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    hands.close()


if __name__ == "__main__":
    main()
