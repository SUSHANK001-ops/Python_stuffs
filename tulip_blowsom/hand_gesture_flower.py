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
    """Return array of (x,y) float points along a cubic bezier."""
    pts = []
    for i in range(steps + 1):
        t = i / steps
        x = _bezier_point(t, p0[0], p1[0], p2[0], p3[0])
        y = _bezier_point(t, p0[1], p1[1], p2[1], p3[1])
        pts.append([x, y])
    return pts


def bezier_curve_int(p0, p1, p2, p3, steps=40):
    """Return np int32 array of points along a cubic bezier."""
    pts = bezier_curve(p0, p1, p2, p3, steps)
    return np.array(pts, dtype=np.int32)


def rotate_points(pts, angle_rad, cx, cy):
    """Rotate an array of (x,y) points around (cx, cy)."""
    cos_a = math.cos(angle_rad)
    sin_a = math.sin(angle_rad)
    result = np.zeros_like(pts, dtype=np.float64)
    for i in range(len(pts)):
        dx = float(pts[i][0]) - cx
        dy = float(pts[i][1]) - cy
        result[i][0] = dx * cos_a - dy * sin_a + cx
        result[i][1] = dx * sin_a + dy * cos_a + cy
    return result


# ─────────────────────────────────────────────
# Tulip Flower Renderer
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
        angle += math.sin(t * 0.8) * 0.05
        ex = int(x + math.cos(angle) * length)
        ey = int(y + math.sin(angle) * length)
        blue = (255, 120, 80)  # BGR for rgb(80,120,255)
        alpha_scale = max(0.15, 0.4 - depth * 0.04)
        col = tuple(int(c * alpha_scale) for c in blue)
        w = max(1, int(width))
        cv2.line(canvas, (int(x), int(y)), (ex, ey), col, w, cv2.LINE_AA)
        if depth >= 3:
            sz = 6
            diamond = np.array([
                [ex, ey - sz], [ex + sz, ey],
                [ex, ey + sz], [ex - sz, ey]
            ], dtype=np.int32)
            cv2.polylines(canvas, [diamond], True, col, 1, cv2.LINE_AA)
        spread = math.radians(25)
        child_len = length * 0.62
        self.draw_branches(canvas, depth - 1, ex, ey,
                           angle - spread, child_len, width * 0.7, t)
        self.draw_branches(canvas, depth - 1, ex, ey,
                           angle + spread, child_len, width * 0.7, t)

    # ── stem (bezier curve) ──────────────────
    def draw_stem(self, canvas, grow):
        if grow <= 0.05:
            return (self.base_x, self.base_y)
        max_h = self.frame_h * 0.55
        stem_h = max_h * grow
        bx, by = self.base_x, self.base_y
        tip_y = by - stem_h
        # gentle S-curve
        cp1 = (bx + 18, by - stem_h * 0.3)
        cp2 = (bx - 12, by - stem_h * 0.7)
        pts = bezier_curve_int((bx, by), cp1, cp2, (bx, int(tip_y)), steps=60)
        # gradient: dark green base → bright green tip
        n = len(pts)
        for i in range(n - 1):
            t = i / max(n - 1, 1)
            g = int(80 + 175 * t)
            col = (0, g, 20)
            cv2.line(canvas, tuple(pts[i]), tuple(pts[i + 1]), col, 5, cv2.LINE_AA)
        # stem glow
        glow_layer = np.zeros_like(canvas)
        for i in range(n - 1):
            t = i / max(n - 1, 1)
            g = int(60 + 120 * t)
            cv2.line(glow_layer, tuple(pts[i]), tuple(pts[i + 1]),
                     (0, g, 10), 14, cv2.LINE_AA)
        cv2.addWeighted(canvas, 1.0, glow_layer, 0.25, 0, canvas)
        return (bx, int(tip_y))

    # ── tulip leaves (long, curving, blade-shaped) ──
    def draw_leaf(self, canvas, stem_base, stem_tip, grow, side):
        if grow <= 0.35:
            return
        # leaf emerges at 40% up the stem
        frac = 0.40
        lx = int(stem_base[0] + frac * (stem_tip[0] - stem_base[0]))
        ly = int(stem_base[1] + frac * (stem_tip[1] - stem_base[1]))
        progress = (grow - 0.35) / 0.65
        leaf_len = 50 + 70 * progress
        leaf_w = 10 + 16 * progress
        d = side  # -1 left, +1 right
        # tulip leaf: long, narrow, slightly curved, pointed tip
        tip = (lx + d * int(leaf_len * 0.7), int(ly - leaf_len * 0.5))
        cp1 = (lx + d * int(leaf_len * 0.25), int(ly - leaf_w * 1.8))
        cp2 = (lx + d * int(leaf_len * 0.55), int(ly - leaf_len * 0.45))
        upper = bezier_curve_int((lx, ly), cp1, cp2, tip, steps=30)
        cp3 = (lx + d * int(leaf_len * 0.55), int(ly + leaf_w * 0.2))
        cp4 = (lx + d * int(leaf_len * 0.25), int(ly + leaf_w * 0.5))
        lower = bezier_curve_int(tip, cp3, cp4, (lx, ly), steps=30)
        shape = np.concatenate([upper, lower], axis=0)
        # darker green fill with lighter midrib feel
        cv2.fillPoly(canvas, [shape], (25, 145, 40), cv2.LINE_AA)
        # midrib line
        mid_pts = bezier_curve_int(
            (lx, ly),
            (lx + d * int(leaf_len * 0.3), int(ly - leaf_w * 0.7)),
            (lx + d * int(leaf_len * 0.5), int(ly - leaf_len * 0.35)),
            tip, steps=20
        )
        for i in range(len(mid_pts) - 1):
            cv2.line(canvas, tuple(mid_pts[i]), tuple(mid_pts[i + 1]),
                     (40, 180, 60), 1, cv2.LINE_AA)
        # glow
        glow = np.zeros_like(canvas)
        cv2.fillPoly(glow, [shape], (20, 110, 25), cv2.LINE_AA)
        cv2.addWeighted(canvas, 1.0, glow, 0.2, 0, canvas)

    # ── build a single tulip petal shape (local coords, tip at -Y) ──
    def _make_tulip_petal(self, w, h, bloom, steps=30):
        """
        Returns an np.float64 contour for ONE tulip petal.
        Closed (bloom≈0): tall narrow cup shape, edges curve inward.
        Open  (bloom≈1): wide rounded bowl, edges flare outward.
        Origin is at the petal base (0,0), petal extends to (0, -h).
        """
        # cupping factor: how much edges bend inward (1=tight cup, 0=flat)
        cup = 1.0 - bloom
        # control point widths widen as bloom increases
        w_base = w * (0.35 + 0.65 * bloom)    # width near base
        w_mid = w * (0.45 + 0.55 * bloom)     # width at widest
        w_top = w * (0.15 + 0.35 * bloom)     # width near tip
        # inward pinch at top when closed (cup shape)
        inward = cup * w * 0.3

        # left side: base → tip
        left = bezier_curve(
            (0, 0),
            (-w_base, -h * 0.15),
            (-w_mid - inward * 0.5, -h * 0.55),
            (-w_top + inward, -h * 0.95),
            steps=steps
        )
        # tip cap (rounded top)
        tip_cap = bezier_curve(
            (-w_top + inward, -h * 0.95),
            (-w_top * 0.3, -h * 1.05),
            (w_top * 0.3, -h * 1.05),
            (w_top - inward, -h * 0.95),
            steps=int(steps * 0.4)
        )
        # right side: tip → base
        right = bezier_curve(
            (w_top - inward, -h * 0.95),
            (w_mid + inward * 0.5, -h * 0.55),
            (w_base, -h * 0.15),
            (0, 0),
            steps=steps
        )
        all_pts = left + tip_cap[1:] + right[1:]
        return np.array(all_pts, dtype=np.float64)

    # ── draw a single petal with rotation, offset, gradient ──
    def _draw_tulip_petal(self, canvas, cx, cy, angle_deg, w, h, bloom,
                           color_outer, color_inner, glow_canvas, is_inner=False):
        """Draw one tulip petal rotated by angle_deg around flower center (cx,cy)."""
        shape = self._make_tulip_petal(w, h, bloom)
        rad = math.radians(angle_deg)

        # tilt outward as bloom increases
        # closed: petals point straight up; open: they lean outward
        tilt_max = math.radians(55)  # max outward lean at full bloom
        tilt = tilt_max * bloom * bloom  # eased

        # the petal's own tilt (around its base)
        petal_angle = rad + tilt * (1.0 if angle_deg >= 0 else 1.0)
        # but we tilt each petal outward from its radial direction
        # so the rotation = radial angle + a bit extra lean

        # translate: push the petal base outward from center as bloom increases
        spread_r = w * 0.15 * bloom
        offset_x = math.sin(rad) * spread_r
        offset_y = -math.cos(rad) * spread_r

        # rotate the petal shape around origin (its base)
        cos_a = math.cos(rad + tilt)
        sin_a = math.sin(rad + tilt)
        rotated = np.zeros_like(shape)
        for i in range(len(shape)):
            px, py = shape[i][0], shape[i][1]
            rotated[i][0] = px * cos_a - py * sin_a
            rotated[i][1] = px * sin_a + py * cos_a

        # translate to flower center + offset
        rotated[:, 0] += cx + offset_x
        rotated[:, 1] += cy + offset_y
        int_pts = rotated.astype(np.int32)

        # --- gradient fill ---
        # fill with outer (darker) colour first
        cv2.fillPoly(canvas, [int_pts], color_outer, cv2.LINE_AA)

        # overlay inner (lighter) gradient from base toward midpoint
        # we create a smaller shape (lower half) filled with inner colour
        half = len(shape)
        mid = half // 3
        inner_shape = np.zeros((mid + 2, 2), dtype=np.float64)
        for i in range(mid):
            inner_shape[i] = rotated[i]
        # mirror close: take corresponding points from end
        for j in range(2):
            inner_shape[mid + j] = rotated[-(j + 1)]
        inner_int = inner_shape.astype(np.int32)
        if len(inner_int) > 2:
            cv2.fillPoly(canvas, [inner_int], color_inner, cv2.LINE_AA)

        # petal edge highlight
        edge_color = tuple(min(255, c + 40) for c in color_outer)
        cv2.polylines(canvas, [int_pts], True, edge_color, 1, cv2.LINE_AA)

        # glow
        cv2.fillPoly(glow_canvas, [int_pts], color_outer, cv2.LINE_AA)

    # ── calyx / sepal (small green cup under petals) ──
    def draw_calyx(self, canvas, cx, cy, bloom):
        """Small green cup visible at the base of the tulip head."""
        calyx_w = 18 + 10 * bloom
        calyx_h = 12 + 5 * bloom
        pts = np.array([
            [cx - int(calyx_w), cy],
            [cx - int(calyx_w * 0.6), cy + int(calyx_h)],
            [cx + int(calyx_w * 0.6), cy + int(calyx_h)],
            [cx + int(calyx_w), cy],
        ], dtype=np.int32)
        cv2.fillPoly(canvas, [pts], (20, 120, 35), cv2.LINE_AA)

    # ── flower head (full tulip) ─────────────
    def draw_flower_head(self, canvas, tip_x, tip_y, bloom):
        """
        Draw a tulip head that transitions from a tight closed cup
        to a fully open flower.
        bloom 0.0 → closed red bud  (reference image 1)
        bloom 1.0 → open red tulip with yellow center (reference image 2)
        """
        # petal dimensions scale with bloom
        pw = 22 + 28 * bloom       # petal half-width
        ph = 55 + 25 * bloom       # petal height

        glow_layer = np.zeros_like(canvas)

        # calyx (green base)
        self.draw_calyx(canvas, tip_x, tip_y, bloom)

        # ── outer layer: 3 petals at 0°, 120°, 240° ──
        # deep red → bright red gradient
        outer_dark = (0, 15, 200)     # BGR dark red (#c80f00)
        outer_light = (30, 50, 230)   # BGR lighter red-orange base
        for angle in [0, 120, 240]:
            self._draw_tulip_petal(
                canvas, tip_x, tip_y, angle,
                pw, ph, bloom,
                outer_dark, outer_light, glow_layer
            )

        # ── inner layer: 3 petals at 60°, 180°, 300° (slightly smaller) ──
        inner_dark = (10, 25, 215)    # slightly brighter red
        inner_light = (40, 65, 240)
        inner_pw = pw * 0.88
        inner_ph = ph * 0.90
        for angle in [60, 180, 300]:
            self._draw_tulip_petal(
                canvas, tip_x, tip_y, angle,
                inner_pw, inner_ph, bloom,
                inner_dark, inner_light, glow_layer, is_inner=True
            )

        # apply petal glow
        cv2.addWeighted(canvas, 1.0, glow_layer, 0.18, 0, canvas)

        # ── petal vein details (subtle lines on each petal) ──
        if bloom > 0.3:
            self._draw_petal_veins(canvas, tip_x, tip_y, pw, ph, bloom)

    def _draw_petal_veins(self, canvas, cx, cy, pw, ph, bloom):
        """Subtle vein lines running up each petal for realism."""
        tilt_max = math.radians(55)
        tilt = tilt_max * bloom * bloom
        vein_color = (15, 35, 175)  # darker red vein
        for angle in [0, 60, 120, 180, 240, 300]:
            rad = math.radians(angle)
            spread_r = pw * 0.15 * bloom
            ox = cx + math.sin(rad) * spread_r
            oy = cy - math.cos(rad) * spread_r
            cos_a = math.cos(rad + tilt)
            sin_a = math.sin(rad + tilt)
            # draw 1-2 vein lines
            vein_h = ph * 0.7
            for vx_off in [-pw * 0.12, pw * 0.12]:
                pts = []
                for t in np.linspace(0, 1, 12):
                    lx = vx_off * (1 - t * 0.3)
                    ly = -vein_h * t
                    rx = lx * cos_a - ly * sin_a + ox
                    ry = lx * sin_a + ly * cos_a + oy
                    pts.append((int(rx), int(ry)))
                for i in range(len(pts) - 1):
                    alpha = 0.3 + 0.4 * (i / len(pts))
                    cv2.line(canvas, pts[i], pts[i + 1], vein_color, 1, cv2.LINE_AA)

    # ── stamens (6 dark filaments + anthers like real tulip) ──
    def draw_stamens(self, canvas, tip_x, tip_y, bloom):
        if bloom <= 0.4:
            return
        t = self._now()
        stamen_progress = (bloom - 0.4) / 0.6  # 0 to 1
        # 6 stamens arranged around center
        stamen_len = 10 + 25 * stamen_progress
        filament_color = (40, 120, 60)     # dark olive/green filament
        anther_color = (20, 50, 30)        # dark brown/black anther tip
        anther_pollen = (50, 190, 200)     # yellow-brown pollen

        for i in range(6):
            angle = math.radians(i * 60 - 90 + math.sin(t * 0.5 + i) * 3)
            # filament curves slightly
            mid_x = int(tip_x + math.cos(angle) * stamen_len * 0.6)
            mid_y = int(tip_y + math.sin(angle) * stamen_len * 0.6)
            end_x = int(tip_x + math.cos(angle) * stamen_len)
            end_y = int(tip_y + math.sin(angle) * stamen_len)
            cv2.line(canvas, (tip_x, tip_y), (mid_x, mid_y),
                     filament_color, 1, cv2.LINE_AA)
            cv2.line(canvas, (mid_x, mid_y), (end_x, end_y),
                     filament_color, 1, cv2.LINE_AA)
            # anther (elongated dark tip)
            cv2.ellipse(canvas, (end_x, end_y), (3, 5),
                        math.degrees(angle), 0, 360, anther_color, -1, cv2.LINE_AA)
            # pollen highlight
            cv2.ellipse(canvas, (end_x, end_y), (2, 3),
                        math.degrees(angle), 0, 360, anther_pollen, -1, cv2.LINE_AA)

        # central pistil (dark green center column)
        pistil_len = int(6 + 8 * stamen_progress)
        cv2.line(canvas, (tip_x, tip_y), (tip_x, tip_y - pistil_len),
                 (20, 80, 30), 2, cv2.LINE_AA)
        # stigma (3-lobed top)
        for dx in [-3, 0, 3]:
            cv2.circle(canvas, (tip_x + dx, tip_y - pistil_len),
                       2, (30, 100, 40), -1, cv2.LINE_AA)

    # ── flower centre (yellow disc visible when open) ──
    def draw_flower_center(self, canvas, tip_x, tip_y, bloom):
        if bloom < 0.3:
            return
        visibility = (bloom - 0.3) / 0.7  # 0 to 1
        r = int((4 + 12 * bloom) * visibility)
        if r < 1:
            return
        # yellow-green centre like real tulip
        # glow halo (warm yellow)
        glow = np.zeros_like(canvas)
        cv2.circle(glow, (tip_x, tip_y), r + 12,
                   (40, 160, 200), -1, cv2.LINE_AA)
        cv2.addWeighted(canvas, 1.0, glow, 0.25 * visibility, 0, canvas)
        # main yellow disc
        cv2.circle(canvas, (tip_x, tip_y), r,
                   (60, 210, 230), -1, cv2.LINE_AA)  # warm yellow BGR
        # darker ring
        cv2.circle(canvas, (tip_x, tip_y), r,
                   (30, 140, 180), 1, cv2.LINE_AA)
        # tiny dark center
        cv2.circle(canvas, (tip_x, tip_y), max(1, r // 3),
                   (15, 50, 30), -1, cv2.LINE_AA)

    # ── particles (pollen / sparkle) ─────────
    def draw_particles(self, canvas, tip_x, tip_y, bloom):
        if bloom <= 0.55:
            return
        t = self._now()
        for i, p in enumerate(self.particles):
            a = p["angle"] + t * p["speed"]
            orbit_r = 50 + 25 * math.sin(t + p["phase"])
            px = int(tip_x + math.cos(a) * orbit_r)
            py = int(tip_y + math.sin(a) * orbit_r)
            sz = int(2 + 2 * (0.5 + 0.5 * math.sin(t * 2 + p["phase"])))
            # golden pollen particles
            col = (100, 220, 255)   # warm gold BGR
            cv2.circle(canvas, (px, py), sz, col, -1, cv2.LINE_AA)
            cv2.circle(canvas, (px, py), sz + 2, (60, 160, 220), 1, cv2.LINE_AA)

    # ── pinch indicator lines ────────────────
    def draw_pinch_indicator(self, canvas, thumb, index, is_left, dist):
        if thumb is None or index is None:
            return
        color = (255, 160, 60) if is_left else (60, 140, 255)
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
            self.draw_branches(canvas, 5, self.base_x, self.base_y,
                               math.pi / 2 + 0.5, branch_len * 0.8, 2.5, t)
            self.draw_branches(canvas, 5, self.base_x, self.base_y,
                               math.pi / 2 - 0.5, branch_len * 0.8, 2.5, t)

        # stem
        stem_tip = self.draw_stem(canvas, grow)

        # leaves
        self.draw_leaf(canvas, stem_base, stem_tip, grow, -1)
        self.draw_leaf(canvas, stem_base, stem_tip, grow, 1)

        # tulip head (only when stem is tall enough)
        if grow > 0.65:
            self.draw_flower_head(canvas, stem_tip[0], stem_tip[1], bloom)
            self.draw_flower_center(canvas, stem_tip[0], stem_tip[1], bloom)
            self.draw_stamens(canvas, stem_tip[0], stem_tip[1], bloom)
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

    renderer = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        H, W, _ = frame.shape

        if renderer is None:
            renderer = FlowerRenderer(W // 2, H - 30, H, W)

        # darken feed for dramatic look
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
                label = hand_info.classification[0].label
                dist, thumb_pt, index_pt = get_pinch_distance(
                    hand_landmarks, W, H)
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

        # pinch indicators
        renderer.draw_pinch_indicator(overlay, left_thumb, left_index,
                                       True, left_dist)
        renderer.draw_pinch_indicator(overlay, right_thumb, right_index,
                                       False, right_dist)

        # finger tracking dots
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

        cv2.imshow("Tulip Gesture Flower", output)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    hands.close()


if __name__ == "__main__":
    main()
