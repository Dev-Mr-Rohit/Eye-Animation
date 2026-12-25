"""ASCII eye animation.  Run:  python eye.py photo.png

Keys: SPACE pause | B blink | D double blink | G eye movement on/off
      H head movement on/off | C look at the camera
      +/- detail  | O open photo | R select region | E mark eyelids
      A reset to automatic | S save frame | Q / Esc quit
"""
import functools
import json
import os
import random
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

WIN = "ASCII Eyes"
CHARS = " .'`^,:;-~+_<>i!lI?][}{1)(|/tfjrxnuvczXYUJCLQ0OZmwqpdbkhao*#MW&8%B@$"

# Eyelid outlines for the reference photo, in a 1340x804 view of its eye band.
# 8 points each: left corner, 3 upper, right corner, 3 lower (right to left).
REFERENCE_EYES = [
    [(250, 422), (320, 388), (420, 372), (515, 405), (598, 484), (520, 512), (420, 516), (320, 484)],
    [(962, 490), (1035, 440), (1135, 405), (1210, 415), (1250, 452), (1215, 500), (1140, 516), (1040, 505)],
]


def load_photo(path):
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2GRAY)


def auto_region(gray):
    """Trim black borders, then zoom to the eyes if this is a whole face."""
    lit = gray > 25
    rows = np.where(lit.mean(1) > 0.3)[0]
    cols = np.where(lit.mean(0) > 0.1)[0]
    if len(rows) == 0 or len(cols) == 0:
        return (0, 0, gray.shape[1], gray.shape[0])
    x, y, w, h = cols[0], rows[0], cols[-1] - cols[0] + 1, rows[-1] - rows[0] + 1
    if w / h < 1.4:  # not already a wide eye crop
        cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")
        found = cascade.detectMultiScale(gray, 1.1, 8, minSize=(20, 20))
        found = sorted(found, key=lambda e: -e[2])[:2]
        if len(found) == 2:
            x0 = min(e[0] for e in found)
            x1 = max(e[0] + e[2] for e in found)
            cy = sum(e[1] + e[3] / 2 for e in found) / 2
            rw = (x1 - x0) * 1.3
            rh = rw * 0.6
            x = max(0, int((x0 + x1 - rw) / 2))
            y = max(0, int(cy - rh * 0.55))
            w = min(int(rw), gray.shape[1] - x)
            h = min(int(rh), gray.shape[0] - y)
    return (int(x), int(y), int(w), int(h))


class Eyes:
    def __init__(self, path):
        self.path = path
        self.gray = load_photo(path)
        self.cfg_path = path + ".eyes.json"
        cfg = {}
        if os.path.exists(self.cfg_path):
            with open(self.cfg_path) as f:
                cfg = json.load(f)
        self.roi = tuple(cfg.get("roi") or auto_region(self.gray))
        self.prepare()
        h, w = self.img.shape
        if cfg.get("eyes"):
            self.eyes = [np.float32(e) * (w, h) for e in cfg["eyes"]]
        elif self.gray.shape == (597, 335):
            self.eyes = [np.float32(e) / (1340, 804) * (w, h) for e in REFERENCE_EYES]
        else:
            self.eyes = []  # press E to mark them

    def prepare(self):
        x, y, w, h = self.roi
        crop = self.gray[y:y + h, x:x + w]
        size = (1340, max(1, round(1340 * h / w)))
        img = cv2.resize(crop, size, interpolation=cv2.INTER_LANCZOS4)
        img = cv2.bilateralFilter(img, 7, 30, 7)
        local = cv2.createCLAHE(1.6, (8, 8)).apply(img)
        img = cv2.addWeighted(img, 0.6, local, 0.4, 0)
        soft = cv2.GaussianBlur(img, (0, 0), 4)
        self.img = cv2.addWeighted(img, 1.6, soft, -0.6, 0)

    def save_config(self):
        h, w = self.img.shape
        data = {"roi": list(self.roi),
                "eyes": [(e / (w, h)).tolist() for e in self.eyes]}
        with open(self.cfg_path, "w") as f:
            json.dump(data, f)

    def frame(self, blink=0.0, gaze=0.0):
        """blink: 0 open .. 1 closed.  gaze: -1 left .. 1 right."""
        h, w = self.img.shape
        X, Y = grid(h, w)
        xs, ys = X + np.float32(w / 2), Y + np.float32(h / 2)
        out = self.img

        if gaze and self.eyes:  # slide the eyeball inside the eyelids
            if getattr(self, "mask_for", None) is not self.eyes:
                self.shift = np.zeros_like(xs)
                for e in self.eyes:
                    mask = np.zeros((h, w), np.uint8)
                    cv2.fillPoly(mask, [e.astype(np.int32)], 255)
                    mask = cv2.GaussianBlur(mask, (0, 0), 6).astype(np.float32) / 255
                    self.shift += mask * np.float32(np.ptp(e[:, 0]) * 0.045)
                self.mask_for = self.eyes
            shift = self.shift * np.float32(gaze)
            out = cv2.remap(out, xs - shift, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

        if blink <= 0 or not self.eyes:
            return out

        map_y, lids = ys.copy(), []
        for e in self.eyes:
            upper = e[:5]
            lower = np.vstack([e[:1], e[:3:-1]])  # left corner -> right corner
            upper = upper[np.argsort(upper[:, 0])]
            lower = lower[np.argsort(lower[:, 0])]
            left, right = e[0, 0], e[4, 0]
            open_h = np.ptp(e[:, 1])
            pad = int((right - left) * 0.14)  # carries the eyeliner wings along
            columns = range(max(0, int(left) - pad), min(w, int(right) + pad))
            edge = []
            for x in columns:
                u = np.interp(x, upper[:, 0], upper[:, 1])
                lo = np.interp(x, lower[:, 0], lower[:, 1])
                fade = np.clip(1 - max(left - x, x - right, 0) / max(pad, 1), 0, 1)
                new_u = u + max(lo - u, 0) * blink * fade
                liner, top = open_h * 0.22, u - open_h * 0.8
                end = int(min(h - 1, new_u)) + 1
                rows = np.arange(max(0, int(top)), end)
                map_y[rows, x] = np.interp(rows, [top, new_u - liner, new_u],
                                           [top, u - liner, u])
                edge.append((x, new_u))
            lids.append((np.float32(edge), left, right, open_h))
        out = cv2.remap(out, xs, map_y, cv2.INTER_LINEAR).copy()

        if blink > 0.5:  # lashes fanning down from the closing lid
            strength = (blink - 0.5) * 2
            layer = out.copy()
            for edge, left, right, open_h in lids:
                rng = random.Random(int(left))  # same lashes every frame
                inside = edge[(edge[:, 0] >= left) & (edge[:, 0] <= right)]
                cv2.polylines(layer, [inside.astype(np.int32)], False, 18, 7, cv2.LINE_AA)
                mid = (left + right) / 2
                for x, y in inside[::5]:
                    side = (x - mid) / (right - left)
                    length = open_h * rng.uniform(0.18, 0.34)
                    t = np.linspace(0, 1, 6)
                    curve = np.c_[x + side * length * 1.3 * t,
                                  y + length * (t - 0.35 * t * t)]
                    cv2.polylines(layer, [curve.astype(np.int32)], False, 22, 2, cv2.LINE_AA)
            out = cv2.addWeighted(layer, strength, out, 1 - strength, 0)
        return out


class Ascii:
    def __init__(self, cols):
        self.cols = cols
        font = None
        for name in ("consola.ttf", "DejaVuSansMono.ttf", "Menlo.ttc", "cour.ttf"):
            try:
                font = ImageFont.truetype(name, 11)
                break
            except OSError:
                pass
        font = font or ImageFont.load_default()
        self.cw, self.ch = 6, 10
        glyphs = []
        for c in CHARS:
            tile = Image.new("L", (self.cw, self.ch))
            ImageDraw.Draw(tile).text((0, -1), c, 255, font=font)
            glyphs.append(np.array(tile, np.float32))
        atlas = np.stack(sorted(glyphs, key=np.sum))
        level = np.linspace(0, 1, 256, dtype=np.float32)
        chosen = atlas[(level ** 0.9 * (len(CHARS) - 1)).astype(int)]
        self.tiles = np.clip(chosen * (0.25 + 1.25 * level)[:, None, None], 0, 255).astype(np.uint8)

    def render(self, img):
        h, w = img.shape
        rows = round(self.cols * h / w * self.cw / self.ch)
        small = cv2.resize(img, (self.cols, rows), interpolation=cv2.INTER_AREA) / 255.0
        fade_x = np.clip(np.minimum(np.arange(self.cols), np.arange(self.cols)[::-1]) / 4, 0, 1)
        fade_y = np.clip(np.minimum(np.arange(rows), np.arange(rows)[::-1]) / 3, 0, 1)
        small *= np.outer(fade_y, fade_x)
        tiles = self.tiles[(small * 255 + 0.5).astype(np.uint8)]
        return tiles.transpose(0, 2, 1, 3).reshape(rows * self.ch, self.cols * self.cw)


def blink_curve(t):
    """Fast close, short hold, slower opening (about 0.33 s)."""
    return float(np.interp(t, [0, 0.05, 0.10, 0.15, 0.23, 0.33],
                           [0, 0.55, 1.0, 1.0, 0.45, 0]))


class Motion:
    """Soft random head poses, with the eyes leading each movement."""

    def __init__(self):
        self.pos, self.vel = np.zeros(3), np.zeros(3)  # roll (deg), yaw, pitch
        self.goal = np.zeros(3)
        self.gaze = self.glance = self.clock = self.arrive = 0.0
        self.next_pose = 1.5
        self.kind = "camera"

    def look_at_camera(self):
        self.kind, self.goal = "camera", np.zeros(3)
        self.glance, self.arrive = 0.0, self.clock
        self.next_pose = self.clock + random.uniform(2.5, 4.5)

    def new_pose(self):
        """Pick the next pose. Returns True if the move is big enough to blink."""
        before = self.goal.copy()
        if self.kind != "camera" and random.random() < 0.45:
            self.look_at_camera()
        else:
            kind = random.choice([k for k in ("tilt", "left", "right", "nod") if k != self.kind])
            roll, yaw, pitch = random.uniform(-1, 1), random.uniform(-0.25, 0.25), random.uniform(-0.3, 0.3)
            if kind == "tilt":
                roll = random.choice([-1, 1]) * random.uniform(2.5, 4.0)
            elif kind == "left":
                yaw = -random.uniform(0.6, 1.0)
            elif kind == "right":  # smaller, the left turn is the main one
                yaw = random.uniform(0.35, 0.65)
            else:
                pitch = random.choice([-1, 1]) * random.uniform(0.6, 1.0)
            self.kind, self.goal = kind, np.array([roll, yaw, pitch])
            self.glance = float(np.clip(yaw * 0.9 + random.uniform(-0.25, 0.25), -1, 1))
            self.arrive = self.clock + random.uniform(0.6, 1.1)
            self.next_pose = self.clock + random.uniform(2.2, 4.8)
        return np.abs(self.goal - before)[1] > 0.6

    def step(self, dt):
        """Advance by dt seconds. Returns (roll, yaw, pitch, gaze, blink_now)."""
        self.clock += dt
        blink_now = self.clock >= self.next_pose and self.new_pose()
        # critically damped spring: eases in and out without overshoot
        w = 2.4
        self.vel += (w * w * (self.goal - self.pos) - 2 * w * self.vel) * dt
        self.pos += self.vel * dt
        # eyes jump first, then come back to the viewer as the head arrives
        want = self.glance if self.clock < self.arrive else -0.4 * self.pos[1]
        self.gaze += (want - self.gaze) * (1 - np.exp(-11 * dt))
        t = self.clock  # tiny breathing sway that never quite repeats
        sway = np.array([0.35 * np.sin(t * 0.73) + 0.15 * np.sin(t * 1.31),
                         0.05 * np.sin(t * 0.47),
                         0.10 * np.sin(t * 1.57)])
        roll, yaw, pitch = self.pos + sway
        return roll, yaw, pitch, float(self.gaze), blink_now


@functools.lru_cache(maxsize=2)
def grid(h, w):
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return xs - w / 2, ys - h / 2


def move_head(img, roll, yaw, pitch):
    """One smooth inverse remap: tilt, slight 3D turn and nod."""
    h, w = img.shape
    X, Y = grid(h, w)
    a = np.float32(np.radians(roll))
    cos, sin, zoom = np.cos(a), np.sin(a), np.float32(1.08)  # zoom hides the edges
    X2 = X - np.float32(roll * 0.002 * w)  # the head leans into a tilt
    x = (cos * X2 + sin * Y) / zoom
    y = (-sin * X2 + cos * Y) / zoom
    nx, ny = x / (w / 2), y / (h / 2)
    depth = np.clip(1 - nx * nx, 0, 1)  # the nose moves more than the sides
    sx = x * (1 + np.float32(0.012 * pitch) * ny) - np.float32(yaw * 0.018 * w) * depth
    sy = y * (1 + np.float32(0.022 * yaw) * nx) - np.float32(pitch * 0.014 * h) * (0.5 + 0.5 * depth)
    sy -= np.float32(pitch * 0.008 * h)
    return cv2.remap(img, sx + w / 2, sy + h / 2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def ask_file():
    from tkinter import Tk, filedialog
    root = Tk()
    root.withdraw()
    path = filedialog.askopenfilename(filetypes=[("Images", "*.png *.jpg *.jpeg *.webp *.bmp")])
    root.destroy()
    return path


def select_region(eyes):
    view = cv2.cvtColor(eyes.gray, cv2.COLOR_GRAY2BGR)
    scale = min(1.0, 900 / view.shape[0])
    view = cv2.resize(view, None, fx=scale, fy=scale)
    x, y, w, h = cv2.selectROI("Drag box, press Enter", view, False)
    cv2.destroyWindow("Drag box, press Enter")
    if w > 10 and h > 10:
        eyes.roi = tuple(int(v / scale) for v in (x, y, w, h))
        eyes.prepare()
        eyes.eyes = []
        eyes.save_config()


def mark_eyelids(eyes):
    """Click 8 points per eye, clockwise from its left corner. Esc cancels."""
    name, pts = "Eyelids: 8 clicks per eye, clockwise from left corner", []
    cv2.namedWindow(name)
    cv2.setMouseCallback(name, lambda ev, x, y, *_: ev == cv2.EVENT_LBUTTONDOWN and pts.append((x, y)))
    while len(pts) < 16:
        view = cv2.cvtColor(eyes.img, cv2.COLOR_GRAY2BGR)
        for p in pts:
            cv2.circle(view, p, 4, (0, 255, 0), -1)
        cv2.imshow(name, view)
        if cv2.waitKey(20) == 27:
            break
    cv2.destroyWindow(name)
    if len(pts) == 16:
        eyes.eyes = [np.float32(pts[:8]), np.float32(pts[8:])]
        eyes.save_config()


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else ask_file()
    if not path:
        return
    eyes, art = Eyes(path), Ascii(224)
    paused, moving = False, True
    blinks, next_blink = [], time.time() + 1.5
    motion, head, pose = Motion(), True, (0.0, 0.0, 0.0)
    gaze, last = 0.0, time.time()

    while True:
        now = time.time()
        dt, last = min(now - last, 0.1), now
        if not paused:
            if now >= next_blink:
                blinks = [now, now + 0.42] if random.random() < 0.2 else [now]
                next_blink = now + random.uniform(2.5, 5.5)
            roll, yaw, pitch, gaze, blink_now = motion.step(dt)
            pose = (roll, yaw, pitch)
            if blink_now and not any(now - t < 0.8 for t in blinks):
                blinks = [now]
        blink = max([blink_curve(now - s) for s in blinks if 0 <= now - s <= 0.33], default=0)
        image = eyes.frame(blink, gaze if moving else 0)
        if head:
            image = move_head(image, *pose)
        picture = art.render(image)
        if not eyes.eyes:
            cv2.putText(picture, "Press E to mark eyelids", (20, 30), 0, 0.8, 255, 2)
        cv2.imshow(WIN, picture)

        spare = 1 / 30 - (time.time() - now)  # aim for 30 FPS
        key = cv2.waitKey(max(1, int(spare * 1000))) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord(" "):
            paused = not paused
        elif key == ord("b"):
            blinks = [now]
        elif key == ord("d"):
            blinks = [now, now + 0.42]
        elif key == ord("h"):
            head = not head
        elif key == ord("c"):
            motion.look_at_camera()
        elif key == ord("g"):
            moving = not moving
        elif key in (ord("+"), ord("=")):
            art = Ascii(min(320, art.cols + 16))
        elif key == ord("-"):
            art = Ascii(max(96, art.cols - 16))
        elif key == ord("o"):
            new = ask_file()
            if new:
                eyes = Eyes(new)
        elif key == ord("r"):
            select_region(eyes)
        elif key == ord("e"):
            mark_eyelids(eyes)
        elif key == ord("a"):
            if os.path.exists(eyes.cfg_path):
                os.remove(eyes.cfg_path)
            eyes = Eyes(eyes.path)
        elif key == ord("s"):
            cv2.imwrite("ascii_eyes.png", picture)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()