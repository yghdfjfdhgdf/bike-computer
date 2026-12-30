"""Bike computer for a stationary bike, using a camera pointed at the pedal.

Counts pedal turns from video, then shows distance, current speed, average
speed, max speed, cadence, riding time and a speed graph. Runs fully offline.
OpenCV reads the camera and tracks the pedal; pygame draws the window.

Run:
    python bike_computer.py              # last camera used (camera 0 the first time)
    python bike_computer.py --camera 1   # start on another camera
    python bike_computer.py --video ride.mp4
    python bike_computer.py --demo       # fake spinning pedal, to try it out (use Sticker mode)
    python bike_computer.py --selftest   # check the tracking maths, no window

Modes:
    Feet     finds your leg by itself (MediaPipe pose model) and follows one ankle
    Sticker  follows a bright sticker on the pedal; click it in the video first
    Zone     counts each time something passes through a box you drag

Everything is clickable. Keys too:
    SPACE  count one turn by hand     P  pause / resume
    M      next mode                  C  clear zone
    R      reset (press twice)        S  save ride
    [ ]    metres per pedal turn      - =  colour match
    F11    fullscreen                 Esc / Q  quit (saves the ride)

The ride is also saved every minute, and if the program ever crashes the ride
is saved first and the error goes into crash_log.txt.
"""

import argparse
import json
import math
import os
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
SETTINGS_FILE = HERE / "bike_settings.json"
RIDES_FILE = HERE / "bike_rides.json"
CRASH_LOG = HERE / "crash_log.txt"
AUTOSAVE_EVERY = 60     # seconds

TAU = 2 * math.pi
WORK_W = 160            # frames are shrunk to this width before tracking
MAX_CAMERAS = 6         # camera numbers 0..5 are checked
POSE_MODEL = HERE / "models" / "pose_landmarker_lite.task"
MODES = ("feet", "marker", "zone")

DEFAULTS = {"mpr": 6.0, "tol": 18, "mode": "feet", "box": None, "target": None, "camera": 0}


def load_json(path, default):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


def save_json(path, data):
    try:
        path.write_text(json.dumps(data, indent=2))
    except OSError as e:
        print(f"Could not save {path.name}: {e}")


def wrap_angle(d):
    return (d + math.pi) % TAU - math.pi


def fmt_time(s):
    s = int(s)
    h, m, x = s // 3600, s % 3600 // 60, s % 60
    return f"{h}:{m:02d}:{x:02d}" if h else f"{m}:{x:02d}"


# ====================================================================
#  Ride stats and pedal tracking (no GUI code in here)
# ====================================================================

class Ride:
    """Pedal turns and the stats worked out from them."""

    def __init__(self):
        self.revs = 0
        self.times = []         # timestamps of recent turns
        self.started = False
        self.moving = 0.0       # seconds spent pedalling
        self.max_speed = 0.0
        self.series = []        # (riding seconds, km/h) every 2 s
        self.next_sample = 0.0
        self.saved = False
        self.gap_time = 0.0     # time covered by gaps between back-to-back turns
        self.gap_revs = 0       # turns that ended those gaps

    def add_rev(self, t):
        self.started = True
        self.saved = False
        self.revs += 1
        if self.times and 0 < t - self.times[-1] < 3:   # still pedalling, not a restart
            self.gap_time += t - self.times[-1]
            self.gap_revs += 1
        self.times.append(t)
        del self.times[:-20]

    def cadence(self, t):
        ts = [x for x in self.times if 0 <= t - x < 8]
        if len(ts) < 2:
            return 0.0
        recent = ts[-5:]
        interval = (recent[-1] - recent[0]) / (len(recent) - 1)
        if interval <= 0 or t - recent[-1] > max(2.5, interval * 2.2):
            return 0.0
        return 60.0 / interval

    def tick(self, dt, rpm, speed):
        if not self.started:
            return
        if rpm > 0:
            self.moving += dt
        self.max_speed = max(self.max_speed, speed)
        if self.moving >= self.next_sample and rpm > 0:
            self.series.append((self.moving, speed))
            self.next_sample += 2

    def km(self, mpr):
        return self.revs * mpr / 1000

    def avg(self, mpr):
        # distance per second of pedalling, using only turns that followed another turn
        return self.gap_revs * mpr * 3.6 / self.gap_time if self.gap_time > 1 else 0.0

    def avg_cadence(self):
        return self.gap_revs * 60 / self.gap_time if self.gap_time > 1 else 0.0


class CircleCounter:
    """Counts laps of a point going round a circle: a sticker, a pedal or an ankle."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.pts = []           # (t, x, y), last 2.5 s
        self.last_ang = None
        self.total = 0.0        # radians turned, signed
        self.revs = 0
        self.centre = None      # (cx, cy, rx, ry)

    def lost(self):
        self.last_ang = None

    def update(self, x, y, t, w, paused):
        """x, y in pixels of a frame `w` wide. Returns how many new laps finished."""
        self.pts.append((t, x, y))
        while self.pts and t - self.pts[0][0] > 2.5:
            self.pts.pop(0)
        px = [p[1] for p in self.pts]
        py = [p[2] for p in self.pts]
        rx, ry = (max(px) - min(px)) / 2, (max(py) - min(py)) / 2
        self.centre = ((max(px) + min(px)) / 2, (max(py) + min(py)) / 2, rx, ry)
        if max(rx, ry) < w * 0.04 or paused:   # not moving round a circle
            self.last_ang = None
            return 0
        ang = math.atan2((y - self.centre[1]) / max(ry, 1), (x - self.centre[0]) / max(rx, 1))
        if self.last_ang is not None:
            d = wrap_angle(ang - self.last_ang)
            if abs(d) < 1.8:                   # ignore jumps from glitches
                self.total += d
        self.last_ang = ang
        new = int(abs(self.total) // TAU) - self.revs
        if new > 0:
            self.revs += new
            return new
        return 0


class Tracker:
    """Turns video frames (or pose results) into pedal turns."""

    def __init__(self, settings):
        self.s = settings
        self.reset()

    def reset(self):
        self.circle = CircleCounter()
        self.feet = {"L": CircleCounter(), "R": CircleCounter()}
        self.vis = {"L": [], "R": []}
        self.primary = "R"
        self.legs = None
        self.found = None
        self.lum = []
        self.armed = False
        self.last_pass = -1e9
        self.signal = 0.0

    @property
    def active(self):
        """The circle being counted right now."""
        return self.feet[self.primary] if self.s["mode"] == "feet" else self.circle

    def lost(self):
        self.circle.lost()
        for c in self.feet.values():
            c.lost()

    def zone_px(self, w, h):
        b = self.s["box"]
        if not b:
            return 0, 0, w, h
        x0, y0 = int(b[0] * w), int(b[1] * h)
        x1, y1 = math.ceil((b[0] + b[2]) * w), math.ceil((b[1] + b[3]) * h)
        return x0, y0, max(x1, x0 + 1), max(y1, y0 + 1)

    def update(self, small, t, paused):
        """Process one shrunk BGR frame. Returns how many new turns were seen."""
        if self.s["mode"] == "marker":
            return self._marker(small, t, paused)
        if self.s["mode"] == "zone":
            return self._zone(small, t, paused)
        return 0                                  # feet mode is fed by update_feet

    def update_feet(self, legs, t, paused, w, h):
        """legs: {"L"/"R": [hip, knee, ankle, heel, toe] as (x, y, visibility) 0-1}, or None.
        Follows the ankle of whichever leg the camera sees best."""
        self.legs, self.found = legs, None
        if not legs:
            self.signal = 0
            self.lost()
            return 0
        new = {}
        for side, counter in self.feet.items():
            ax, ay, vis = legs[side][2]
            v = self.vis[side]
            v.append((t, vis))
            while v and t - v[0][0] > 2:
                v.pop(0)
            if vis < 0.5:
                counter.lost()
                new[side] = 0
            else:
                new[side] = counter.update(ax * w, ay * h, t, w, paused)
        seen = {side: sum(x for _, x in v) / len(v) for side, v in self.vis.items()}
        other = "L" if self.primary == "R" else "R"
        if seen[other] > seen[self.primary] + 0.15:
            self.primary = other
        ax, ay, vis = legs[self.primary][2]
        self.signal = vis
        if vis >= 0.5:
            self.found = (ax * w, ay * h)
        return new[self.primary]

    def _marker(self, small, t, paused):
        self.found = None
        target = self.s["target"]
        if not target:
            self.signal = 0
            return 0
        h, w = small.shape[:2]
        x0, y0, x1, y1 = self.zone_px(w, h)
        hsv = cv2.cvtColor(small[y0:y1, x0:x1], cv2.COLOR_BGR2HSV).astype(np.int16)
        th, ts, tv = target
        hue = hsv[..., 0] * 2                       # OpenCV hue is 0-179
        dh = np.abs(hue - th) % 360
        dh = np.minimum(dh, 360 - dh)
        mask = (dh < self.s["tol"]) \
            & (hsv[..., 1] > max(0.25, ts * 0.5) * 255) \
            & (hsv[..., 2] > max(0.15, tv * 0.4) * 255)
        ys, xs = np.nonzero(mask)
        n = len(xs)
        self.signal = min(1.0, n / 40)
        if n < 4:
            self.circle.lost()
            return 0
        cx, cy = xs.mean() + x0, ys.mean() + y0
        self.found = (cx, cy)
        return self.circle.update(cx, cy, t, w, paused)

    def _zone(self, small, t, paused):
        if not self.s["box"]:
            self.signal = 0
            return 0
        h, w = small.shape[:2]
        x0, y0, x1, y1 = self.zone_px(w, h)
        gray = cv2.cvtColor(small[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        level = float(gray.mean())
        self.lum.append((t, level))
        while self.lum and t - self.lum[0][0] > 4:
            self.lum.pop(0)
        vals = [v for _, v in self.lum]
        lo, hi = min(vals), max(vals)
        span = hi - lo
        f = (level - lo) / span if span > 0 else 0
        self.signal = 0 if span < 4 else f
        if span < 4 or paused:
            return 0
        if f < 0.35:
            self.armed = True
        elif f > 0.65 and self.armed and t - self.last_pass > 0.25:
            self.armed = False
            self.last_pass = t
            return 1
        return 0


def pick_colour(small, nx, ny):
    """Average HSV (hue in degrees, sat/val 0-1) of a 5x5 patch."""
    h, w = small.shape[:2]
    x, y = min(w - 1, int(nx * w)), min(h - 1, int(ny * h))
    patch = small[max(0, y - 2):y + 3, max(0, x - 2):x + 3]
    b, g, r = patch.reshape(-1, 3).mean(axis=0)
    hsv = cv2.cvtColor(np.uint8([[[b, g, r]]]), cv2.COLOR_BGR2HSV)[0, 0]
    return [int(hsv[0]) * 2, float(hsv[1]) / 255, float(hsv[2]) / 255]


# ====================================================================
#  Video sources (each runs in its own thread so the window stays smooth)
# ====================================================================

def open_camera(index):
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW) if hasattr(cv2, "CAP_DSHOW") else cv2.VideoCapture(index)
    if not cap.isOpened():
        cap.release()
        return None
    return cap


def find_cameras(skip=None):
    """Camera numbers that open and give a frame. `skip` is one already in use."""
    found = []
    for i in range(MAX_CAMERAS):
        if i == skip:
            found.append(i)
            continue
        cap = open_camera(i)
        if cap is not None:
            ok, _ = cap.read()
            cap.release()
            if ok:
                found.append(i)
    return found


class Demo:
    """A fake spinning pedal, so the program can be tried without a bike."""

    def __init__(self):
        self.a = 0.0
        self.t = 0.0

    def read(self, dt):
        self.t += dt
        rpm = 0 if self.t % 40 < 4 else 75 + 15 * math.sin(self.t / 6)
        self.a += rpm / 60 * TAU * dt
        img = np.full((480, 640, 3), (71, 63, 58), np.uint8)
        img[340:] = (44, 38, 34)
        cv2.line(img, (120, 80), (320, 260), (187, 170, 170), 20, cv2.LINE_AA)
        cv2.line(img, (320, 260), (500, 120), (187, 170, 170), 20, cv2.LINE_AA)
        px, py = int(320 + 120 * math.cos(self.a)), int(260 + 90 * math.sin(self.a))
        cv2.line(img, (320, 260), (px, py), (218, 211, 207), 16, cv2.LINE_AA)
        cv2.rectangle(img, (px - 36, py - 12), (px + 36, py + 12), (17, 17, 17), -1)
        cv2.circle(img, (px, py), 18, (26, 122, 255), -1, cv2.LINE_AA)
        cv2.circle(img, (320, 260), 28, (119, 119, 119), -1, cv2.LINE_AA)
        return img


class Source(threading.Thread):
    """Reads frames from a camera, a video file or the demo, keeping only the newest."""

    def __init__(self, kind, arg=None):
        super().__init__(daemon=True)
        self.kind, self.arg = kind, arg
        self.lock = threading.Lock()
        self.frame, self.t, self.count = None, 0.0, 0
        self.error = None
        self.ready = False
        self.stopping = False
        self.start()

    @property
    def name(self):
        if self.kind == "camera":
            return f"Camera {self.arg}"
        if self.kind == "video":
            return Path(self.arg).name
        return "Demo"

    def _push(self, frame, t):
        with self.lock:
            self.frame, self.t = frame, t
            self.count += 1
        self.ready = True

    def latest(self):
        with self.lock:
            return self.frame, self.t, self.count

    def stop(self):
        self.stopping = True

    def run(self):
        try:
            if self.kind == "demo":
                demo, step = Demo(), 1 / 30
                while not self.stopping:
                    self._push(demo.read(step), time.monotonic())
                    time.sleep(step)
                return
            if self.kind == "camera":
                cap = open_camera(self.arg)
                if cap is None:
                    self.error = f"Camera {self.arg} would not open"
                    return
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                fails = 0
                while not self.stopping:
                    ok, frame = cap.read()
                    if ok:
                        fails = 0
                        self._push(frame, time.monotonic())
                    else:
                        fails += 1
                        if fails > 30:
                            self.error = f"Camera {self.arg} stopped sending pictures"
                            break
                        time.sleep(0.03)
                cap.release()
                return
            # video file: play at real speed and loop, with time that keeps counting up
            cap = cv2.VideoCapture(self.arg)
            if not cap.isOpened():
                self.error = "Could not open that video"
                return
            fps = cap.get(cv2.CAP_PROP_FPS) or 30
            offset, last_media, next_due = 0.0, 0.0, time.monotonic()
            while not self.stopping:
                ok, frame = cap.read()
                if not ok:
                    offset += last_media + 1 / fps
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                last_media = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
                self._push(frame, offset + last_media)
                next_due += 1 / fps
                time.sleep(max(0, next_due - time.monotonic()))
            cap.release()
        except Exception as e:      # keep the window alive whatever the camera does
            self.error = f"{self.name}: {e}"


class PoseWorker(threading.Thread):
    """Runs MediaPipe's pose model on the newest frame, in the background."""

    LEG = {"L": (23, 25, 27, 29, 31), "R": (24, 26, 28, 30, 32)}   # hip, knee, ankle, heel, toe

    def __init__(self, model):
        super().__init__(daemon=True)
        self.model = Path(model)
        self.cv = threading.Condition()
        self.job = None
        self.result, self.count = None, 0
        self.error = None
        self.ready = False
        self.stopping = False
        self.start()

    def submit(self, frame, t):
        with self.cv:
            self.job = (frame, t)
            self.cv.notify()

    def latest(self):
        with self.cv:
            return self.result, self.count

    def stop(self):
        with self.cv:
            self.stopping = True
            self.cv.notify()

    def run(self):
        if not self.model.exists():
            self.error = f"Pose model missing: put pose_landmarker_lite.task in {self.model.parent.name}/"
            return
        try:
            os.environ.setdefault("GLOG_minloglevel", "2")
            import mediapipe as mp
            from mediapipe.tasks.python import BaseOptions, vision
            opts = vision.PoseLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(self.model)),
                running_mode=vision.RunningMode.VIDEO, num_poses=1,
                min_pose_detection_confidence=0.5, min_tracking_confidence=0.5)
            marker = vision.PoseLandmarker.create_from_options(opts)
        except ImportError:
            self.error = "MediaPipe isn't installed. Run: pip install mediapipe"
            return
        except Exception as e:
            self.error = f"Pose model would not load: {e}"
            return
        self.ready = True
        last_ms = -1
        while True:
            with self.cv:
                while self.job is None and not self.stopping:
                    self.cv.wait(0.5)
                if self.stopping:
                    break
                frame, t = self.job
                self.job = None
            ms = max(last_ms + 1, int(time.monotonic() * 1000))   # must keep going up
            last_ms = ms
            rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            try:
                res = marker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ms)
            except Exception as e:
                self.error = f"Pose tracking stopped: {e}"
                break
            legs = None
            if res.pose_landmarks:
                p = res.pose_landmarks[0]
                legs = {side: [(p[i].x, p[i].y, 1.0 if p[i].visibility is None else p[i].visibility)
                               for i in idx] for side, idx in self.LEG.items()}
            with self.cv:
                self.result = (t, legs)
                self.count += 1
        marker.close()


# ====================================================================
#  The window
# ====================================================================

import pygame               # noqa: E402  (after the parts the self-test uses)
import pygame.gfxdraw       # noqa: E402

W, H = 1280, 800
BG = (14, 20, 32)
CARD = (22, 32, 51)
CARD_HI = (30, 43, 68)
LINE = (37, 51, 80)
INK = (238, 243, 251)
DIM = (147, 163, 191)
ACC = (46, 230, 214)
ACC_DARK = (4, 32, 29)
HOT = (255, 90, 78)

VID = pygame.Rect(24, 80, 640, 480)
RX, RW = 688, 568          # right column


def load_font(size, names=("bahnschrift", "segoeui", "arial")):
    for n in names:
        path = pygame.font.match_font(n)
        if path:
            return pygame.font.Font(path, size)
    return pygame.font.Font(None, size)


class UI:
    """Tiny immediate-mode helpers: draw a control and learn if it was clicked."""

    def __init__(self, screen):
        self.screen = screen
        self.click = None
        self.mouse = (0, 0)
        num = ("bahnschrift", "segoeui", "arial")
        txt = ("segoeui", "arial")
        self.f_huge = load_font(150, num)
        self.f_big = load_font(46, num)
        self.f_mid = load_font(30, num)
        self.f_title = load_font(34, ("segoeuisemibold",) + txt)
        self.f_btn = load_font(18, ("segoeuisemibold",) + txt)
        self.f_lab = load_font(16, txt)
        self.f_small = load_font(14, txt)

    def text(self, s, font, colour, pos, anchor="topleft"):
        img = font.render(str(s), True, colour)
        r = img.get_rect(**{anchor: pos})
        self.screen.blit(img, r)
        return r

    def card(self, rect, colour=CARD, radius=16):
        pygame.draw.rect(self.screen, colour, rect, border_radius=radius)

    def take_click(self, rect):
        if self.click and pygame.Rect(rect).collidepoint(self.click):
            self.click = None
            return True
        return False

    def button(self, rect, label, active=False, primary=False, enabled=True, base=CARD, font=None):
        rect = pygame.Rect(rect)
        hover = enabled and rect.collidepoint(self.mouse)
        if active or primary:
            bg, fg = ACC, ACC_DARK
        else:
            bg, fg = (CARD_HI if hover else base), (INK if enabled else DIM)
        pygame.draw.rect(self.screen, bg, rect, border_radius=12)
        if hover and not (active or primary):
            pygame.draw.rect(self.screen, ACC, rect, 2, border_radius=12)
        self.text(label, font or self.f_btn, fg, rect.center, "center")
        return enabled and self.take_click(rect)


def aa_poly(surf, pts, colour):
    if len(pts) > 2:
        pygame.gfxdraw.filled_polygon(surf, pts, colour)
        pygame.gfxdraw.aapolygon(surf, pts, colour)


def ring(surf, centre, r, width, start, end, colour, steps=90):
    """Thick, smooth arc from angle start to end (radians, 0 = right, clockwise on screen)."""
    if end - start < 0.001:
        return
    n = max(2, int(steps * (end - start) / TAU) + 2)
    angs = [start + (end - start) * i / (n - 1) for i in range(n)]
    cx, cy = centre
    outer = [(cx + r * math.cos(a), cy + r * math.sin(a)) for a in angs]
    inner = [(cx + (r - width) * math.cos(a), cy + (r - width) * math.sin(a)) for a in reversed(angs)]
    aa_poly(surf, outer + inner, colour)
    for a in (start, end):        # round the ends
        mx, my = cx + (r - width / 2) * math.cos(a), cy + (r - width / 2) * math.sin(a)
        pygame.gfxdraw.filled_circle(surf, int(mx), int(my), int(width / 2), colour)
        pygame.gfxdraw.aacircle(surf, int(mx), int(my), int(width / 2), colour)


class App:
    def __init__(self, args):
        self.s = {**DEFAULTS, **load_json(SETTINGS_FILE, {})}
        if args.mpr:
            self.s["mpr"] = args.mpr
        if args.camera is not None:
            self.s["camera"] = args.camera
        self.tracker = Tracker(self.s)
        self.ride = Ride()
        self.rides = load_json(RIDES_FILE, [])
        self.paused = False
        self.reset_armed = 0.0
        self.drag = None
        self.small = None
        self.flash, self.flash_until = "", 0.0
        self.cam_menu = False
        self.cameras = None          # filled in by a background search
        self.searching = False
        self.source = None
        self.seen = 0
        self.pose = None
        self.pose_seen = 0
        self.last_t = None
        self.t = time.monotonic()
        self.video_surf = None
        self.fit = VID.copy()        # where the picture sits inside VID

        pygame.init()
        pygame.display.set_caption("Bike computer")
        self.screen = pygame.display.set_mode((W, H), pygame.RESIZABLE | pygame.SCALED)
        self.ui = UI(self.screen)
        self.clock = pygame.time.Clock()
        self.round_mask = pygame.Surface(VID.size, pygame.SRCALPHA)
        pygame.draw.rect(self.round_mask, (255, 255, 255, 255), self.round_mask.get_rect(), border_radius=16)

        if args.demo:
            self.use("demo")
        elif args.video:
            self.use("video", args.video)
        else:
            self.use("camera", self.s["camera"])
        self.search_cameras()
        if self.s["mode"] == "feet":
            self.start_pose()

    # ---------- sources ----------
    def use(self, kind, arg=None):
        if self.source:
            self.source.stop()
        self.source = Source(kind, arg)
        self.seen = 0
        self.last_t = None
        self.video_surf = None
        self.small = None
        self.tracker.reset()
        self.ride.times.clear()      # old timestamps belong to the old clock
        if kind == "camera":
            self.s["camera"] = arg
            self.save_settings()
        if kind == "demo" and not self.s["target"]:
            self.s["target"] = [24, 0.9, 1.0]

    def search_cameras(self):
        if self.searching:
            return
        self.searching = True

        def work():
            skip = self.source.arg if self.source and self.source.kind == "camera" else None
            self.cameras = find_cameras(skip)
            self.searching = False
        threading.Thread(target=work, daemon=True).start()

    def pick_video(self):
        try:
            import tkinter
            from tkinter import filedialog
            root = tkinter.Tk()
            root.withdraw()
            root.attributes("-topmost", True)
            path = filedialog.askopenfilename(
                title="Choose a video of the pedal",
                filetypes=[("Videos", "*.mp4 *.mov *.avi *.mkv *.webm *.m4v"), ("All files", "*.*")])
            root.destroy()
        except Exception as e:
            self.say(f"Could not open the file picker: {e}")
            return
        if path:
            self.use("video", path)

    # ---------- helpers ----------
    def save_settings(self):
        save_json(SETTINGS_FILE, self.s)

    def say(self, msg, secs=2.5):
        self.flash, self.flash_until = msg, time.monotonic() + secs

    def set_mode(self, mode):
        self.s["mode"] = mode
        self.tracker.reset()
        self.save_settings()
        if mode == "feet":
            self.start_pose()

    def start_pose(self):
        if self.pose is None:
            self.pose = PoseWorker(POSE_MODEL)

    def toggle_pause(self):
        self.paused = not self.paused
        self.tracker.lost()

    def reset(self):
        if time.monotonic() - self.reset_armed < 3:
            self.ride = Ride()
            self.tracker.reset()
            self.reset_armed = 0
            self.say("Ride reset")
        else:
            self.reset_armed = time.monotonic()
            self.say("Press Reset again to clear this ride", 3)

    def step(self, key, delta, lo, hi):
        self.s[key] = round(min(hi, max(lo, self.s[key] + delta)), 1)
        self.save_settings()

    def save_ride(self, quiet=False):
        """Write this ride to the rides file. Saving again updates the same entry."""
        r = self.ride
        if not r.revs:
            if not quiet:
                self.say("Nothing to save yet")
            return
        if r.saved:
            if not quiet:
                self.say("Already saved")
            return
        if not getattr(r, "id", None):
            r.id = datetime.now().strftime("%Y%m%d-%H%M%S")
        record = {
            "id": r.id,
            "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "time_s": round(r.moving), "km": round(r.km(self.s["mpr"]), 3),
            "avg_kmh": round(r.avg(self.s["mpr"]), 1), "max_kmh": round(r.max_speed, 1),
            "revs": r.revs, "m_per_turn": self.s["mpr"],
        }
        for i, old in enumerate(self.rides):
            if old.get("id") == r.id:
                record["date"] = old["date"]          # keep when the ride started
                self.rides[i] = record
                break
        else:
            self.rides.insert(0, record)
        save_json(RIDES_FILE, self.rides)
        r.saved = True
        if not quiet:
            self.say("Ride saved")

    def to_norm(self, pos):
        f = self.fit
        return (min(max((pos[0] - f.x) / f.w, 0), 1), min(max((pos[1] - f.y) / f.h, 0), 1))

    def from_norm(self, nx, ny):
        f = self.fit
        return int(f.x + nx * f.w), int(f.y + ny * f.h)

    # ---------- per frame ----------
    def process_video(self):
        frame, t, count = self.source.latest()
        if frame is None or count == self.seen:
            return
        self.seen = count
        self.t = t
        h, w = frame.shape[:2]
        self.small = cv2.resize(frame, (WORK_W, max(1, round(WORK_W * h / w))), interpolation=cv2.INTER_AREA)
        if self.s["mode"] == "feet":
            self.start_pose()
            self.pose.submit(frame, t)
        for _ in range(self.tracker.update(self.small, t, self.paused)):
            self.ride.add_rev(t)
        dt = 0 if self.last_t is None else min(0.5, max(0, t - self.last_t))
        self.last_t = t
        rpm = self.ride.cadence(t)
        if not self.paused:
            self.ride.tick(dt, rpm, rpm * self.s["mpr"] * 0.06)

        # picture for the screen: fit inside VID, rounded corners
        scale = min(VID.w / w, VID.h / h)
        dw, dh = int(w * scale), int(h * scale)
        rgb = cv2.cvtColor(cv2.resize(frame, (dw, dh)), cv2.COLOR_BGR2RGB)
        pic = pygame.image.frombuffer(rgb.tobytes(), (dw, dh), "RGB")
        surf = pygame.Surface(VID.size, pygame.SRCALPHA)
        surf.fill((0, 0, 0, 255))
        ox, oy = (VID.w - dw) // 2, (VID.h - dh) // 2
        surf.blit(pic, (ox, oy))
        surf.blit(self.round_mask, (0, 0), special_flags=pygame.BLEND_RGBA_MIN)
        self.video_surf = surf
        self.fit = pygame.Rect(VID.x + ox, VID.y + oy, dw, dh)

    def process_pose(self):
        if self.s["mode"] != "feet" or self.pose is None or self.small is None:
            return
        res, count = self.pose.latest()
        if res is None or count == self.pose_seen:
            return
        self.pose_seen = count
        t, legs = res
        h, w = self.small.shape[:2]
        for _ in range(self.tracker.update_feet(legs, t, self.paused, w, h)):
            self.ride.add_rev(t)

    def now(self):
        """Current time on the source's clock (cameras and demo use real time)."""
        if self.source and self.source.kind == "video":
            return self.t
        return time.monotonic()

    def handle(self, ev):
        ui = self.ui
        if ev.type == pygame.QUIT:
            return False
        if ev.type == pygame.MOUSEMOTION:
            ui.mouse = ev.pos
            if self.drag:
                a, b = self.drag["p"]
                c, d = self.to_norm(ev.pos)
                if math.hypot(c - a, d - b) > 0.02:
                    self.drag["box"] = [min(a, c), min(b, d), abs(c - a), abs(d - b)]
        elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
            ui.mouse = ev.pos
            if not self.cam_menu and self.fit.collidepoint(ev.pos) and self.small is not None:
                self.drag = {"p": self.to_norm(ev.pos), "box": None}
            else:
                ui.click = ev.pos
        elif ev.type == pygame.MOUSEBUTTONUP and ev.button == 1 and self.drag:
            if self.drag["box"]:
                self.s["box"] = self.drag["box"]
                self.tracker.reset()
                self.save_settings()
                self.say("Zone set")
            elif self.s["mode"] == "feet":
                self.say("Feet mode finds you by itself. Drag only works in Sticker or Zone mode.")
            elif self.s["mode"] == "marker":
                target = pick_colour(self.small, *self.drag["p"])
                if target[1] < 0.25:
                    self.say("Too grey to track. Use bright tape or a sticker.", 4)
                else:
                    self.s["target"] = target
                    self.tracker.reset()
                    self.save_settings()
                    self.say("Marker locked")
            else:
                self.say("Drag a box to set the zone")
            self.drag = None
        elif ev.type == pygame.KEYDOWN:
            k = ev.key
            if k in (pygame.K_ESCAPE, pygame.K_q):
                if self.cam_menu:
                    self.cam_menu = False
                else:
                    return False
            elif k == pygame.K_SPACE and not self.paused:
                self.ride.add_rev(self.now())
            elif k == pygame.K_p:
                self.toggle_pause()
            elif k == pygame.K_m:
                self.set_mode(MODES[(MODES.index(self.s["mode"]) + 1) % len(MODES)])
            elif k == pygame.K_c:
                self.s["box"] = None
                self.save_settings()
            elif k == pygame.K_r:
                self.reset()
            elif k == pygame.K_s:
                self.save_ride()
            elif k in (pygame.K_LEFTBRACKET, pygame.K_RIGHTBRACKET):
                self.step("mpr", 0.5 if k == pygame.K_RIGHTBRACKET else -0.5, 0.5, 15)
                self.say(f"{self.s['mpr']} m per pedal turn")
            elif k in (pygame.K_MINUS, pygame.K_EQUALS):
                self.step("tol", 2 if k == pygame.K_EQUALS else -2, 6, 45)
                self.say(f"Colour match {self.s['tol']:.0f}")
            elif k == pygame.K_F11:
                pygame.display.toggle_fullscreen()
        return True

    # ---------- drawing ----------
    def draw(self):
        ui, scr = self.ui, self.screen
        scr.fill(BG)
        t = self.now()
        rpm = self.ride.cadence(t)
        speed = rpm * self.s["mpr"] * 0.06            # m/turn * turns/min -> km/h
        mpr, r = self.s["mpr"], self.ride

        # the camera menu sits on top, so it gets first go at a click
        menu_rects = self.camera_menu_rects()
        if self.cam_menu and ui.click:
            for rect, cam in menu_rects:
                if rect.collidepoint(ui.click):
                    if cam == "search":
                        self.search_cameras()
                    else:
                        self.use("camera", cam)
                        self.cam_menu = False
                    break
            else:
                self.cam_menu = False
            ui.click = None

        # ---- top bar
        ui.text("Bike computer", ui.f_title, INK, (24, 16))
        cam_rect = pygame.Rect(820, 16, 200, 48)
        on_cam = self.source.kind == "camera"
        label = self.source.name if on_cam else "Camera"
        if ui.button(cam_rect, "", active=on_cam):
            self.cam_menu = not self.cam_menu
            if not self.cameras:
                self.search_cameras()
        fg = ACC_DARK if on_cam else INK
        ui.text(label, ui.f_btn, fg, (cam_rect.x + 18, cam_rect.centery), "midleft")
        cx, cy = cam_rect.right - 24, cam_rect.centery
        aa_poly(scr, [(cx - 7, cy - 3), (cx + 7, cy - 3), (cx, cy + 5)], fg)
        if ui.button((1032, 16, 120, 48), "Video file", active=self.source.kind == "video"):
            self.pick_video()
        if ui.button((1164, 16, 92, 48), "Demo", active=self.source.kind == "demo"):
            self.use("demo")

        # ---- video
        ui.card(VID, (0, 0, 0))
        if self.video_surf:
            scr.blit(self.video_surf, VID.topleft)
            self.draw_overlay()
        else:
            msg = self.source.error or f"Starting {self.source.name}..."
            ui.text(msg, ui.f_mid, HOT if self.source.error else DIM, VID.center, "center")
            if self.source.error:
                ui.text("Pick another camera from the menu at the top", ui.f_lab, DIM,
                        (VID.centerx, VID.centery + 34), "center")
        if self.paused:
            pill = pygame.Rect(0, 0, 120, 36)
            pill.topright = (VID.right - 14, VID.y + 14)
            pygame.draw.rect(scr, HOT, pill, border_radius=18)
            ui.text("Paused", ui.f_btn, INK, pill.center, "center")

        # ---- controls under the video
        y = 576
        seg = pygame.Rect(24, y, 272, 48)
        pygame.draw.rect(scr, CARD, seg, border_radius=12)
        for i, (mode, lab) in enumerate((("feet", "Feet"), ("marker", "Sticker"), ("zone", "Zone"))):
            if ui.button((28 + i * 88, y + 4, 88, 40), lab, active=self.s["mode"] == mode):
                self.set_mode(mode)
        if ui.button((308, y, 116, 48), "Clear zone", enabled=bool(self.s["box"]) and self.s["mode"] != "feet"):
            self.s["box"] = None
            self.save_settings()
        if ui.button((436, y, 108, 48), "Resume" if self.paused else "Pause", primary=self.paused):
            self.toggle_pause()
        armed = time.monotonic() - self.reset_armed < 3
        if ui.button((556, y, 108, 48), "Sure?" if armed else "Reset"):
            self.reset()

        bar = pygame.Rect(24, 636, 640, 6)
        pygame.draw.rect(scr, LINE, bar, border_radius=3)
        if self.tracker.signal > 0:
            pygame.draw.rect(scr, ACC, (bar.x, bar.y, max(6, int(bar.w * self.tracker.signal)), bar.h), border_radius=3)
        if time.monotonic() < self.flash_until:
            ui.text(self.flash, ui.f_lab, ACC, (24, 650))
        else:
            ui.text(self.hint(), ui.f_lab, DIM, (24, 650))

        self.draw_graph(pygame.Rect(24, 684, 640, 92), r.avg(mpr))

        # ---- speed + cadence card
        sc = pygame.Rect(RX, 80, RW, 220)
        ui.card(sc)
        ui.text("Speed", ui.f_lab, DIM, (sc.x + 24, sc.y + 20))
        num = ui.text(f"{speed:.1f}", ui.f_huge, ACC, (sc.x + 16, sc.bottom + 22), "bottomleft")
        ui.text("km/h", ui.f_mid, DIM, (num.right + 8, sc.bottom - 34), "bottomleft")
        gc, gr = (sc.right - 108, sc.centery + 6), 78
        start, sweep = math.radians(135), math.radians(270)
        ring(scr, gc, gr, 14, start, start + sweep, LINE)
        frac = min(1, rpm / 120)
        if frac > 0:
            ring(scr, gc, gr, 14, start, start + sweep * frac, ACC)
        ui.text(f"{rpm:.0f}", ui.f_big, INK, (gc[0], gc[1] - 4), "center")
        ui.text("rpm", ui.f_lab, DIM, (gc[0], gc[1] + 26), "center")
        ui.text("Cadence", ui.f_small, DIM, (gc[0], gc[1] + gr + 2), "midbottom")

        # ---- stat cards
        stats = [
            ("Distance", f"{r.km(mpr):.2f}", "km"), ("Average speed", f"{r.avg(mpr):.1f}", "km/h"),
            ("Max speed", f"{r.max_speed:.1f}", "km/h"), ("Riding time", fmt_time(r.moving), ""),
            ("Pedal turns", f"{r.revs}", ""), ("Avg cadence", f"{r.avg_cadence():.0f}", "rpm"),
        ]
        cw = (RW - 24) // 3
        for i, (lab, val, unit) in enumerate(stats):
            rect = pygame.Rect(RX + (i % 3) * (cw + 12), 316 + (i // 3) * 108, cw, 96)
            ui.card(rect)
            ui.text(lab, ui.f_lab, DIM, (rect.x + 18, rect.y + 10))
            v = ui.text(val, ui.f_big, INK, (rect.x + 16, rect.bottom - 2), "bottomleft")
            if unit:
                ui.text(unit, ui.f_lab, DIM, (v.right + 6, rect.bottom - 16), "bottomleft")

        # ---- settings card
        st = pygame.Rect(RX, 532, RW, 108)
        ui.card(st)
        half = RW // 2
        for j, (lab, key, d, lo, hi, fmt, note) in enumerate([
                ("Metres per pedal turn", "mpr", 0.5, 0.5, 15, "{:.1f} m", "6 m is a middle gear"),
                ("Colour match", "tol", 2, 6, 45, "{:.0f}", "Higher finds the marker easier")]):
            x0 = st.x + 20 + j * half
            ui.text(lab, ui.f_lab, DIM, (x0, st.y + 14))
            if ui.button((x0, st.y + 40, 44, 44), "-", base=LINE, font=ui.f_mid):
                self.step(key, -d, lo, hi)
            ui.text(fmt.format(self.s[key]), ui.f_mid, INK, (x0 + 100, st.y + 62), "center")
            if ui.button((x0 + 156, st.y + 40, 44, 44), "+", base=LINE, font=ui.f_mid):
                self.step(key, d, lo, hi)
            ui.text(note, ui.f_small, DIM, (x0, st.y + 88))

        # ---- rides card
        rc = pygame.Rect(RX, 652, RW, 124)
        ui.card(rc)
        ui.text("Past rides", ui.f_lab, DIM, (rc.x + 20, rc.y + 14))
        if ui.button((rc.right - 150, rc.y + 10, 134, 40), "Saved" if r.saved else "Save ride",
                     primary=not r.saved and r.revs > 0, enabled=r.revs > 0):
            self.save_ride()
        if not self.rides:
            ui.text("Rides you save show up here.", ui.f_lab, DIM, (rc.x + 20, rc.y + 62))
        for i, ride in enumerate(self.rides[:3]):
            yy = rc.y + 56 + i * 22
            line = f"{ride['km']:.2f} km   {fmt_time(ride['time_s'])}   avg {ride['avg_kmh']:.1f} km/h"
            ui.text(ride["date"], ui.f_small, DIM, (rc.x + 20, yy))
            ui.text(line, ui.f_small, INK, (rc.x + 170, yy))

        # ---- camera menu, drawn last so it is on top
        if self.cam_menu:
            box = menu_rects[0][0].unionall([m[0] for m in menu_rects]).inflate(12, 12)
            pygame.draw.rect(scr, CARD_HI, box, border_radius=14)
            pygame.draw.rect(scr, LINE, box, 1, border_radius=14)
            for rect, cam in menu_rects:
                hover = rect.collidepoint(ui.mouse)
                if hover:
                    pygame.draw.rect(scr, LINE, rect, border_radius=10)
                if cam == "search":
                    lab = "Searching..." if self.searching else "Search again"
                    ui.text(lab, ui.f_btn, DIM, (rect.x + 14, rect.centery), "midleft")
                else:
                    current = self.source.kind == "camera" and self.source.arg == cam
                    ui.text(f"Camera {cam}", ui.f_btn, ACC if current else INK, (rect.x + 14, rect.centery), "midleft")
                    if current:
                        ui.text("in use", ui.f_small, DIM, (rect.right - 14, rect.centery), "midright")

        ui.click = None
        pygame.display.flip()

    def camera_menu_rects(self):
        cams = list(self.cameras or [])
        if self.source.kind == "camera" and self.source.arg not in cams:
            cams.insert(0, self.source.arg)
        if not cams and self.cameras is not None:
            cams = [0]
        items = cams + ["search"]
        return [(pygame.Rect(820, 72 + i * 44, 200, 40), c) for i, c in enumerate(items)]

    def draw_overlay(self):
        scr, tr = self.screen, self.tracker
        if self.small is None:
            return
        sh, sw = self.small.shape[:2]
        box = self.drag["box"] if self.drag and self.drag["box"] else self.s["box"]
        if self.s["mode"] == "feet":
            box = None
            if tr.legs:
                for side, pts in tr.legs.items():
                    main = side == tr.primary
                    line = [self.from_norm(x, y) for x, y, _ in pts]
                    colour = ACC if main else DIM
                    pygame.draw.lines(scr, colour, False, line, 5 if main else 3)
                    for x, y in line:
                        pygame.gfxdraw.filled_circle(scr, x, y, 5 if main else 4, colour)
        if box:
            p0 = self.from_norm(box[0], box[1])
            p1 = self.from_norm(box[0] + box[2], box[1] + box[3])
            rect = pygame.Rect(p0, (p1[0] - p0[0], p1[1] - p0[1]))
            colour = ACC if self.s["mode"] == "zone" else DIM
            pygame.draw.rect(scr, colour, rect, 2, border_radius=8)
            ui_lab = "Motion zone" if self.s["mode"] == "zone" else "Search area"
            self.ui.text(ui_lab, self.ui.f_small, colour, (rect.x + 6, rect.y - 20))
        if self.s["mode"] == "zone":
            return
        to_screen = lambda x, y: self.from_norm(x / sw, y / sh)
        circ = tr.active
        if len(circ.pts) > 1:
            pygame.draw.aalines(scr, ACC, False, [to_screen(p[1], p[2]) for p in circ.pts])
        if circ.centre and max(circ.centre[2], circ.centre[3]) >= sw * 0.04:
            cx, cy, rx, ry = circ.centre
            c = to_screen(cx, cy)
            erx, ery = int(rx / sw * self.fit.w), int(ry / sh * self.fit.h)
            if erx > 2 and ery > 2:
                pygame.gfxdraw.aaellipse(scr, c[0], c[1], erx, ery, ACC)
            pygame.draw.line(scr, ACC, (c[0] - 9, c[1]), (c[0] + 9, c[1]), 2)
            pygame.draw.line(scr, ACC, (c[0], c[1] - 9), (c[0], c[1] + 9), 2)
        if tr.found:
            x, y = to_screen(*tr.found)
            pygame.gfxdraw.filled_circle(scr, x, y, 11, INK)
            pygame.gfxdraw.filled_circle(scr, x, y, 8, HOT)
            pygame.gfxdraw.aacircle(scr, x, y, 11, INK)

    def hint(self):
        if self.source.error:
            return "That source isn't working. Choose a camera, a video file or the demo."
        if self.s["mode"] == "feet":
            if self.pose and self.pose.error:
                return self.pose.error
            if not self.pose or not self.pose.ready:
                return "Loading the pose model..."
            if not self.tracker.legs:
                return "Can't see you yet. Get your whole leg, hip to foot, in the picture."
            if not self.tracker.found:
                return "Leg found but the ankle is hidden. Try moving the camera."
            side = "right" if self.tracker.primary == "R" else "left"
            return f"Following your {side} foot. One lap of its circle is one pedal turn."
        if self.s["mode"] == "marker":
            if not self.s["target"]:
                return "Stick bright tape on your pedal or shoe, then click it in the video."
            if not self.tracker.found:
                return "Marker not found. Click it again, or raise colour match."
            return "Tracking the marker. One lap of the circle is one pedal turn."
        if not self.s["box"]:
            return "Drag a small box where your foot passes once per turn."
        return "Watching the zone. The bar jumps each time your foot passes."

    def draw_graph(self, rect, avg):
        ui, scr = self.ui, self.screen
        ui.card(rect)
        s = self.ride.series
        title = "Speed this ride" + (f"   top {max(v for _, v in s):.0f} km/h" if s else "")
        ui.text(title, ui.f_small, DIM, (rect.x + 16, rect.y + 10))
        if len(s) < 2:
            ui.text("Starts when you start pedalling", ui.f_lab, DIM, (rect.centerx, rect.centery + 8), "center")
            return
        left, right, top, bottom = rect.x + 16, rect.right - 16, rect.y + 32, rect.bottom - 12
        max_v = max(10, max(v for _, v in s)) * 1.1
        max_t = max(60, s[-1][0])
        X = lambda t: int(left + (right - left) * t / max_t)
        Y = lambda v: int(bottom - (bottom - top) * v / max_v)
        pts = [(X(t), Y(v)) for t, v in s]
        fill = pygame.Surface(rect.size, pygame.SRCALPHA)
        poly = [(x - rect.x, y - rect.y) for x, y in [(pts[0][0], bottom)] + pts + [(pts[-1][0], bottom)]]
        pygame.draw.polygon(fill, (*ACC, 40), poly)
        scr.blit(fill, rect.topleft)
        pygame.draw.aalines(scr, ACC, False, pts)
        if avg > 0:
            ya = Y(avg)
            for x in range(left, right, 14):
                pygame.draw.line(scr, DIM, (x, ya), (min(x + 7, right), ya), 1)
            ui.text(f"avg {avg:.1f}", ui.f_small, DIM, (right, ya - 2), "bottomright")

    def run(self):
        try:
            next_autosave = time.monotonic() + AUTOSAVE_EVERY
            running = True
            while running:
                for ev in pygame.event.get():
                    if not self.handle(ev):
                        running = False
                self.process_video()
                self.process_pose()
                self.draw()
                self.clock.tick(60)
                if time.monotonic() >= next_autosave:
                    self.save_ride(quiet=True)       # only writes if something changed
                    next_autosave = time.monotonic() + AUTOSAVE_EVERY
        finally:
            self.shutdown()                          # runs after a crash too

    def shutdown(self):
        for step in (lambda: self.save_ride(quiet=True), self.save_settings,
                     lambda: self.source and self.source.stop(),
                     lambda: self.pose and self.pose.stop(), pygame.quit):
            try:
                step()
            except Exception:
                log_crash("While closing")


# ====================================================================
#  Self-test and start-up
# ====================================================================

def selftest():
    """Feed fake frames of a spinning pedal through the tracker."""
    def frame(a, r=4):
        img = np.full((120, 160, 3), (71, 63, 58), np.uint8)
        px, py = int(round(80 + 30 * math.cos(a))), int(round(65 + 22 * math.sin(a)))
        cv2.circle(img, (px, py), r, (26, 122, 255), -1)
        return img

    ok = True

    def check(name, got, want, tol):
        nonlocal ok
        good = abs(got - want) <= tol
        ok &= good
        print(f"{'PASS' if good else 'FAIL'}  {name}: got {got:.0f}, want {want}")

    # marker mode: 10 s at 60 rpm, spinning backwards, then 5 s stopped
    s = {**DEFAULTS, "mode": "marker", "target": [24, 0.9, 1.0]}
    tr, ride, t, a = Tracker(s), Ride(), 1000.0, 0.0
    for _ in range(300):
        a -= TAU / 30
        t += 1 / 30
        for _ in range(tr.update(frame(a), t, False)):
            ride.add_rev(t)
    check("marker turns (60 rpm, 10 s)", ride.revs, 10, 1)
    check("marker cadence", ride.cadence(t), 60, 2)
    for _ in range(150):
        t += 1 / 30
        tr.update(frame(a), t, False)
    check("cadence after stopping", ride.cadence(t), 0, 0)
    check("average speed at 60 rpm, 6 m/turn", ride.avg(6), 22, 1)   # 60*6*0.06 = 21.6

    # zone mode: 10 s at 90 rpm, zone over the bottom of the circle
    for r in (4, 10):
        s = {**DEFAULTS, "mode": "zone", "box": [0.4, 0.65, 0.2, 0.15]}
        tr, ride, t, a = Tracker(s), Ride(), 2000.0, 0.0
        for _ in range(300):
            a += 1.5 * TAU / 30
            t += 1 / 30
            for _ in range(tr.update(frame(a, r), t, False)):
                ride.add_rev(t)
        check(f"zone turns (90 rpm, size {r})", ride.revs, 15, 1)
        check(f"zone cadence (size {r})", ride.cadence(t), 90, 2)

    # feet mode: left ankle clearly seen, right one half hidden and jumpy, 70 rpm for 12 s
    import random
    random.seed(1)
    s = {**DEFAULTS, "mode": "feet"}
    tr, ride, t, a = Tracker(s), Ride(), 3000.0, 0.0
    for _ in range(360):
        a += 70 / 60 * TAU / 30
        t += 1 / 30
        leg = lambda ang, vis, j: [(0.5, 0.2, vis), (0.55, 0.4, vis),
                                   (0.5 + 0.18 * math.cos(ang) + j * random.uniform(-0.1, 0.1),
                                    0.7 + 0.14 * math.sin(ang) + j * random.uniform(-0.1, 0.1), vis),
                                   (0.48, 0.75, vis), (0.55, 0.76, vis)]
        legs = {"L": leg(a, 0.95, 0), "R": leg(a + math.pi, 0.6, 1)}
        for _ in range(tr.update_feet(legs, t, False, 160, 120)):
            ride.add_rev(t)
    check("feet: follows the clearer (left) foot", 1 if tr.primary == "L" else 0, 1, 0)
    check("feet turns (70 rpm, 12 s)", ride.revs, 14, 1)
    check("feet cadence", ride.cadence(t), 70, 2)
    check("feet: nobody in view gives 0 turns", tr.update_feet(None, t + 1, False, 160, 120), 0, 0)

    check("speed at 90 rpm, 6 m/turn (x10)", 90 * 6 * 0.06 * 10, 324, 0)
    print("All good" if ok else "Something failed")
    return ok


def log_crash(where, exc_info=None):
    """Add the error to crash_log.txt, newest at the bottom."""
    try:
        details = "".join(traceback.format_exception(*(exc_info or __import__("sys").exc_info())))
        with open(CRASH_LOG, "a", encoding="utf-8") as f:
            f.write(f"===== {datetime.now():%Y-%m-%d %H:%M:%S}  {where}\n{details}\n")
    except OSError:
        pass


def tell_user(message):
    """A Windows message box, since the shortcut has no console to print to."""
    try:
        import ctypes
        ctypes.windll.user32.MessageBoxW(None, message, "Bike computer", 0x10)
    except Exception:
        print(message)


def main():
    p = argparse.ArgumentParser(description="Stationary bike computer using a camera.")
    p.add_argument("--camera", type=int, help="camera number to start on (default: the last one used)")
    p.add_argument("--video", help="use a recorded video file instead of a camera")
    p.add_argument("--demo", action="store_true", help="fake spinning pedal, to try it out")
    p.add_argument("--mpr", type=float, help="metres per pedal turn (default 6, remembered)")
    p.add_argument("--selftest", action="store_true", help="check the tracking maths and exit")
    args = p.parse_args()
    if args.selftest:
        raise SystemExit(0 if selftest() else 1)
    # errors in the camera or pose threads go to the log too
    threading.excepthook = lambda a: log_crash(f"In thread {a.thread.name if a.thread else '?'}",
                                               (a.exc_type, a.exc_value, a.exc_traceback))
    try:
        App(args).run()
    except Exception:
        log_crash("Main window")
        tell_user("The bike computer hit an error and closed.\n\n"
                  "Your ride was saved. The details are in crash_log.txt "
                  "in the Bike Computer folder.")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
