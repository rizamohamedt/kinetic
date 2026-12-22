"""One-image SO-101 forecast, independent of video and ground truth."""
import cv2
import numpy as np

# Fixed link data adapted to millimetres and NumPy from SO-101, MuJoCo Menagerie
# 3abca2e302625cec9429c49806121ea2855cef81. See GEOMETRY-LICENSE.txt.
# Each pair gives the position and quaternion of one revolute joint.
LINKS = (
    ((38.8353, 0, 62.4), (0, 0, -1, 0)),
    ((-30.3992, -18.2778, -54.2), (1, -1, -1, -1)),
    ((-112.57, -28, 0), (1, 0, 0, 1)),
    ((-134.9, 5.2, 0), (1, 0, 0, -1)),
    ((0, -61.1, 18.1), (0.0172091, -0.0172091, 0.706897, 0.706897)),
)
HEIGHT, WIDTH = 600, 800
SIZE = 128
N = 2 * SIZE  # supersampled warp
U = ((np.arange(N, dtype=np.float32) + 0.5) * WIDTH / N - 0.5)[None, :]
V = ((np.arange(N, dtype=np.float32) + 0.5) * HEIGHT / N - 0.5)[:, None]


def resize(rgb, n=SIZE):
    return cv2.resize(rgb, (n, n), interpolation=cv2.INTER_AREA)


def rotation(quaternion):
    w, x, y, z = quaternion / np.linalg.norm(quaternion)
    a = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    return np.eye(3) + 2 * (w * a + a @ a)


FIXED = [(np.asarray(p), rotation(q)) for p, q in LINKS]


def landmarks(command):
    """Elbow, wrist, grasp reference and wrist camera, in base-frame mm."""
    p, r, out = np.zeros(3), np.eye(3), []
    for i, (theta, (offset, rest)) in enumerate(zip(np.deg2rad(command), FIXED)):
        c, s = np.cos(theta), np.sin(theta)
        p = p + r @ offset
        r = r @ rest @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        if i in (2, 3):
            out.append(p + 18 * r[:, 2])  # midline of link
    out.append(p + r @ [12, -0.218, -98.127])
    out.append(p + r @ [-2.96, 54.36, -53.10])
    return np.array(out)


class Camera:
    """Approximate tilted pinhole, anchored once at the initial wrist."""
    def __init__(self, wrist_xyz, wrist_uv):
        self.origin = wrist_xyz
        self.anchor = np.array(wrist_uv)
        # Heuristics for this view. There is no external-camera calibration.
        self.depth_mm, self.focal_px = 340., 910.
        self.sin, self.cos = np.sin(np.deg2rad(32)), np.cos(np.deg2rad(32))

    def project(self, xyz):
        x, y, z = (xyz - self.origin).T
        d = self.depth_mm - self.sin * x - self.cos * z
        xy = np.array([y, self.cos * x - self.sin * z]).T
        center = np.array([WIDTH / 2, HEIGHT / 2])
        q = self.focal_px * xy + (self.anchor - center) * self.depth_mm
        return center + q / np.maximum(d, 50)[..., None]


def blobs(binary, open_size, close_size):
    mask = cv2.morphologyEx(binary.astype(np.uint8), cv2.MORPH_OPEN,
                            np.ones((open_size, open_size), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                            np.ones((close_size, close_size), np.uint8))
    count, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    ids = sorted(range(1, count), key=lambda i: -stats[i, cv2.CC_STAT_AREA])
    return [(labels == i, centers[i]) for i in ids[:2]]


def regions(rgb):
    # The black SO-101 is the dominant dark component away from table borders.
    dark = rgb.max(axis=2) < 105
    dark[:, :WIDTH // 10] = False
    dark[:, 4 * WIDTH // 5:] = False
    arm = blobs(dark, 9, 15)[0][0]
    tip_y = np.nonzero(arm)[0].max() + 1
    # Estimate wrist centre from the near jaw and a roughly 48 mm wrist width.
    wrist_y = int(tip_y - 250)
    wrist_x = np.nonzero(arm[max(0, wrist_y - 25):wrist_y + 65])[1].min() + 65
    r, g, b = rgb.astype(np.int16).transpose(2, 0, 1)
    blues = blobs((b > r + 55) & (b > g + 30), 7, 13)
    cube, cube_center = blues[1]  # smaller of two blue regions
    table = np.median(rgb[(r > 125) & (abs(r - b) < 20)], axis=0)
    return arm, (wrist_x, wrist_y), tip_y, cube, cube_center, table


def cutout(rgb, mask, margin):
    alpha = cv2.dilate(mask.astype(np.uint8), np.ones((margin, margin), np.uint8))
    # Premultiplied alpha keeps resizing and warping from creating dark seams.
    alpha = alpha[..., None].astype(np.float32)
    return resize(np.concatenate((rgb * alpha, alpha), axis=2), N)


def over(layer, background):
    return layer[..., :3] + (1 - layer[..., 3:]) * background


class Forecaster:
    """Receives a single RGB image and then commands one at a time."""
    def __init__(self, rgb):
        if rgb.shape != (HEIGHT, WIDTH, 3) or rgb.dtype != np.uint8:
            raise ValueError("Expected a 600 by 800 uint8 RGB image")
        arm, anchor, self.tip_y, cube, self.cube_center, table = regions(rgb)
        self.anchor = np.array(anchor)
        self.arm = cutout(rgb, arm, 7)
        self.cube = cutout(rgb, cube, 5)
        self.first = resize(rgb)
        source = resize(rgb, N).astype(np.float32)
        # The base and cable are visible at the top, where mask confidence falls.
        weight = np.clip(0.5 + V / 180., 0., 1.)[..., None] * self.arm[..., 3:]
        self.background = source + weight * (table.astype(np.float32) - source)
        self.empty = self.background + self.cube[..., 3:] * (table - self.background)
        self.empty = self.empty.astype(np.float32)
        self.command = None
        self.grasp = None
        self.released = False
        self.shift = np.zeros(2)

    def warp_arm(self, projected):
        # Invert the row motion between elbow, wrist and jaw. Extrapolate the
        # first row to cover forearm that entered through the top of the frame.
        delta = projected - self.start
        y0 = np.array([min(self.start[0, 1], self.anchor[1] - 50),
                       self.anchor[1], self.tip_y])
        y1 = y0 + delta[:3, 1]
        y1[0] = min(y1[0], y1[1] - 40)
        y1[2] = max(y1[2], y1[1] + 40)
        dx = np.interp(V, y1, delta[:3, 0]).astype(np.float32)
        dy = np.interp(V, y1, y1 - y0).astype(np.float32)
        # The wrist camera is attached on the right of this gripper.
        side = np.clip((U - dx - self.anchor[0] - 55) / 100, 0, 1)
        side *= np.clip(1 - abs(V - dy - self.anchor[1] - 80) / 150, 0, 1)
        correction = delta[3] - (0.67 * delta[1] + 0.33 * delta[2])
        sx = (U - dx - side * correction[0] + 0.5) * N / WIDTH - 0.5
        sy = (V - dy - side * correction[1] + 0.5) * N / HEIGHT - 0.5
        arm = cv2.remap(self.arm, sx.astype(np.float32), sy.astype(np.float32),
                        cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        excursion = np.linalg.norm(delta, axis=1).max()
        # More motion means less certainty in the projected silhouette.
        sigma = min(1.8, 0.016 * excursion)
        if sigma > 0.25:
            arm = cv2.GaussianBlur(arm, (0, 0), sigma)
        return arm, min(1., excursion / 12.)

    def move_cube(self, hand):
        # One possible pick followed by one possible drop. There is no tracker.
        if self.released:
            return
        uv = self.camera.project(hand)
        if self.grasp is None:
            if self.command[5] <= 20 and np.linalg.norm(uv - self.cube_center) <= 100:
                self.grasp = hand.copy()
            return
        if self.command[5] >= 30:
            hand = hand.copy()
            hand[2] = self.grasp[2]  # drop to same height as at pickup
            self.released = True
        self.shift = self.camera.project(hand) - self.camera.project(self.grasp)

    def step(self, previous_action):
        """Forecast frame t after receiving command t-1. Both outputs are RGB."""
        if self.command is None:
            self.command = np.array(previous_action, dtype=float)
            initial = landmarks(self.command)
            self.camera = Camera(initial[1], self.anchor)
            self.start = self.camera.project(initial)
        else:
            # First-order actuator lag, with no observed joint feedback.
            self.command += 0.7 * (previous_action - self.command)
        xyz = landmarks(self.command)
        arm, mix = self.warp_arm(self.camera.project(xyz))
        self.move_cube(xyz[2])

        def composite(background):
            prediction = resize(over(arm, background))
            out = self.first + mix * (prediction - self.first)
            return np.clip(np.rint(out), 0, 255).astype(np.uint8)

        primary = composite(self.background)
        if not np.any(self.shift):
            return primary, primary
        tx, ty = self.shift * N / np.array([WIDTH, HEIGHT])
        carried = cv2.warpAffine(self.cube, np.array([[1., 0., tx], [0., 1., ty]]),
                                 (N, N), flags=cv2.INTER_LINEAR)
        return primary, composite(over(carried, self.empty))
