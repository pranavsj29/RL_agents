"""GIF helpers (numpy + Pillow only).

Recorder            keeps one run as small palette-indexed frames: every n-th emulator frame, one byte per pixel
                    (never one full RGB copy per emulator frame), so even a long run needs only a few MB.
write_single_gif()  one recorded clip -> GIF (the "final single play").
write_crowd_gif()   ONE game scene with the whole generation in it: the best Mario's screen is the background and the camera,
                    every other Mario of the population is drawn into it at its real position in the level
                    (top 5 as coloured ghosts with a "#rank" label, the rest as lighter pastel ghosts). Sprite pixels: sprites.py.
"""
import numpy as np


class Recorder:
    """Call add(ram, screen) after every emulator frame; every `step`-th one is kept.

    step      keep every step-th emulator frame (4 = 15 frames per second of game time)
    shrink    keep every shrink-th pixel in both directions (2 = half size)
    crop_top  drop this many rows from the top of the screen
    cap       when more than `cap` frames are held, every second one is dropped and `step` doubles (bounded memory)
    """

    def __init__(self, step=4, shrink=1, crop_top=0, cap=900):
        self.step, self.shrink, self.crop_top, self.cap = int(step), int(shrink), int(crop_top), int(cap)
        self.count = 0                  # emulator frames seen
        self.frames = []                # kept frames: (h, w) uint8 palette indices
        self._ids = {}                  # packed 0xRRGGBB -> palette index
        self.palette = []               # [(r, g, b)] in index order

    def add(self, ram, screen):
        if self.count % self.step == 0:
            self.frames.append(self._indices(screen[self.crop_top::self.shrink, ::self.shrink]))
            if len(self.frames) > self.cap:
                self.frames = self.frames[::2]
                self.step *= 2
        self.count += 1

    def _indices(self, img):
        key = (img[..., 0].astype(np.uint32) << 16) | (img[..., 1].astype(np.uint32) << 8) | img[..., 2].astype(np.uint32)
        uniq, inverse = np.unique(key, return_inverse=True)
        lut = np.empty(len(uniq), np.uint8)
        for n, k in enumerate(uniq.tolist()):
            idx = self._ids.get(k)
            if idx is None:
                if len(self.palette) >= 255:
                    raise RuntimeError("more than 255 different colours on screen - cannot palette-index the frames")
                idx = self._ids[k] = len(self.palette)
                self.palette.append(((k >> 16) & 255, (k >> 8) & 255, k & 255))
            lut[n] = idx
        return lut[inverse.reshape(key.shape)]

    def clip(self):
        """Plain dict (cheap to pickle): frames (n, h, w) uint8, palette (m, 3) uint8, step (emulator frames per kept frame)."""
        frames = np.stack(self.frames) if self.frames else np.zeros((0, 1, 1), np.uint8)
        return {"frames": frames, "palette": np.array(self.palette, np.uint8).reshape(-1, 3), "step": self.step}


# --------------------------------------------------------------------------------------------------
def _durations(n, step):
    """Per-frame delays (ms, multiples of 10) that add up to real time for `step` emulator frames at 60 fps."""
    delay = 1000.0 * step / 60.0
    return [int(round((k + 1) * delay / 10.0) - round(k * delay / 10.0)) * 10 for k in range(n)]


def _palette_bytes(pal):
    """RGB bytes padded to a power-of-two number of entries (keeps the GIF colour table and LZW codes small)."""
    n = max(2, 1 << (len(pal) - 1).bit_length())
    flat = np.zeros((n, 3), np.uint8)
    flat[: len(pal)] = pal
    return flat.tobytes()


def _indexed_image(indices, palette_bytes):
    from PIL import Image

    h, w = indices.shape
    im = Image.frombytes("P", (w, h), np.ascontiguousarray(indices).tobytes())
    im.putpalette(palette_bytes)
    return im


def _save(images, durations, path):
    """images: iterator of 'P' images sharing one palette."""
    first = next(images)
    first.save(path, save_all=True, append_images=images, duration=durations, loop=0, optimize=False)


def write_single_gif(clip, path, hold_ms=1500):
    """One clip -> GIF at real-time speed; the last picture is held for `hold_ms`. Returns the number of frames."""
    frames, pal = clip["frames"], clip["palette"]
    if len(frames) == 0:
        return 0
    flat = _palette_bytes(pal)
    durations = _durations(len(frames), clip["step"])
    durations[-1] += hold_ms
    _save((_indexed_image(f, flat) for f in frames), durations, path)
    return len(frames)


# --------------------------------------------------------------------------------------------------
# The crowd scene
# --------------------------------------------------------------------------------------------------
HERO_LABEL = (255, 110, 90)                                                               # the camera Mario keeps his own colours
TINTS = [(70, 140, 255), (60, 220, 90), (255, 225, 40), (255, 70, 210), (40, 230, 230)]    # blue, green, yellow, magenta, cyan: ranks 2..
GHOST_TINTS = [(255, 165, 90), (200, 150, 255), (120, 255, 190), (255, 140, 180), (255, 255, 140), (255, 225, 200)]    # pastel: ranks > top_k
TOP_ALPHA, GHOST_ALPHA = 0.85, 0.6                                                         # strong vs lighter-but-visible ghosts


def _font():
    """Pillow's built-in pixel font: crisp at this tiny size (an anti-aliased vector font breaks up at 8 px)."""
    from PIL import ImageFont

    try:
        return ImageFont.load_default_imagefont()       # Pillow >= 10.1
    except AttributeError:
        return ImageFont.load_default()


def _text_mask(text, font, pad=1):
    """Boolean mask (h, w) of the text, tightly cropped."""
    from PIL import Image, ImageDraw

    probe = Image.new("L", (1, 1))
    left, top, right, bottom = ImageDraw.Draw(probe).textbbox((0, 0), text, font=font)
    im = Image.new("L", (right - left + 2 * pad, bottom - top + 2 * pad), 0)
    ImageDraw.Draw(im).text((pad - left, pad - top), text, fill=255, font=font)
    return np.asarray(im) > 110


def _stamp_text(canvas, mask, x, y, color=(255, 255, 255)):
    """Coloured text with a 1 px black outline, clipped to the canvas."""
    h, w = mask.shape
    for outline in (True, False):
        for dx, dy in (((-1, 0), (1, 0), (0, -1), (0, 1)) if outline else ((0, 0),)):
            x0, y0 = x + dx, y + dy
            cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x0 + w, canvas.shape[1]), min(y0 + h, canvas.shape[0])
            if cx0 < cx1 and cy0 < cy1:
                canvas[cy0:cy1, cx0:cx1][mask[cy0 - y0: cy1 - y0, cx0 - x0: cx1 - x0]] = (0, 0, 0) if outline else color


def rank_color(rank):
    return HERO_LABEL if rank == 1 else TINTS[(rank - 2) % len(TINTS)]


def write_crowd_gif(path, hero_clip, tracks, ranks, hero, top_k, hud_text, hold_ms=1500, colors=128):
    """Compose one scene: the hero's emulator screen + every other Mario at its real level position.

    hero_clip  Recorder clip of the hero's run (full screen, palette indexed)
    tracks     one track dict per Mario (ga_env.Tracker.export); tracks[hero] must be the hero's own track
    ranks      rank (1 = furthest) of every Mario; ranks <= top_k are drawn as strong coloured ghosts with a "#rank" label,
               the others as lighter pastel ghosts (several tints, still clearly visible)
    hud_text   text of the info line; "  alive k/N" is appended
    A Mario whose run has ended (died, got stuck, finished) is no longer drawn. Returns the number of GIF frames.
    """
    import sprites
    from PIL import Image

    frames, pal, step = hero_clip["frames"], hero_clip["palette"].astype(np.uint8), hero_clip["step"]
    n_frames, n_mario = len(frames), len(tracks)
    if n_frames == 0:
        return 0
    hero_track = tracks[hero]
    font = _font()
    labels = {r: _text_mask(f"#{r}", font) for r in range(1, top_k + 1)}
    hud_cache = {}
    draw_order = [int(m) for m in np.argsort(-np.asarray(ranks), kind="stable") if m != hero]     # worst first: the best end up on top

    def label(canvas, tr, t, cam, r):
        lab = labels[r]
        w = tr["atlas"][int(tr["sid"][t])].shape[1]
        _stamp_text(canvas, lab, int(tr["wx"][t]) - cam + (w - lab.shape[1]) // 2, int(tr["y"][t]) - lab.shape[0] - 1, rank_color(r))

    def compose(j):
        t = j * step // 4                                                                         # tracks are sampled every 4th frame
        canvas = pal[frames[j]]                                                                   # the hero's real screen
        native = canvas.copy()                                                                    # (to put the hero back on top)
        cam = int(hero_track["camera"][min(t, hero_track["n"] - 1)])
        alive = 0
        for m in draw_order:
            tr = tracks[m]
            if t >= tr["n"]:
                continue                                                                          # this Mario's run has ended
            alive += 1
            sid = int(tr["sid"][t])
            if sid < 0:
                continue                                                                          # hidden (or flickering) this frame
            r = int(ranks[m])
            top = r <= top_k
            sprites.draw(canvas, sprites.Sprite(int(tr["wx"][t]), int(tr["y"][t]), tr["atlas"][sid], None), cam,
                         tint=rank_color(r) if top else GHOST_TINTS[(r - top_k - 1) % len(GHOST_TINTS)],
                         alpha=TOP_ALPHA if top else GHOST_ALPHA)
            if top:
                label(canvas, tr, t, cam, r)
        if t < hero_track["n"]:
            alive += 1                                                                            # the hero himself
            sid = int(hero_track["sid"][t])
            if sid >= 0:
                lum, x, y = hero_track["atlas"][sid], int(hero_track["wx"][t]) - cam, int(hero_track["y"][t])
                x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + lum.shape[1], canvas.shape[1]), min(y + lum.shape[0], canvas.shape[0])
                if x0 < x1 and y0 < y1:                                                           # his own pixels again, over the ghosts
                    solid = lum[y0 - y: y1 - y, x0 - x: x1 - x] > 0
                    canvas[y0:y1, x0:x1][solid] = native[y0:y1, x0:x1][solid]
                label(canvas, hero_track, t, cam, 1)
        if alive not in hud_cache:
            hud_cache[alive] = _text_mask(f"{hud_text}  alive {alive}/{n_mario}", font)
        _stamp_text(canvas, hud_cache[alive], 3, 2)
        return canvas

    # one shared palette for all frames, built from a few evenly spaced composed frames
    sample = np.concatenate([compose(int(j)) for j in np.linspace(0, n_frames - 1, num=min(n_frames, 12))], axis=0)
    shared = Image.fromarray(sample).quantize(colors=colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    images = (Image.fromarray(compose(j)).quantize(palette=shared, dither=Image.Dither.NONE) for j in range(n_frames))
    durations = _durations(n_frames, step)
    durations[-1] += hold_ms
    _save(images, durations, path)
    return n_frames
