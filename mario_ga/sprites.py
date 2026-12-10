"""Mario's sprite pixels read from the NES state, so many runs can be drawn into ONE scene.

Super Mario Bros has a single player per emulator, so several Marios are run in separate emulators and their
sprites are pasted onto the screen of one of them (the "camera" Mario). How the sprite is found (checked on 1-1 with nes-py):

* The NES keeps a copy of its 64 sprites (OAM) in CPU RAM 0x0200-0x02FF, 4 bytes each: y, tile, attributes, x.
* Mario's 8 sprites (2 columns x 4 rows of 8x8 tiles; the top rows are blank tiles for small Mario) start at entry ram[0x06E4] // 4.
* The frame returned by env.step() shows the sprites AND the scroll position of the PREVIOUS step. So take
  `sprite_state(ram)` after every step and pair it with the NEXT frame:

      state = sprite_state(ram)                       # after reset()
      for ...:
          env.step(action)
          sprite = extract(state, env.unwrapped.screen)   # Mario as shown in this frame (None if hidden/flickering)
          camera = state[2]                               # world x of this frame's left screen edge
          state = sprite_state(ram)

* Which pixels of a tile are opaque comes from the ROM's character data (pattern table 0, sprites are drawn with y+1);
  the colours are copied from the real screen, so big / fire / star Mario look right.

draw(canvas, sprite, camera_left, tint, alpha) pastes a sprite into another frame: screen x = sprite.wx - camera_left.
pack() keeps only the luminance (small enough to store for every frame of every Mario).
"""
import os
from typing import NamedTuple, Optional

import numpy as np

_OPAQUE = None   # (256, 8, 8) bool: pixels of each sprite tile that are not transparent


class Sprite(NamedTuple):
    wx: int                       # world x (level pixels) of the left edge of the cropped sprite
    y: int                        # screen row of its top edge
    lum: np.ndarray               # (h, w) uint8 luminance, 0 = transparent
    rgb: Optional[np.ndarray]     # (h, w, 3) uint8 real colours (None after pack())


def _opaque_table():
    global _OPAQUE
    if _OPAQUE is None:
        import gym_super_mario_bros

        rom = os.path.join(os.path.dirname(gym_super_mario_bros.__file__), "_roms", "super-mario-bros.nes")
        with open(rom, "rb") as f:
            data = f.read()
        start = 16 + data[4] * 16384                      # iNES header + PRG, then the 8 KB CHR
        pattern = np.frombuffer(data[start:start + 4096], dtype=np.uint8).reshape(256, 16)
        _OPAQUE = np.unpackbits(pattern[:, :8] | pattern[:, 8:], axis=1).reshape(256, 8, 8).astype(bool)
    return _OPAQUE


def sprite_state(ram):
    """Snapshot to pair with the NEXT frame: (OAM as (64, 4) uint8, Mario's first OAM entry, world x of the screen's left edge)."""
    oam = np.array(ram[0x200:0x300], dtype=np.uint8).reshape(64, 4)
    return oam, int(ram[0x6E4]) // 4, int(ram[0x71A]) * 256 + int(ram[0x71C])


def extract(state, screen):
    """Mario's sprite in `screen`, which was rendered from `state` (= sprite_state() of the previous step). None if not visible."""
    opaque = _opaque_table()
    oam, base, screen_left = state
    mask = np.zeros((240 + 8, 256 + 8), bool)
    for i in range(base, min(base + 8, 64)):
        y, tile, attr, x = (int(v) for v in oam[i])
        if y >= 239:                                       # hidden entries sit at y = 0xF8
            continue
        px = opaque[tile]
        if attr & 0x40:
            px = px[:, ::-1]
        if attr & 0x80:
            px = px[::-1, :]
        mask[y + 1:y + 9, x:x + 8] |= px
    mask = mask[:240, :256]
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return None
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    m = mask[y0:y1, x0:x1]
    rgb = np.where(m[..., None], np.asarray(screen)[y0:y1, x0:x1], 0).astype(np.uint8)
    lum = np.where(m, np.maximum(1, luma(rgb)), 0).astype(np.uint8)
    return Sprite(int(screen_left + x0), int(y0), lum, rgb)


def luma(rgb):
    rgb = np.asarray(rgb, dtype=np.float32)
    return (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.uint8)


def pack(sprite):
    """Same sprite without the colours: about 0.5 kB instead of 2 kB, enough to draw tinted ghosts."""
    return None if sprite is None else Sprite(sprite.wx, sprite.y, sprite.lum, None)


def draw(canvas, sprite, camera_left, tint=None, alpha=1.0):
    """Paste `sprite` into `canvas` (H, W, 3 uint8, edited in place) as seen by a camera whose left edge is at world x = camera_left.

    tint: None draws the real colours (needs sprite.rgb), (r, g, b) draws a colour-tinted silhouette with its shading.
    alpha: 1.0 solid, lower = ghost.
    """
    if sprite is None:
        return canvas
    h, w = sprite.lum.shape
    sx, sy = sprite.wx - int(camera_left), sprite.y
    x0, y0, x1, y1 = max(sx, 0), max(sy, 0), min(sx + w, canvas.shape[1]), min(sy + h, canvas.shape[0])
    if x0 >= x1 or y0 >= y1:
        return canvas
    lum = sprite.lum[y0 - sy:y1 - sy, x0 - sx:x1 - sx]
    solid = lum > 0
    if tint is None and sprite.rgb is not None:
        colour = sprite.rgb[y0 - sy:y1 - sy, x0 - sx:x1 - sx].astype(np.float32)
    else:
        base = np.asarray(tint if tint is not None else (255, 255, 255), dtype=np.float32)
        colour = np.clip(base[None, None, :] * (0.35 + lum[..., None].astype(np.float32) / 255.0 * 1.1), 0, 255)
    region = canvas[y0:y1, x0:x1].astype(np.float32)
    blended = np.where(solid[..., None], region * (1.0 - alpha) + colour * alpha, region)
    canvas[y0:y1, x0:x1] = blended.astype(np.uint8)
    return canvas
