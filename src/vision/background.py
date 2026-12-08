"""Background swap for whole-leaf photos on paper (BRACOL, coffee-leaf-diseases).

Every healthy whole leaf in the training data lies on white paper, while the only garden-like photos
are JMuBEN Phoma close-ups. So the model learned "garden background => phoma": real garden photos of
healthy or rusty leaves come out as Phoma with 95% confidence (datasets/field_test). Pasting the paper
leaves into random garden-like scenes while training takes that cue away.

Only numpy + Pillow: it runs inside the DataLoader workers.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

# variants photographed as a whole leaf on paper (metadata.csv `variant`).
# Lesion crops and JMuBEN tiles have no paper around the leaf.
WHOLE_LEAF_VARIANTS = frozenset({"full"})

# garden-like colour sets (RGB): red basalt soil, foliage, leaf litter, deep shade, sky
PALETTES: dict[str, list[tuple[int, int, int]]] = {
    "soil": [(92, 48, 32), (128, 66, 42), (165, 95, 62), (190, 130, 90)],
    "foliage": [(14, 32, 14), (32, 70, 26), (60, 105, 38), (105, 145, 60), (150, 175, 90)],
    "litter": [(58, 44, 30), (95, 72, 46), (140, 108, 70), (175, 145, 100)],
    "shade": [(8, 12, 8), (24, 34, 22), (48, 60, 40)],
    "sky": [(150, 175, 200), (195, 210, 225), (235, 238, 240)],
}
PALETTE_WEIGHTS = {"soil": 0.3, "foliage": 0.3, "litter": 0.2, "shade": 0.15, "sky": 0.05}
MIN_AREA, MAX_AREA = 0.05, 0.90  # leaf share of the image; outside this the mask is not trusted


def _otsu(values: np.ndarray) -> float:
    hist, edges = np.histogram(values, bins=128)
    w = np.cumsum(hist).astype(float)
    mu = np.cumsum(hist * (edges[:-1] + edges[1:]) / 2)
    w0, w1 = w[:-1], w[-1] - w[:-1]
    between = np.where((w0 > 0) & (w1 > 0), (mu[-1] * w0 - mu[:-1] * w[-1]) ** 2 / (w0 * w1 + 1e-9), 0)
    return float(edges[1:][np.argmax(between)])


def leaf_mask(rgb: np.ndarray, min_contrast: float = 30.0) -> np.ndarray | None:
    """Boolean leaf mask of a leaf photographed on plain paper, or None when it cannot be trusted.

    A leaf pixel is far from the colour of the image border (the square padding) *and* looks like plant
    tissue: coloured (green, yellow, brown) or dark. The second test matters for coffee-leaf-diseases, whose
    white paper differs from the grey padding around the photo. Holes inside the leaf are filled.
    """
    img = rgb.astype(np.float32)
    border = np.concatenate([img[:4].reshape(-1, 3), img[-4:].reshape(-1, 3), img[:, :4].reshape(-1, 3),
                             img[:, -4:].reshape(-1, 3)])  # fmt: skip
    dist = np.linalg.norm(img - np.median(border, axis=0), axis=2)
    chroma, value = img.max(axis=2) - img.min(axis=2), img.max(axis=2)
    border_chroma = border.max(axis=1) - border.min(axis=1)
    plant = (chroma > max(25.0, float(np.percentile(border_chroma, 95)) + 8)) | (value < 90)
    fg = (dist > max(_otsu(dist), min_contrast)) & plant
    m = Image.fromarray(fg.astype(np.uint8) * 255)
    m = m.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.MaxFilter(3))  # drop specks of paper texture
    m = m.filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.MinFilter(5))  # close thin gaps along the edge
    # fill holes: whatever the paper around the leaf cannot reach belongs to the leaf
    canvas = Image.new("L", (m.width + 2, m.height + 2), 0)
    canvas.paste(m, (1, 1))
    ImageDraw.floodfill(canvas, (0, 0), 128)
    mask = np.asarray(canvas)[1:-1, 1:-1] != 128
    return mask if MIN_AREA <= mask.mean() <= MAX_AREA else None


def _noise(rng: np.random.Generator, size: int, octaves: int = 4) -> np.ndarray:
    """Smooth value noise in [0, 1]: random grids of growing resolution, upsampled and summed."""
    total = np.zeros((size, size), np.float32)
    for o in range(octaves):
        cells = 2 ** (o + 2)
        grid = Image.fromarray((rng.random((cells, cells)) * 255).astype(np.uint8))
        total += np.asarray(grid.resize((size, size), Image.Resampling.BICUBIC), np.float32) / 255 / 2**o
    total -= total.min()
    return total / max(float(total.max()), 1e-6)


def _colourise(t: np.ndarray, palette: list[tuple[int, int, int]]) -> np.ndarray:
    stops = np.linspace(0, 1, len(palette))
    cols = np.array(palette, np.float32)
    return np.stack([np.interp(t, stops, cols[:, c]) for c in range(3)], axis=2)


def random_background(rng: np.random.Generator, size: int) -> np.ndarray:
    """Garden-like background: noisy colour fields, blurry blobs of foliage, depth-of-field blur."""
    names = list(PALETTE_WEIGHTS)
    weights = np.array(list(PALETTE_WEIGHTS.values()))
    first = names[rng.choice(len(names), p=weights)]
    bg = _colourise(_noise(rng, size), PALETTES[first])
    if rng.random() < 0.6:  # e.g. soil below, foliage above, split by a soft noisy boundary
        second = names[rng.choice(len(names), p=weights)]
        split = np.clip((_noise(rng, size, 2) - 0.5) * 6 + 0.5, 0, 1)[..., None]
        bg = bg * split + _colourise(_noise(rng, size), PALETTES[second]) * (1 - split)
    out = Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(out)
    foliage = PALETTES["foliage"] + PALETTES["shade"]
    for _ in range(int(rng.integers(0, 7))):  # out-of-focus foliage
        cx, cy = rng.integers(0, size, 2)
        a, b = int(rng.integers(size // 16, size // 4)), int(rng.integers(size // 20, size // 8))
        colour = tuple(int(v) for v in foliage[rng.integers(len(foliage))])
        draw.ellipse((cx - a, cy - b, cx + a, cy + b), fill=colour)
    out = out.filter(ImageFilter.GaussianBlur(float(rng.uniform(0.5, 4.0))))
    grain = rng.normal(0, rng.uniform(2, 8), (size, size, 1))
    return np.clip(np.asarray(out, np.float32) + grain, 0, 255).astype(np.uint8)


def paste_leaf(
    canvas: Image.Image,
    rgb: np.ndarray,
    mask: np.ndarray,
    rng: np.random.Generator,
    scale: tuple[float, float],
    inside: bool = True,
) -> None:
    """Paste a leaf turned to any angle, scaled to `scale` of the canvas side, with a soft edge.

    The paper photos always show the leaf lying horizontally; in a garden it points anywhere.
    """
    size = canvas.width
    leaf = Image.fromarray(rgb).convert("RGBA")
    alpha = Image.fromarray(mask.astype(np.uint8) * 255).filter(ImageFilter.MinFilter(3))  # no paper fringe
    alpha = alpha.filter(ImageFilter.GaussianBlur(1.0))
    leaf.putalpha(alpha)
    leaf = leaf.rotate(float(rng.uniform(0, 360)), resample=Image.Resampling.BILINEAR, expand=True)
    leaf = leaf.crop(leaf.getbbox() or (0, 0, leaf.width, leaf.height))
    side = max(8, int(size * rng.uniform(*scale)))
    k = side / max(leaf.size)
    leaf = leaf.resize((max(1, int(leaf.width * k)), max(1, int(leaf.height * k))), Image.Resampling.BILINEAR)
    if inside:  # the diagnosed leaf stays whole in the frame
        x = int(rng.integers(0, size - leaf.width + 1))
        y = int(rng.integers(0, size - leaf.height + 1))
    else:  # background leaves may be cut by the frame
        x, y = (int(v) for v in rng.integers(-side // 2, size - side // 2, 2))
    canvas.paste(leaf, (x, y), leaf)


class BackgroundSwap:
    """Puts whole leaves photographed on paper into a garden-like scene (train-time augmentation).

    The scene: a random background, a few out-of-focus healthy leaves from other photos (`clutter`), then the
    leaf being classified, turned and scaled. Masks are cached per DataLoader worker (they never change).
    """

    def __init__(self, root: Path, clutter: Sequence[str], max_clutter: int = 4) -> None:
        self.root = Path(root)
        self.clutter = list(clutter)
        self.max_clutter = max_clutter
        self._masks: dict[str, tuple[np.ndarray, tuple[int, int]] | None] = {}

    def cut(self, rel_path: str, img: Image.Image | None = None) -> tuple[np.ndarray, np.ndarray] | None:
        """(rgb, mask) of a whole-leaf photo, or None when its mask cannot be trusted."""
        if img is None:
            with Image.open(self.root / rel_path) as im:
                img = im.convert("RGB")
        rgb = np.asarray(img.convert("RGB"))
        if rel_path not in self._masks:
            mask = leaf_mask(rgb) if rgb.shape[0] == rgb.shape[1] else None
            self._masks[rel_path] = None if mask is None else (np.packbits(mask), mask.shape)
        packed = self._masks[rel_path]
        if packed is None:
            return None
        bits, shape = packed
        return rgb, np.unpackbits(bits, count=shape[0] * shape[1]).reshape(shape).astype(bool)

    def __call__(self, img: Image.Image, rel_path: str, rng: np.random.Generator) -> Image.Image:
        leaf = self.cut(rel_path, img)
        if leaf is None:
            return img
        size = leaf[0].shape[0]
        canvas = Image.fromarray(random_background(rng, size))
        for _ in range(int(rng.integers(0, self.max_clutter + 1)) if self.clutter else 0):
            other = self.cut(self.clutter[int(rng.integers(len(self.clutter)))])
            if other is None:
                continue
            layer = Image.new("RGB", canvas.size)
            layer.paste(canvas)
            paste_leaf(layer, other[0], other[1], rng, scale=(0.5, 1.1), inside=False)
            dim = float(rng.uniform(0.45, 0.95))  # background leaves sit in shade and out of focus
            layer = Image.fromarray((np.asarray(layer, np.float32) * dim).astype(np.uint8))
            canvas = Image.blend(
                canvas, layer.filter(ImageFilter.GaussianBlur(float(rng.uniform(1, 4)))), 0.9
            )
        paste_leaf(canvas, leaf[0], leaf[1], rng, scale=(0.7, 1.0))
        return canvas
