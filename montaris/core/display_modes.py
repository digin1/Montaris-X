import numpy as np
from enum import Enum


class DisplayMode(Enum):
    COMPOSITE_RGB = "composite_rgb"
    FALSE_COLOR = "false_color"
    MAX_PROJECTION = "max_projection"
    FIRST_CHANNEL = "first_channel"
    GRAYSCALE = "grayscale"


# Default false-color LUTs: Red, Green, Blue, Cyan, Magenta, Yellow
FALSE_COLOR_LUTS = [
    np.array([1.0, 0.0, 0.0]),  # Red
    np.array([0.0, 1.0, 0.0]),  # Green
    np.array([0.0, 0.0, 1.0]),  # Blue
    np.array([0.0, 1.0, 1.0]),  # Cyan
    np.array([1.0, 0.0, 1.0]),  # Magenta
    np.array([1.0, 1.0, 0.0]),  # Yellow
]


def to_display_uint8(data, display_range=None):
    """Scale an image to uint8 for display.

    ``display_range=(low, high)`` maps low to 0 and high to 255 (ImageJ's
    saved brightness/contrast); values outside are clipped. Without one,
    uint8 is returned unchanged and anything else stretches its own
    min..max (a constant uint16 image becomes black). Both the
    single-channel canvas view and the composite view use this, so a
    channel looks equally bright in either.
    """
    window = None
    if display_range is not None:
        lo, hi = float(display_range[0]), float(display_range[1])
        if hi > lo:
            window = (lo, hi)
    if window is None and data.dtype == np.uint8:
        return data
    if data.dtype in (np.uint8, np.uint16):
        if window is not None:
            mn, mx = window
        else:
            mn, mx = float(data.min()), float(data.max())
            if mx <= mn:
                return np.zeros(data.shape, dtype=np.uint8)
        # One table entry per possible value: same float32 maths as scaling
        # every pixel, without a full-size float32 temporary.
        n = 256 if data.dtype == np.uint8 else 65536
        values = np.arange(n, dtype=np.float32)
        table = (values - mn) * (255.0 / (mx - mn))
        table = np.clip(table, 0, 255).astype(np.uint8)
        if window is not None:
            # float32 rounding can leave the top of the range at 254.
            table[values >= mx] = 255
        return table[data]
    img = data.astype(np.float32)
    mn, mx = window if window is not None else (img.min(), img.max())
    if mx > mn:
        img = (img - mn) * (255.0 / (mx - mn))
    out = np.clip(img, 0, 255).astype(np.uint8)
    if window is not None:
        out[data >= mx] = 255  # as above: the top of the range is full white
    return out


def layer_display_uint8(layer):
    """Return the uint8 grey display copy of an ImageLayer, cached per array.

    Colour (H, W, C) images are averaged to grey first. Uses the layer's
    ``display_range`` when it has one. The cache is keyed on the identity of
    ``layer.data`` and on the range, so it refreshes by itself when the data
    array is replaced (e.g. the Z slider swapping planes). Code that changes
    pixels must assign a new array to ``layer.data``, never write in place.
    """
    data = layer.data
    display_range = getattr(layer, 'display_range', None)
    cached = getattr(layer, '_display_u8_cache', None)
    if cached is not None and cached[0] is data and cached[1] == display_range:
        return cached[2]
    grey = data if data.ndim == 2 else data.mean(axis=2).astype(data.dtype)
    u8 = to_display_uint8(grey, display_range)
    layer._display_u8_cache = (data, display_range, u8)
    return u8


# Images at or above this many pixels are composited in row blocks on the
# shared worker pool.
_PARALLEL_MIN_PIXELS = 1_000_000
_ROW_BLOCK = 256


class DisplayCompositor:
    """Composites multiple image channels into a display image."""

    def __init__(self):
        self.mode = DisplayMode.FALSE_COLOR
        self.channel_luts = {}  # channel_index -> np.array([r, g, b]) 0-1

    def set_lut(self, channel_idx, rgb):
        self.channel_luts[channel_idx] = np.array(rgb, dtype=np.float32)

    def compose(self, channels, mode=None):
        """Compose list of 2D numpy arrays into an RGB uint8 image.

        Args:
            channels: list of 2D numpy arrays (grayscale channel data)
            mode: override display mode, or use self.mode

        Returns:
            np.ndarray of shape (H, W, 3) dtype uint8
        """
        if not channels:
            return np.zeros((1, 1, 3), dtype=np.uint8)

        mode = mode or self.mode
        h, w = channels[0].shape[:2]

        if mode == DisplayMode.FIRST_CHANNEL:
            return self._to_rgb(channels[0])

        if mode == DisplayMode.GRAYSCALE:
            if len(channels) == 1:
                return self._to_rgb(channels[0])
            # Average all channels
            stacked = np.stack([self._normalize(c) for c in channels], axis=0)
            avg = stacked.mean(axis=0)
            return self._to_rgb_from_float(avg)

        if mode == DisplayMode.MAX_PROJECTION:
            stacked = np.stack([self._normalize(c) for c in channels], axis=0)
            projected = stacked.max(axis=0)
            return self._to_rgb_from_float(projected)

        if mode == DisplayMode.COMPOSITE_RGB:
            if len(channels) > 2:
                from montaris.core.workers import get_pool
                futures = [get_pool().submit(self._normalize, ch) for ch in channels]
                norms = [f.result() for f in futures]
            else:
                norms = [self._normalize(ch) for ch in channels]
            result = np.zeros((h, w, 3), dtype=np.float32)
            for i, norm in enumerate(norms):
                if i < 3:
                    result[:, :, i] = norm
                else:
                    result += norm[:, :, np.newaxis] / 3.0
            result = np.clip(result * 255, 0, 255).astype(np.uint8)
            return result

        if mode == DisplayMode.FALSE_COLOR:
            luts = [self.channel_luts.get(i, FALSE_COLOR_LUTS[i % len(FALSE_COLOR_LUTS)])
                    for i in range(len(channels))]
            if all(ch.dtype == np.uint8 and ch.ndim == 2 and ch.shape == (h, w)
                   for ch in channels):
                return self._false_color_uint8(channels, luts)
            if len(channels) > 2:
                from montaris.core.workers import get_pool

                def _norm_and_tint(ch, lut):
                    norm = self._normalize(ch)
                    return norm[:, :, np.newaxis] * lut[np.newaxis, np.newaxis, :]

                futures = [get_pool().submit(_norm_and_tint, ch, luts[i])
                           for i, ch in enumerate(channels)]
                result = np.zeros((h, w, 3), dtype=np.float32)
                for f in futures:
                    result += f.result()
            else:
                result = np.zeros((h, w, 3), dtype=np.float32)
                for i, ch in enumerate(channels):
                    norm = self._normalize(ch)
                    result += norm[:, :, np.newaxis] * luts[i][np.newaxis, np.newaxis, :]
            result = np.clip(result * 255, 0, 255).astype(np.uint8)
            return result

        return self._to_rgb(channels[0])

    @staticmethod
    def _false_color_uint8(channels, luts):
        """Additive colour composite of uint8 channels via 256-entry tables.

        Each channel adds ``round(value * colour)`` to R, G and B, and the
        sum is clipped at 255. Uses uint16 tables instead of float32 images
        (several GB for a large montage), and works in row blocks on the
        worker pool for big images.
        """
        h, w = channels[0].shape
        ramp = np.arange(256, dtype=np.float32)[:, None]
        tables = [
            np.clip(np.rint(ramp * np.asarray(lut, dtype=np.float32)[None, :]),
                    0, 255).astype(np.uint16)
            for lut in luts
        ]
        out = np.empty((h, w, 3), dtype=np.uint8)

        def _rows(y0, y1):
            acc = tables[0][channels[0][y0:y1]]
            for table, ch in zip(tables[1:], channels[1:]):
                acc += table[ch[y0:y1]]
            np.minimum(acc, 255, out=acc)
            out[y0:y1] = acc

        if h * w < _PARALLEL_MIN_PIXELS:
            _rows(0, h)
        else:
            from montaris.core.workers import get_pool
            futures = [get_pool().submit(_rows, y0, min(h, y0 + _ROW_BLOCK))
                       for y0 in range(0, h, _ROW_BLOCK)]
            for f in futures:
                f.result()
        return out

    def _normalize(self, data):
        """Normalize data to 0-1 float based on dtype range."""
        if data.dtype == np.uint8:
            return data.astype(np.float32) / 255.0
        elif data.dtype == np.uint16:
            return data.astype(np.float32) / 65535.0
        else:
            data = data.astype(np.float32)
            mn, mx = data.min(), data.max()
            if mx > mn:
                return (data - mn) / (mx - mn)
            if mx > 0:
                return np.full_like(data, 0.5)
            return np.zeros_like(data)

    def _to_rgb(self, data):
        """Convert single channel to RGB uint8."""
        if data.dtype != np.uint8:
            data = (self._normalize(data) * 255).astype(np.uint8)
        h, w = data.shape[:2]
        rgb = np.zeros((h, w, 3), dtype=np.uint8)
        rgb[:, :, 0] = data
        rgb[:, :, 1] = data
        rgb[:, :, 2] = data
        return rgb

    def _to_rgb_from_float(self, data):
        """Convert 0-1 float to RGB uint8."""
        gray = np.clip(data * 255, 0, 255).astype(np.uint8)
        h, w = gray.shape
        rgb = np.zeros((h, w, 3), dtype=np.uint8)
        rgb[:, :, 0] = gray
        rgb[:, :, 1] = gray
        rgb[:, :, 2] = gray
        return rgb
