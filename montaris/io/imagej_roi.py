"""Read/write ImageJ binary ROI format.

ImageJ ROI format specification:
- 4-byte magic: "Iout"
- 2-byte version
- 1-byte type (0=polygon, 1=rect, 2=oval, 3=line, 7=freehand, 10=point)
- Coordinates as 16-bit signed integers (or 32-bit float with subpixel flag)

Coordinates follow ImageJ: pixel (x, y) covers [x, x+1) x [y, y+1), and a
polygon ROI holds the pixels whose centres (x + 0.5, y + 0.5) are inside it.
Masks are exported as outlines along pixel edges (as ImageJ's wand traces
them), so exporting and importing a mask gives back exactly the same pixels.
"""

import operator
import struct
import io
import numpy as np
from pathlib import Path

# ROI types
ROI_POLYGON = 0
ROI_RECT = 1
ROI_OVAL = 2
ROI_LINE = 3
ROI_FREEHAND = 7
ROI_TRACED = 8
ROI_COMPOSITE = 9
ROI_POINT = 10

MAGIC = b'Iout'
VERSION = 228


def read_imagej_roi(path_or_bytes):
    """Read a single ImageJ .roi file.

    Args:
        path_or_bytes: file path string/Path or bytes

    Returns:
        dict with keys: 'type', 'top', 'left', 'bottom', 'right',
                        'x_coords', 'y_coords', 'name'
    """
    if isinstance(path_or_bytes, (str, Path)):
        with open(path_or_bytes, 'rb') as f:
            data = f.read()
    else:
        data = path_or_bytes

    if len(data) < 64:
        raise ValueError("ROI data too short")

    buf = io.BytesIO(data)

    magic = buf.read(4)
    if magic != MAGIC:
        raise ValueError(f"Invalid ROI magic: {magic}")

    version = struct.unpack('>H', buf.read(2))[0]
    roi_type = struct.unpack('B', buf.read(1))[0]
    buf.read(1)  # padding

    top = struct.unpack('>h', buf.read(2))[0]
    left = struct.unpack('>h', buf.read(2))[0]
    bottom = struct.unpack('>h', buf.read(2))[0]
    right = struct.unpack('>h', buf.read(2))[0]

    n_coords = struct.unpack('>H', buf.read(2))[0]

    # Check for composite ROI (shape_roi_size at offset 36)
    buf.seek(36)
    shape_roi_size = struct.unpack('>i', buf.read(4))[0]
    is_composite = shape_roi_size > 0

    # Skip to offset 64 where coordinates/shape data start
    buf.seek(64)

    x_coords = None
    y_coords = None
    paths = None

    if is_composite:
        # Composite ROI: read float path segments
        shape_array = []
        for _ in range(shape_roi_size):
            val = struct.unpack('>f', buf.read(4))[0]
            shape_array.append(val)

        paths = []
        current_path = None
        i = 0
        while i < len(shape_array):
            seg_type = int(shape_array[i])
            if seg_type == 0:  # SEG_MOVETO
                if current_path is not None:
                    paths.append(current_path)
                current_path = []
                current_path.append((shape_array[i + 1], shape_array[i + 2]))
                i += 3
            elif seg_type == 1:  # SEG_LINETO
                if current_path is not None:
                    current_path.append((shape_array[i + 1], shape_array[i + 2]))
                i += 3
            elif seg_type == 4:  # SEG_CLOSE
                if current_path is not None:
                    paths.append(current_path)
                    current_path = None
                i += 1
            else:
                i += 1
        if current_path is not None:
            paths.append(current_path)

    elif roi_type in (ROI_POLYGON, ROI_FREEHAND, ROI_TRACED) and n_coords > 0:
        x_coords = np.array(
            [struct.unpack('>h', buf.read(2))[0] for _ in range(n_coords)],
            dtype=np.int32
        )
        y_coords = np.array(
            [struct.unpack('>h', buf.read(2))[0] for _ in range(n_coords)],
            dtype=np.int32
        )
        # Coordinates are relative to (left, top)
        x_coords += left
        y_coords += top

    result = {
        'type': roi_type,
        'top': top,
        'left': left,
        'bottom': bottom,
        'right': right,
        'n_coords': n_coords,
        'x_coords': x_coords,
        'y_coords': y_coords,
        'paths': paths,
        'name': '',
    }
    return result


def _build_roi_bytes(roi_dict):
    """Build binary ROI data from a roi_dict. Supports both simple and composite ROIs."""
    buf = io.BytesIO()

    roi_type = roi_dict.get('type', ROI_RECT)
    top = roi_dict['top']
    left = roi_dict['left']
    bottom = roi_dict['bottom']
    right = roi_dict['right']
    paths = roi_dict.get('paths')
    x_coords = roi_dict.get('x_coords')
    y_coords = roi_dict.get('y_coords')
    n_coords = len(x_coords) if x_coords is not None else 0

    # Build shape array for composite ROIs
    shape_floats = []
    if paths:
        for path in paths:
            if len(path) < 3:
                continue
            shape_floats.append(0.0)  # SEG_MOVETO
            shape_floats.append(float(path[0][0]))
            shape_floats.append(float(path[0][1]))
            for x, y in path[1:]:
                shape_floats.append(1.0)  # SEG_LINETO
                shape_floats.append(float(x))
                shape_floats.append(float(y))
            shape_floats.append(4.0)  # SEG_CLOSE

    shape_roi_size = len(shape_floats)
    # ImageJ requires type=rect for composite (shape) ROIs
    wire_type = ROI_RECT if shape_roi_size > 0 else roi_type

    # Header (offset 0)
    buf.write(MAGIC)
    buf.write(struct.pack('>H', VERSION))
    buf.write(struct.pack('B', wire_type))
    buf.write(b'\x00')  # padding

    # Bounding box + n_coords (offset 8)
    buf.write(struct.pack('>h', top))
    buf.write(struct.pack('>h', left))
    buf.write(struct.pack('>h', bottom))
    buf.write(struct.pack('>h', right))
    buf.write(struct.pack('>H', n_coords))

    # Pad from current position to offset 36
    current = buf.tell()  # should be 18
    buf.write(b'\x00' * (36 - current))

    # shape_roi_size at offset 36
    buf.write(struct.pack('>i', shape_roi_size))

    # Pad to 64 bytes
    current = buf.tell()  # should be 40
    buf.write(b'\x00' * (64 - current))

    # Data section (offset 64)
    if shape_roi_size > 0:
        for val in shape_floats:
            buf.write(struct.pack('>f', val))
    elif roi_type in (ROI_POLYGON, ROI_FREEHAND, ROI_TRACED) and n_coords > 0:
        for x in x_coords:
            buf.write(struct.pack('>h', int(x) - left))
        for y in y_coords:
            buf.write(struct.pack('>h', int(y) - top))

    return buf.getvalue()


def write_imagej_roi(roi_dict, path):
    """Write a single ImageJ .roi file (built first: a failure leaves no
    empty file behind)."""
    data = _build_roi_bytes(roi_dict)
    with open(path, 'wb') as f:
        f.write(data)


def write_imagej_roi_bytes(roi_dict):
    """Write a single ImageJ ROI to bytes (for ZIP export)."""
    return _build_roi_bytes(roi_dict)


def _edge_outline(contour, top, left):
    """One find_contours outline as the pixel-edge polygon around the same
    pixels: integer pixel-corner coordinates in full-mask space.

    ``contour`` comes from find_contours on a 0/1 mask padded by one pixel
    and cropped at (top, left), at level 0.5: its points are the midpoints
    of the pixel edges between inside and outside pixels. Two consecutive
    midpoints on edges at right angles meet at the pixel corner between
    them; the outline is those corners, in order.
    """
    pts = np.asarray(contour, dtype=np.float64)
    if len(pts) > 1 and np.array_equal(pts[0], pts[-1]):
        pts = pts[:-1]
    # (row, col) in the padded crop -> corner space of the crop (-1 padding,
    # +0.5 centre -> corner); exact halves and wholes, so test exactly here
    # (an absolute coordinate like 50000.5 defeats a relative tolerance).
    xs = pts[:, 1] - 0.5
    ys = pts[:, 0] - 0.5
    on_vertical_edge = xs == np.floor(xs)               # x whole, y half-way
    nxt = np.roll(np.arange(len(xs)), -1)
    i = np.flatnonzero(on_vertical_edge != on_vertical_edge[nxt])   # the turns
    j = nxt[i]
    cx = np.where(on_vertical_edge[i], xs[i], xs[j])
    cy = np.where(on_vertical_edge[i], ys[j], ys[i])
    return cx.astype(np.int32) + int(left), cy.astype(np.int32) + int(top)


_FILL_BATCH = 1 << 22        # crossings handled at a time (bounds memory)
_X_CROSSING_EPSILON = 1e-8   # ImageJ's nudge: a centre on a left edge is out


def _fill_pixel_centres(polygons, height, width, *, sample_stride=(1, 1)):
    """uint8 mask of the pixels inside ``polygons`` (a list of (xs, ys)
    vertex arrays), even-odd over all of them, by ImageJ's PolygonFiller
    rule: a pixel is in if its centre (x + 0.5, y + 0.5) is inside; a centre
    exactly on a left edge is out and on a right edge in; on a top edge out
    and on a bottom edge in. A pixel-edge outline therefore fills exactly
    the pixels it was traced from.

    Each edge toggles, in every row of pixel centres it crosses, the first
    pixel at or right of the crossing; a cumulative XOR along each row then
    gives the parity. Only rows inside the image are visited, in batches of
    at most _FILL_BATCH crossings, so memory stays bounded by the mask. A
    path with a non-finite coordinate is corrupt and is skipped.

    ``sample_stride`` (sx, sy): the polygons are in full-size pixels and the
    mask is the image shown at that downsampling (``data[::sy, ::sx]``).
    Only the shown rows are visited and each crossing moves to the first
    shown column at or after it, so the result equals the full-size fill
    sampled the same way, decision for decision.
    """
    mask = np.zeros((height, width), dtype=np.uint8)
    if height <= 0 or width <= 0:
        return mask
    flat = mask.reshape(-1)
    stride_x, stride_y = sample_stride
    for xs, ys in polygons:
        x0 = np.asarray(xs, dtype=np.float64)
        y0 = np.asarray(ys, dtype=np.float64)
        if len(x0) < 3 or not (np.isfinite(x0).all() and np.isfinite(y0).all()):
            continue
        x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
        r0, r1 = np.floor(y0 + 0.5), np.floor(y1 + 0.5)      # ImageJ: Math.round
        keep = r0 != r1                                       # horizontal edges cross no row
        x0, y0, x1, y1, r0, r1 = (a[keep] for a in (x0, y0, x1, y1, r0, r1))
        down = r0 > r1                                        # order each edge top -> bottom
        x0, x1 = np.where(down, x1, x0), np.where(down, x0, x1)
        y0, y1 = np.where(down, y1, y0), np.where(down, y0, y1)
        r0, r1 = np.minimum(r0, r1), np.maximum(r0, r1)
        edge_height = y1 - y0
        if stride_y != 1:                                     # full-size rows -> shown rows
            r0, r1 = np.ceil(r0 / stride_y), np.ceil(r1 / stride_y)
        first = np.clip(r0, 0, height).astype(np.int64)       # rows inside the image only
        n = np.clip(r1, 0, height).astype(np.int64) - first
        live = np.flatnonzero(n > 0)
        if live.size == 0:
            continue
        counts = n[live]
        ends = np.cumsum(counts)
        starts = ends - counts
        total = int(ends[-1])
        for b0 in range(0, total, _FILL_BATCH):               # a batch may split an edge
            b1 = min(total, b0 + _FILL_BATCH)
            lo = int(np.searchsorted(ends, b0, side='right'))
            hi = int(np.searchsorted(ends, b1 - 1, side='right')) + 1
            take = np.minimum(ends[lo:hi], b1) - np.maximum(starts[lo:hi], b0)
            e = np.repeat(live[lo:hi], take)
            rows = first[e] + (np.arange(b0, b1, dtype=np.int64)
                               - np.repeat(starts[lo:hi], take))
            # x at the row centre: each end weighted by the distance to the
            # other (stays exact when an end is very far away)
            yc = rows * stride_y + 0.5
            from_top, to_bottom = yc - y0[e], y1[e] - yc
            xc = (x0[e] * to_bottom + x1[e] * from_top) / edge_height[e] + _X_CROSSING_EPSILON
            cols = np.floor(xc + 0.5)
            if stride_x != 1:                                 # first shown column at/after it
                cols = np.ceil(cols / stride_x)
            cols = np.maximum(cols, 0)
            seen = cols < width                               # toggles past the edge change nothing
            idx, count = np.unique(rows[seen] * width + cols[seen].astype(np.int64),
                                   return_counts=True)
            flat[idx[(count & 1) == 1]] ^= np.uint8(255)
    np.bitwise_xor.accumulate(mask, axis=1, out=mask)
    return mask


def mask_to_imagej_roi(mask, name="", bbox=None):
    """Convert a binary mask to an ImageJ ROI dict.

    The outline runs along pixel edges (integer pixel-corner coordinates,
    as ImageJ's wand traces it), so the ROI holds exactly the mask's pixels.
    Single outline → traced ROI with x/y coords.
    Several outlines (holes, separate pieces) → composite ROI with paths.

    Args:
        mask: 2D uint8 array
        name: ROI name string
        bbox: optional (top, bottom, left, right) tuple to skip full-mask scan
    """
    from skimage.measure import find_contours

    if bbox is not None:
        top, bottom, left, right = bbox
    else:
        ys, xs = np.where(mask > 0)
        if len(ys) == 0:
            return None
        top = int(ys.min())
        bottom = int(ys.max()) + 1
        left = int(xs.min())
        right = int(xs.max()) + 1

    submask = mask[top:bottom, left:right]
    if not submask.any():
        return None

    # A 0/1 mask, padded with zeros so outlines close at the crop's border:
    # at level 0.5 the outline points fall exactly half-way between pixels.
    padded = np.pad((submask > 0).astype(np.float32), 1, mode='constant')
    contours = find_contours(padded, 0.5)
    if not contours:
        return None
    outlines = [_edge_outline(c, top, left) for c in contours]

    if len(outlines) == 1:
        x_coords, y_coords = outlines[0]
        return {
            'type': ROI_TRACED,
            'top': top,
            'left': left,
            'bottom': bottom,
            'right': right,
            'x_coords': x_coords,
            'y_coords': y_coords,
            'paths': None,
            'name': name,
        }
    else:
        # Several outlines → composite ROI (written as rect+shape data)
        paths = [list(zip(xs.astype(float).tolist(), ys.astype(float).tolist()))
                 for xs, ys in outlines]
        return {
            'type': ROI_RECT,
            'top': top,
            'left': left,
            'bottom': bottom,
            'right': right,
            'x_coords': None,
            'y_coords': None,
            'paths': paths,
            'name': name,
        }


def imagej_roi_to_mask(roi_dict, width, height, *, sample_stride=1):
    """Convert an ImageJ ROI dict to a binary mask.

    Args:
        roi_dict: dict from read_imagej_roi
        width, height: mask dimensions
        sample_stride: n > 1 when ``roi_dict`` is in full-size pixels and the
            mask is the image shown at n x downsampling (``data[::n, ::n]``):
            the mask then holds exactly the shown pixels of the full-size ROI.

    Returns:
        uint8 mask array
    """
    n = operator.index(sample_stride)
    if n < 1:
        raise ValueError("sample_stride must be a positive integer")
    n = min(n, np.iinfo(np.intp).max)    # any larger step also shows only pixel 0
    # Composite ROI: several sub-paths, even-odd over all of them
    paths = roi_dict.get('paths')
    if paths:
        return _fill_pixel_centres(
            [([p[0] for p in path], [p[1] for p in path]) for path in paths],
            height, width, sample_stride=(n, n))

    roi_type = roi_dict['type']
    if roi_type in (ROI_POLYGON, ROI_FREEHAND, ROI_TRACED):
        x_coords = roi_dict.get('x_coords')
        y_coords = roi_dict.get('y_coords')
        if x_coords is not None and y_coords is not None and len(x_coords) >= 3:
            return _fill_pixel_centres([(x_coords, y_coords)], height, width,
                                       sample_stride=(n, n))
        return np.zeros((height, width), dtype=np.uint8)

    mask = np.zeros((height, width), dtype=np.uint8)

    def shown(i):
        # first shown pixel at or after full-size pixel i (n == 1: i itself)
        return -(-int(i) // n)

    # Rect/oval geometry: the header box, or its exact scaled values
    top, left, bottom, right = roi_dict.get(
        'shape_bounds', (roi_dict['top'], roi_dict['left'],
                         roi_dict['bottom'], roi_dict['right']))

    if roi_type == ROI_RECT:
        # pixels whose centres are inside (ImageJ's rounding), clamped
        y0, y1 = (min(height, max(0, shown(np.floor(v + 0.5)))) for v in (top, bottom))
        x0, x1 = (min(width, max(0, shown(np.floor(v + 0.5)))) for v in (left, right))
        if y1 > y0 and x1 > x0:
            mask[y0:y1, x0:x1] = 255

    elif roi_type == ROI_OVAL:
        # pixels whose centres are inside the ellipse (boundary included),
        # in differences to the bounds so a centre on the boundary stays on it;
        # downsampled, the centres of the full-size pixels shown are tested
        width_x, width_y = right - left, bottom - top
        if width_x > 0 and width_y > 0:
            by1, by2 = max(0, shown(np.floor(top))), min(height, shown(np.ceil(bottom)))
            bx1, bx2 = max(0, shown(np.floor(left))), min(width, shown(np.ceil(right)))
            if by1 < by2 and bx1 < bx2:
                yy, xx = np.ogrid[by1:by2, bx1:bx2]
                xc, yc = xx * n + 0.5, yy * n + 0.5
                dx = (xc - left) - (right - xc)
                dy = (yc - top) - (bottom - yc)
                wx2, wy2 = width_x ** 2, width_y ** 2
                inside = dx ** 2 * wy2 + dy ** 2 * wx2 <= wx2 * wy2
                mask[by1:by2, bx1:bx2][inside] = 255

    return mask


def scale_roi_dict(roi_dict, sx, sy, *, sample_origin=False, source_ds=1):
    """Scale all coordinates in an ImageJ ROI dict. Returns a new dict.

    Outline coordinates stay fractional (the fill uses pixel centres); the
    header box is widened to whole pixels around them.

    ``sample_origin``: the target is a downsampled image that shows every
    n-th full-size pixel from the first (``data[::n]``). Each target pixel
    then tests the full-size pixel it shows, so an ROI keeps pixels in a
    last, partial row or column of blocks. ``source_ds`` is the downsample
    factor the ROI's own coordinates were drawn at (a session saved at 2x:
    2); imported files are full size (1). For a full-size outline the exact
    way is ``imagej_roi_to_mask(..., sample_stride=n)``, which fills it on
    the full-size grid; scaled outlines can differ from that by a pixel only
    where a crossing lies within ~1e-8 px of a pixel centre.
    """
    import math

    def scaled(v, f):
        # target centre j + 0.5 <-> full-size pixel j * n + 0.5
        return v * f + ((1.0 - f / source_ds) / 2.0 if sample_origin else 0.0)

    d = dict(roi_dict)
    top, left, bottom, right = d.get(
        'shape_bounds', (d['top'], d['left'], d['bottom'], d['right']))
    top, bottom = scaled(top, sy), scaled(bottom, sy)
    left, right = scaled(left, sx), scaled(right, sx)
    if d.get('type') in (ROI_RECT, ROI_OVAL) and not d.get('paths'):
        d['shape_bounds'] = (top, left, bottom, right)    # the exact geometry
    d['top'] = int(math.floor(top))
    d['bottom'] = int(math.ceil(bottom))
    d['left'] = int(math.floor(left))
    d['right'] = int(math.ceil(right))
    if d.get('x_coords') is not None:
        d['x_coords'] = scaled(np.asarray(d['x_coords'], dtype=np.float64), sx)
        d['y_coords'] = scaled(np.asarray(d['y_coords'], dtype=np.float64), sy)
    if d.get('paths'):
        d['paths'] = [[(scaled(x, sx), scaled(y, sy)) for x, y in p] for p in d['paths']]
    return d


def legacy_session_roi_to_mask(roi_dict, width, height, scale=None):
    """Rasterize an ROI from a session saved by Montaris-X 2.3.0 or earlier
    exactly as those versions restored it (so restoring an old session
    after the upgrade shows what it showed before, and no small ROI
    vanishes). Their outlines ran through rounded pixel centres, filled
    boundary-inclusive; ``scale`` was applied by truncating to integers.
    Sessions saved since are pixel-edge outlines: use imagej_roi_to_mask.
    """
    from PIL import Image, ImageDraw
    d = dict(roi_dict)
    if scale is not None:
        d['top'], d['bottom'] = int(d['top'] * scale), int(d['bottom'] * scale)
        d['left'], d['right'] = int(d['left'] * scale), int(d['right'] * scale)
        if d.get('x_coords') is not None:
            d['x_coords'] = (np.asarray(d['x_coords']) * scale).astype(np.int32)
            d['y_coords'] = (np.asarray(d['y_coords']) * scale).astype(np.int32)
        if d.get('paths'):
            d['paths'] = [[(x * scale, y * scale) for x, y in p] for p in d['paths']]
    mask = np.zeros((height, width), dtype=np.uint8)
    paths = d.get('paths')
    if not paths and d.get('type') in (ROI_POLYGON, ROI_FREEHAND, ROI_TRACED) \
            and d.get('x_coords') is not None and len(d['x_coords']) >= 3:
        paths = [list(zip(np.asarray(d['x_coords']).tolist(),
                          np.asarray(d['y_coords']).tolist()))]
    if not paths:
        top, left, bottom, right = d['top'], d['left'], d['bottom'], d['right']
        if d.get('type') == ROI_RECT:                  # 2.3.0's slice, as it was
            mask[max(0, top):min(height, bottom), max(0, left):min(width, right)] = 255
        elif d.get('type') == ROI_OVAL:                # 2.3.0's corner sampling
            cy, cx = (top + bottom) / 2.0, (left + right) / 2.0
            ry, rx = (bottom - top) / 2.0, (right - left) / 2.0
            if rx > 0 and ry > 0:
                by1, by2 = max(0, int(cy - ry)), min(height, int(cy + ry) + 1)
                bx1, bx2 = max(0, int(cx - rx)), min(width, int(cx + rx) + 1)
                if by1 < by2 and bx1 < bx2:
                    yy, xx = np.ogrid[by1:by2, bx1:bx2]
                    inside = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1.0
                    mask[by1:by2, bx1:bx2][inside] = 255
        return mask
    for path in paths:
        if len(path) < 3:
            continue
        xs = [p[0] for p in path]
        ys = [p[1] for p in path]
        x0 = max(0, int(min(xs)))
        y0 = max(0, int(min(ys)))
        x1 = min(width, int(max(xs)) + 2)
        y1 = min(height, int(max(ys)) + 2)
        # as in 2.3.0: a path outside the image raises here (an empty crop),
        # and the session restore then skips that ROI as it did
        img = Image.new('L', (x1 - x0, y1 - y0), 0)
        ImageDraw.Draw(img).polygon([(round(x) - x0, round(y) - y0) for x, y in path], fill=255)
        mask[y0:y1, x0:x1] ^= np.array(img)
    return mask


def looks_like_legacy_session_roi(roi_dict):
    """True for an ROI written by Montaris-X 2.3.0 or earlier: a freehand
    outline through rounded pixel centres, or composite paths of fractional
    contour points. 2.3.1+ writes traced outlines and composite paths with
    whole-number pixel corners. Lets a session folder that holds both kinds
    (a save interrupted part-way over an old session) restore each file by
    its own format."""
    paths = roi_dict.get('paths')
    if paths:
        return any(float(v) != np.floor(v) for path in paths for pt in path for v in pt)
    # 2.3.1+ never writes these into a session: any found in an unmarked one
    # keep 2.3.0's rasterization too
    return roi_dict.get('type') in (ROI_POLYGON, ROI_RECT, ROI_OVAL, ROI_FREEHAND)
