"""ImageJ ROI export/import is exact: a mask exported as a .roi (ZIP export,
session save) and read back holds the same pixels. Until 2.3.1 every round
trip grew ROIs by a ring of boundary pixels -- a disk by ~3%, a 3-pixel-wide
line by ~67% -- and sessions store 2D ROIs this way, so each save/restore
grew them again."""
import zipfile

import numpy as np
import pytest
from scipy.ndimage import binary_opening

from montaris.io.imagej_roi import (
    ROI_TRACED, imagej_roi_to_mask, mask_to_imagej_roi, read_imagej_roi,
    scale_roi_dict, write_imagej_roi_bytes,
)


def _round_trip(mask, bbox=None):
    roi = mask_to_imagej_roi(mask.astype(np.uint8) * 255, "r", bbox=bbox)
    back = read_imagej_roi(write_imagej_roi_bytes(roi))
    return imagej_roi_to_mask(back, mask.shape[1], mask.shape[0]) > 0


def _shapes():
    H, W = 90, 120
    yy, xx = np.mgrid[:H, :W]
    out = {
        "disk": (yy - 45) ** 2 + (xx - 60) ** 2 <= 30 ** 2,
        "3-px line": (yy >= 40) & (yy < 43) & (xx >= 5) & (xx < 115),
        "1-px diagonal": (yy == xx) & (xx < 80),
        "single pixel": (yy == 7) & (xx == 9),
        "ring (a hole)": ((yy - 45) ** 2 + (xx - 60) ** 2 <= 30 ** 2)
                         & ((yy - 45) ** 2 + (xx - 60) ** 2 > 12 ** 2),
        "touches every edge": (yy == 0) | (xx == 0) | (yy == H - 1) | (xx == W - 1),
        "checkerboard": ((yy + xx) % 2 == 0) & (yy < 10) & (xx < 10),
    }
    rng = np.random.default_rng(7)
    for k in range(12):
        m = rng.random((H, W)) < rng.uniform(0.2, 0.8)
        out[f"noise {k}"] = binary_opening(m) if k % 2 else m
    return out


@pytest.mark.parametrize("name, mask", list(_shapes().items()))
def test_a_mask_exported_and_read_back_is_unchanged(name, mask):
    if not mask.any():
        pytest.skip("empty")
    np.testing.assert_array_equal(_round_trip(mask), mask)


def test_saving_and_restoring_a_session_keeps_rois_exactly(tmp_path):
    """The session save writes each ROI cropped and offset; restore reads it
    back. Three cycles: still the same pixels."""
    from montaris.app import _save_session_from_snapshots
    from montaris.io.imagej_roi import read_imagej_roi as read
    H, W = 90, 120
    shapes = {k: v for k, v in _shapes().items() if v.any()}
    masks = {k: v.astype(np.uint8) * 255 for k, v in shapes.items()}
    for cycle in range(3):
        snaps = []
        for name, m in masks.items():
            ys, xs = np.nonzero(m)
            bbox = (int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1)
            snaps.append({"name": name, "bbox": bbox,
                          "crop": m[bbox[0]:bbox[1], bbox[2]:bbox[3]].copy()})
        folder = tmp_path / f"cycle{cycle}"
        _save_session_from_snapshots(str(folder), snaps, {"roi_names": list(masks)})
        files = sorted(p for p in folder.iterdir() if p.suffix == ".roi")
        assert len(files) == len(masks)
        masks = {name: imagej_roi_to_mask(read(str(p)), W, H)
                 for name, p in zip(masks, files)}
    for name, m in masks.items():
        np.testing.assert_array_equal(m > 0, shapes[name], err_msg=name)


def test_an_imagej_traced_outline_holds_the_pixels_inside_it():
    """ImageJ's convention: pixel (x, y) covers [x, x+1) x [y, y+1) and a
    pixel belongs to a polygon if its centre is inside. A wand-traced 5x4
    block is the outline (10, 20)-(15, 20)-(15, 24)-(10, 24)."""
    roi = {"type": ROI_TRACED, "top": 20, "left": 10, "bottom": 24, "right": 15,
           "x_coords": np.array([10, 15, 15, 10]), "y_coords": np.array([20, 20, 24, 24]),
           "paths": None}
    m = imagej_roi_to_mask(roi, 40, 40) > 0
    want = np.zeros((40, 40), bool)
    want[20:24, 10:15] = True
    np.testing.assert_array_equal(m, want)
    # A triangle (0,0)-(5,0)-(0,4): pixel (c, r) is in iff its centre is,
    # (c+.5)/5 + (r+.5)/4 < 1 -- no centre lies on an edge (worked by hand).
    tri = {"type": ROI_TRACED, "top": 0, "left": 0, "bottom": 4, "right": 5,
           "x_coords": np.array([0, 5, 0]), "y_coords": np.array([0, 0, 4]), "paths": None}
    got = imagej_roi_to_mask(tri, 7, 6) > 0
    want = np.zeros((6, 7), bool)
    for r, ncols in enumerate((4, 3, 2, 1)):
        want[r, :ncols] = True
    np.testing.assert_array_equal(got, want)


def test_scaling_an_outline_by_two_gives_the_doubled_pixels():
    """Exported at a downsampled size and restored at full size (x2)."""
    mask = _shapes()["disk"][::2, ::2]
    roi = read_imagej_roi(write_imagej_roi_bytes(mask_to_imagej_roi(mask.astype(np.uint8) * 255)))
    big = imagej_roi_to_mask(scale_roi_dict(roi, 2, 2), mask.shape[1] * 2, mask.shape[0] * 2) > 0
    np.testing.assert_array_equal(big, np.kron(mask, np.ones((2, 2), bool)))


def test_a_zip_roi_touching_the_image_edge_comes_back_unscaled(app, tmp_path):
    """An outline reaching the right and bottom edges has x == width and
    y == height; the ZIP import must not take that as 'bigger than the
    image' and scale everything down."""
    from montaris.layers import ImageLayer
    H, W = 60, 80
    app.layer_stack.set_image(ImageLayer("img", np.zeros((H, W), np.uint8)))
    app.canvas.refresh_image()
    mask = np.zeros((H, W), bool)
    mask[30:, 50:] = True                                 # the bottom-right corner block
    path = tmp_path / "edge.zip"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("corner.roi", write_imagej_roi_bytes(mask_to_imagej_roi(mask.astype(np.uint8) * 255, "corner")))
    app.import_roi_zip(str(path))
    imported = [r for r in app.layer_stack.roi_layers if r.name.startswith("corner")]
    assert len(imported) == 1
    np.testing.assert_array_equal(imported[0].mask > 0, mask)


# ── ImageJ's fill rule ──────────────────────────────────────────────────

def _inside_even_odd(px, py, xs, ys):
    """Independent point-in-polygon (even-odd ray casting to the right)."""
    inside = False
    n = len(xs)
    for k in range(n):
        x0, y0, x1, y1 = xs[k], ys[k], xs[(k + 1) % n], ys[(k + 1) % n]
        if (y0 > py) != (y1 > py) and px < x0 + (py - y0) * (x1 - x0) / (y1 - y0):
            inside = not inside
    return inside


def test_fractional_polygons_fill_the_pixels_whose_centres_are_inside():
    from montaris.io.imagej_roi import _fill_pixel_centres
    rng = np.random.default_rng(3)
    for _ in range(40):
        k = int(rng.integers(3, 12))
        xs, ys = rng.uniform(-4, 24, k), rng.uniform(-4, 24, k)
        got = _fill_pixel_centres([(xs, ys)], 20, 20) > 0
        want = np.array([[_inside_even_odd(c + 0.5, r + 0.5, xs, ys) for c in range(20)]
                         for r in range(20)])
        np.testing.assert_array_equal(got, want)


def test_centres_on_an_edge_follow_imagej():
    """ImageJ's PolygonFiller: a centre on a left edge is out, on a right
    edge in. The triangle (0,0)-(4,0)-(0,4) has centres on its diagonal:
    ImageJ fills 4, 3, 2, 1 pixels in rows 0-3."""
    roi = {"type": ROI_TRACED, "top": 0, "left": 0, "bottom": 4, "right": 4,
           "x_coords": np.array([0, 4, 0]), "y_coords": np.array([0, 0, 4]), "paths": None}
    assert (imagej_roi_to_mask(roi, 6, 6) > 0).sum(axis=1).tolist() == [4, 3, 2, 1, 0, 0]


def test_a_pixel_far_out_is_traced_around_its_four_corners():
    """At x = 50000 a relative tolerance mistook 50000.5 for a whole number."""
    mask = np.zeros((3, 50010), np.uint8)
    mask[0, 50000] = 255
    roi = mask_to_imagej_roi(mask, "far", bbox=(0, 1, 50000, 50001))
    assert sorted(zip(roi["x_coords"].tolist(), roi["y_coords"].tolist())) == [
        (50000, 0), (50000, 1), (50001, 0), (50001, 1)]
    np.testing.assert_array_equal(imagej_roi_to_mask(roi, 50010, 3), mask)


def test_a_scaled_rectangle_keeps_its_exact_bounds():
    """[2, 7) x [2, 7) at 1/3 is [0.67, 2.33): only pixel (1, 1) has its
    centre inside (the box widened to whole pixels would give 3 x 3)."""
    from montaris.io.imagej_roi import ROI_RECT
    rect = {"type": ROI_RECT, "top": 2, "left": 2, "bottom": 7, "right": 7, "paths": None}
    got = imagej_roi_to_mask(scale_roi_dict(rect, 1 / 3, 1 / 3), 4, 4) > 0
    assert got.sum() == 1 and got[1, 1]


def test_a_rectangle_left_of_the_image_draws_nothing():
    from montaris.io.imagej_roi import ROI_RECT
    rect = {"type": ROI_RECT, "top": 2, "left": -9, "bottom": 7, "right": -1, "paths": None}
    assert not imagej_roi_to_mask(rect, 10, 10).any()


# ── Sessions saved by 2.3.0 and earlier ────────────────────────────────

def _old_export(mask):
    """How Montaris-X up to 2.3.0 wrote an ROI (outline through rounded
    pixel centres), kept here to make old-format files."""
    from skimage.measure import find_contours
    from montaris.io.imagej_roi import ROI_FREEHAND
    ys, xs = np.nonzero(mask)
    top, bottom, left, right = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    c = find_contours(np.pad(mask[top:bottom, left:right], 1), 0.5)[0][:-1]
    return {"type": ROI_FREEHAND, "top": int(top), "left": int(left), "bottom": int(bottom),
            "right": int(right), "paths": None, "name": "",
            "x_coords": np.round(c[:, 1] - 1).astype(np.int32) + left,
            "y_coords": np.round(c[:, 0] - 1).astype(np.int32) + top}


def _write_session(folder, masks, marker):
    import json
    folder.mkdir()
    files = []
    for i, (name, m) in enumerate(masks.items()):
        roi = _old_export(m) if not marker else mask_to_imagej_roi(m, name)
        files.append(f"{i:04d}_{name}.roi")
        (folder / files[-1]).write_bytes(write_imagej_roi_bytes(roi))
    meta = {"roi_names": list(masks), "roi_files": files}
    if marker:
        meta["roi_coordinate_space"] = "pixel_edges"
    (folder / "session.json").write_text(json.dumps(meta))
    return meta


def test_new_sessions_are_marked_as_pixel_edge_outlines(tmp_path):
    import json
    from montaris.app import _save_session_from_snapshots
    m = np.zeros((10, 10), np.uint8)
    m[2:5, 3:6] = 255
    _save_session_from_snapshots(str(tmp_path / "s"), [{"name": "a", "bbox": (2, 5, 3, 6),
                                                         "crop": m[2:5, 3:6].copy()}], {})
    meta = json.loads((tmp_path / "s" / "session.json").read_text())
    assert meta["roi_coordinate_space"] == "pixel_edges"


@pytest.mark.parametrize("marker", [False, True])
def test_restoring_a_session_old_or_new(app, tmp_path, marker):
    """An old session restores exactly as 2.3.0 restored it (a disk came back
    at 10,165 px, measured with 2.3.0; a one-pixel ROI in the corner is kept,
    not dropped); a new one restores exactly as saved."""
    from montaris.layers import ImageLayer
    H, W = 300, 400
    app.layer_stack.set_image(ImageLayer("img", np.zeros((H, W), np.uint8)))
    app.canvas.refresh_image()
    yy, xx = np.mgrid[:H, :W]
    disk = (((yy - 150) ** 2 + (xx - 200) ** 2) <= 56 ** 2).astype(np.uint8) * 255
    corner = np.zeros((H, W), np.uint8)
    corner[0, 0] = 255
    meta = _write_session(tmp_path / "session", {"disk": disk, "corner": corner}, marker)
    app._restore_session_rois(str(tmp_path / "session"), meta)
    got = {r.name: r.mask > 0 for r in app.layer_stack.roi_layers}
    assert set(got) == {"disk", "corner"}                    # nothing dropped
    if marker:
        np.testing.assert_array_equal(got["disk"], disk > 0)
        np.testing.assert_array_equal(got["corner"], corner > 0)
    else:
        assert int(got["disk"].sum()) == 10165
        assert got["corner"][0, 0]


# ── ZIP: a composite outline at the image edge ─────────────────────────

def test_a_zip_roi_with_a_hole_touching_the_image_edge_comes_back_unscaled(app, tmp_path):
    from montaris.layers import ImageLayer
    H, W = 60, 80
    app.layer_stack.set_image(ImageLayer("img", np.zeros((H, W), np.uint8)))
    app.canvas.refresh_image()
    mask = np.zeros((H, W), bool)
    mask[30:, 50:] = True
    mask[40:50, 60:70] = False                            # a hole: a composite ROI
    roi = mask_to_imagej_roi(mask.astype(np.uint8) * 255, "ring")
    assert roi["paths"]
    path = tmp_path / "ring.zip"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("ring.roi", write_imagej_roi_bytes(roi))
    app.import_roi_zip(str(path))
    imported = [r for r in app.layer_stack.roi_layers if r.name.startswith("ring")]
    assert len(imported) == 1
    np.testing.assert_array_equal(imported[0].mask > 0, mask)


# ── Round-3 review cases ───────────────────────────────────────────────

def test_a_session_folder_mixing_old_and_new_files_restores_each_by_its_format(app, tmp_path):
    """A save over an old (unmarked) session that stopped part-way leaves
    new-format files under the old manifest: each file is read by its own
    format, so the new one still comes back exactly."""
    import json
    from montaris.layers import ImageLayer
    H, W = 40, 40
    app.layer_stack.set_image(ImageLayer("img", np.zeros((H, W), np.uint8)))
    app.canvas.refresh_image()
    new = np.zeros((H, W), np.uint8)
    new[5:7, 5:7] = 255                                  # a 2x2 square, new format
    old = np.zeros((H, W), np.uint8)
    old[20:30, 20:30] = 255                              # old format
    folder = tmp_path / "s"
    folder.mkdir()
    (folder / "0000_new.roi").write_bytes(write_imagej_roi_bytes(mask_to_imagej_roi(new, "new")))
    (folder / "0001_old.roi").write_bytes(write_imagej_roi_bytes(_old_export(old)))
    meta = {"roi_names": ["new", "old"], "roi_files": ["0000_new.roi", "0001_old.roi"]}
    (folder / "session.json").write_text(json.dumps(meta))      # no marker: an old session
    app._restore_session_rois(str(folder), meta)
    got = {r.name: r.mask > 0 for r in app.layer_stack.roi_layers}
    np.testing.assert_array_equal(got["new"], new > 0)
    assert got["old"].sum() > (old > 0).sum()               # as 2.3.0 restored it (a ring larger)


def test_a_scaled_oval_keeps_its_centre_pixel():
    """[5, 13)^2 at 1/6: centre (1.5, 1.5), radius 2/3 -- pixel (1, 1)."""
    from montaris.io.imagej_roi import ROI_OVAL
    oval = {"type": ROI_OVAL, "top": 5, "left": 5, "bottom": 13, "right": 13, "paths": None}
    got = imagej_roi_to_mask(scale_roi_dict(oval, 1 / 6, 1 / 6), 4, 4) > 0
    assert got.sum() == 1 and got[1, 1]


def test_a_path_with_a_non_finite_coordinate_is_skipped():
    from montaris.io.imagej_roi import _fill_pixel_centres
    good = ([1, 4, 4, 1], [1, 1, 4, 4])
    bad = ([2, 5, 5, 2], [1, 1, np.nan, 4])
    got = _fill_pixel_centres([bad, good], 6, 8) > 0
    want = np.zeros((6, 8), bool)
    want[1:4, 1:4] = True
    np.testing.assert_array_equal(got, want)               # no stripe from the bad path


def test_a_far_away_vertex_does_not_swamp_the_visible_rows():
    """Triangle (-2a, -a), (2, 4), (6, 4) with a = 2**60: rows hold 0, 1, 3, 4
    pixels (worked out from the edges x = 2y - 6 and x = 2y - 2)."""
    from montaris.io.imagej_roi import _fill_pixel_centres
    a = float(2 ** 60)
    for xs, ys in (([-2 * a, 2, 6], [-a, 4, 4]), ([6, 2, -2 * a], [4, 4, -a])):
        got = _fill_pixel_centres([(xs, ys)], 5, 8) > 0
        assert got.sum(axis=1).tolist() == [0, 1, 3, 4, 0]


def test_the_fill_works_in_small_batches():
    import montaris.io.imagej_roi as ij
    from unittest.mock import patch
    rng = np.random.default_rng(5)
    polys = [(rng.uniform(-2, 18, 9), rng.uniform(-2, 14, 9)) for _ in range(3)]
    whole = ij._fill_pixel_centres(polys, 12, 16)
    sizes = []
    real_unique = np.unique

    def spy(a, *args, **kwargs):
        sizes.append(np.asarray(a).size)
        return real_unique(a, *args, **kwargs)

    with patch.object(ij, "_FILL_BATCH", 3), patch.object(ij.np, "unique", side_effect=spy):
        small = ij._fill_pixel_centres(polys, 12, 16)
    assert sizes and max(sizes) <= 3
    np.testing.assert_array_equal(small, whole)


def test_a_horizontal_edge_on_pixel_centres_follows_imagej():
    """[1, 4] x [0.5, 2.5]: top edge through row 0's centres (out), bottom
    edge through row 2's (in) -- rows 1 and 2."""
    from montaris.io.imagej_roi import _fill_pixel_centres
    got = _fill_pixel_centres([([1, 4, 4, 1], [0.5, 0.5, 2.5, 2.5])], 5, 5) > 0
    want = np.zeros((5, 5), bool)
    want[1:3, 1:4] = True
    np.testing.assert_array_equal(got, want)


def test_old_session_rois_restore_as_2_3_0_did_at_any_downsample():
    """Expected masks computed with Montaris-X 2.3.0's own scale + fill."""
    from montaris.io.imagej_roi import ROI_FREEHAND, ROI_RECT, legacy_session_roi_to_mask
    square = {"type": ROI_FREEHAND, "top": 1, "left": 1, "bottom": 5, "right": 5, "paths": None,
              "x_coords": np.array([1, 5, 5, 1]), "y_coords": np.array([1, 1, 5, 5])}
    ring = {"type": ROI_RECT, "top": 1, "left": 1, "bottom": 10, "right": 10,
            "x_coords": None, "y_coords": None,
            "paths": [[(1.5, 1.5), (9.5, 1.5), (9.5, 9.5), (1.5, 9.5)],
                      [(3.5, 3.5), (7.5, 3.5), (7.5, 7.5), (3.5, 7.5)]]}

    def box(n, filled, hole=None):
        m = np.zeros((n, n), np.uint8)
        m[filled] = 255
        if hole is not None:
            m[hole] = 0
        return m

    s = np.s_
    np.testing.assert_array_equal(legacy_session_roi_to_mask(square, 11, 11), box(11, s[1:6, 1:6]))
    np.testing.assert_array_equal(legacy_session_roi_to_mask(ring, 11, 11),
                                  box(11, s[2:11, 2:11], s[4:9, 4:9]))
    np.testing.assert_array_equal(legacy_session_roi_to_mask(square, 6, 6, scale=0.5),
                                  box(6, s[0:3, 0:3]))
    np.testing.assert_array_equal(legacy_session_roi_to_mask(ring, 6, 6, scale=0.5),
                                  box(6, s[1:6, 1:6], s[2:5, 2:5]))


def test_old_session_rois_outside_the_image_behave_as_in_2_3_0():
    from montaris.io.imagej_roi import ROI_RECT, legacy_session_roi_to_mask
    rect = {"type": ROI_RECT, "top": 2, "left": -8, "bottom": 6, "right": -1, "paths": None}
    m = legacy_session_roi_to_mask(rect, 10, 10)
    want = np.zeros((10, 10), np.uint8)
    want[2:6, 0:-1] = 255                                  # 2.3.0's slice end -1
    np.testing.assert_array_equal(m, want)
    outside = {"type": ROI_RECT, "top": 1, "left": 1, "bottom": 30, "right": 30,
               "x_coords": None, "y_coords": None,
               "paths": [[(1.5, 1.5), (5.5, 1.5), (5.5, 5.5)], [(20.5, 20.5), (23.5, 20.5), (23.5, 23.5)]]}
    with pytest.raises(ValueError):                         # 2.3.0 raised; the restore skipped it
        legacy_session_roi_to_mask(outside, 10, 10)


@pytest.mark.parametrize("existing", [False, True])
def test_a_failed_write_leaves_no_empty_or_damaged_file(tmp_path, existing):
    import montaris.io.imagej_roi as ij
    from unittest.mock import patch
    path = tmp_path / "x.roi"
    if existing:
        path.write_bytes(b"previous bytes")
    with patch.object(ij, "_build_roi_bytes", side_effect=ValueError("too big")):
        with pytest.raises(ValueError):
            ij.write_imagej_roi({"type": ROI_TRACED}, str(path))
    if existing:
        assert path.read_bytes() == b"previous bytes"
    else:
        assert not path.exists()


# ── Final review cases ─────────────────────────────────────────────────

def test_a_scaled_oval_keeps_a_pixel_centred_on_its_boundary():
    from montaris.io.imagej_roi import ROI_OVAL
    oval = {"type": ROI_OVAL, "top": 5, "left": 4, "bottom": 13, "right": 9, "paths": None}
    got = imagej_roi_to_mask(scale_roi_dict(oval, 1 / 6, 1 / 6), 4, 4) > 0
    assert got.sum() == 1 and got[1, 1]


def test_far_away_ends_in_x_keep_a_full_row():
    """Triangle (-77a, 0), (63a, 50), (126a, 50), a = 2**60: at row 27 the
    left edge crosses at x = 0 and the right one far right -- all 8 in."""
    from montaris.io.imagej_roi import _fill_pixel_centres
    a = float(2 ** 60)
    for xs, ys in (([-77 * a, 63 * a, 126 * a], [0, 50, 50]),
                   ([126 * a, 63 * a, -77 * a], [50, 50, 0])):
        got = _fill_pixel_centres([(xs, ys)], 50, 8) > 0
        assert got[27].all()


def test_an_imagej_oval_in_an_old_session_restores_as_2_3_0_did(app, tmp_path):
    import json
    from montaris.io.imagej_roi import ROI_OVAL
    from montaris.layers import ImageLayer
    app.layer_stack.set_image(ImageLayer("img", np.zeros((10, 10), np.uint8)))
    app.canvas.refresh_image()
    folder = tmp_path / "s"
    folder.mkdir()
    oval = {"type": ROI_OVAL, "top": 2, "left": 2, "bottom": 5, "right": 5, "paths": None}
    (folder / "0000_oval.roi").write_bytes(write_imagej_roi_bytes(oval))
    meta = {"roi_names": ["oval"], "roi_files": ["0000_oval.roi"]}      # unmarked: old session
    app._restore_session_rois(str(folder), meta)
    got = [r.mask > 0 for r in app.layer_stack.roi_layers if r.name == "oval"][0]
    want = np.zeros((10, 10), bool)
    want[3:5, 3:5] = True                                  # 2.3.0's result
    np.testing.assert_array_equal(got, want)


# ── Downsampled import keeps the last partial row/column ──────────────

@pytest.mark.parametrize("ds", [2, 3, 4, 8])
def test_a_downsampled_round_trip_keeps_the_last_partial_blocks(ds):
    """A downsampled image shows source pixels 0, ds, 2ds, ... (data[::ds]).
    A mask exported at full size (each shown pixel a ds x ds block, clipped
    at the image edge) and imported back at ds holds the same shown pixels
    -- also in a last row/column of blocks cut short by the image size."""
    rng = np.random.default_rng(ds)
    # not multiples of ds; the second leaves one source pixel in the last blocks
    for H, W in ((37, 29), (4 * ds + 1, 3 * ds + 1)):
        h, w = -(-H // ds), -(-W // ds)
        for _ in range(8):
            shown = rng.random((h, w)) < 0.5
            shown[-1, :] = shown[:, -1] = True             # touch the cut-short edges
            full = np.kron(shown, np.ones((ds, ds), bool))[:H, :W]
            roi = read_imagej_roi(write_imagej_roi_bytes(mask_to_imagej_roi(full.astype(np.uint8) * 255)))
            back = imagej_roi_to_mask(roi, w, h, sample_stride=ds) > 0
            np.testing.assert_array_equal(back, shown)


def test_a_zip_imported_into_a_downsampled_image_keeps_the_edge_pixel(app, tmp_path):
    from montaris.layers import ImageLayer
    H, W, ds = 9, 9, 4                                    # shown: source pixels 0, 4, 8
    app.layer_stack.set_image(ImageLayer("img", np.zeros((3, 3), np.uint8)))
    app.canvas.refresh_image()
    app._downsample_factor = ds
    full = np.zeros((H, W), np.uint8)
    full[8, 8] = 255                                      # the cut-short corner block
    path = tmp_path / "corner.zip"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("corner.roi", write_imagej_roi_bytes(mask_to_imagej_roi(full, "corner")))
    app.import_roi_zip(str(path))
    got = [r.mask > 0 for r in app.layer_stack.roi_layers if r.name.startswith("corner")][0]
    want = np.zeros((3, 3), bool)
    want[2, 2] = True
    np.testing.assert_array_equal(got, want)


def _corner_image(app):
    """A 9x9 image shown at 4x downsampling: 3x3 pixels showing source 0, 4, 8."""
    from montaris.layers import ImageLayer
    app.layer_stack.set_image(ImageLayer("img", np.zeros((3, 3), np.uint8)))
    app.canvas.refresh_image()
    full = np.zeros((9, 9), np.uint8)
    full[8, 8] = 255                                      # the cut-short corner block
    want = np.zeros((3, 3), bool)
    want[2, 2] = True
    return mask_to_imagej_roi(full, "corner"), want


def _restored(app, prefix):
    return [r.mask > 0 for r in app.layer_stack.roi_layers if r.name.startswith(prefix)][0]


def test_a_roi_file_imported_into_a_downsampled_image_keeps_the_edge_pixel(app, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog
    roi, want = _corner_image(app)
    app._downsample_factor = 4
    path = tmp_path / "corner.roi"
    path.write_bytes(write_imagej_roi_bytes(roi))
    monkeypatch.setattr(QFileDialog, "getOpenFileNames",
                        staticmethod(lambda *a, **k: ([str(path)], "")))
    app.import_imagej_roi()
    np.testing.assert_array_equal(_restored(app, "corner"), want)


def test_a_full_size_session_restored_downsampled_keeps_the_edge_pixel(app, tmp_path, monkeypatch):
    from types import SimpleNamespace
    roi, want = _corner_image(app)
    monkeypatch.setattr(app, "_documents", [SimpleNamespace(downsample_factor=4)])
    monkeypatch.setattr(app, "_active_doc_index", 0)
    folder = tmp_path / "s"
    folder.mkdir()
    (folder / "0000_corner.roi").write_bytes(write_imagej_roi_bytes(roi))
    meta = {"roi_names": ["corner"], "roi_files": ["0000_corner.roi"],
            "roi_coordinate_space": "pixel_edges", "downsample_factor": 1}
    app._restore_session_rois(str(folder), meta)
    np.testing.assert_array_equal(_restored(app, "corner"), want)


@pytest.mark.parametrize("n", [3, 4])
@pytest.mark.parametrize("kind", ["rect", "oval"])
@pytest.mark.parametrize("bounds", [(8, 8, 9, 9), (1, 1, 9, 9), (2, 0, 7, 9), (-3, 4, 12, 8)])
def test_downsampled_native_shapes_match_the_pixels_the_image_shows(kind, bounds, n):
    """ImageJ rectangles and ovals imported at n x hold exactly the shown
    source pixels (data[::n]) that they hold at full size."""
    from montaris.io.imagej_roi import ROI_OVAL, ROI_RECT
    top, left, bottom, right = bounds
    roi = {"type": ROI_RECT if kind == "rect" else ROI_OVAL, "top": top, "left": left,
           "bottom": bottom, "right": right, "paths": None}
    full = imagej_roi_to_mask(roi, 9, 10) > 0
    want = full[::n, ::n]
    got = imagej_roi_to_mask(roi, want.shape[1], want.shape[0], sample_stride=n) > 0
    np.testing.assert_array_equal(got, want)


def test_a_downsampled_rectangle_keeps_its_fractional_bounds_decision():
    """A rectangle scaled to fractional bounds: the full-size fill rounds them
    once; the downsampled fill must not round a second, moved copy."""
    from montaris.io.imagej_roi import ROI_RECT
    roi = {"type": ROI_RECT, "top": 0, "left": 1, "bottom": 1, "right": 2, "paths": None}
    scaled = scale_roi_dict(roi, 0.5 - 2 ** -53, 1)
    full = imagej_roi_to_mask(scaled, 4, 4) > 0
    assert full[0, 0]
    np.testing.assert_array_equal(imagej_roi_to_mask(scaled, 1, 1, sample_stride=4) > 0, full[::4, ::4])


def test_a_stride_beyond_numpy_indices_shows_pixel_0():
    from montaris.io.imagej_roi import ROI_OVAL
    roi = {"type": ROI_OVAL, "top": 0, "left": 0, "bottom": 2, "right": 2, "paths": None}
    full = imagej_roi_to_mask(roi, 4, 4)
    n = int(np.iinfo(np.intp).max) + 1
    np.testing.assert_array_equal(imagej_roi_to_mask(roi, 1, 1, sample_stride=n), full[::n, ::n])
    assert full[0, 0] == 255


def test_a_huge_downsampled_oval_tests_the_full_size_centres():
    """Codex's case: scaling these bounds by 1/3 flips the boundary test
    of full-size pixel (18000, 0); the shown pixel must keep its decision."""
    from montaris.io.imagej_roi import ROI_OVAL
    roi = read_imagej_roi(write_imagej_roi_bytes(
        {"type": ROI_OVAL, "top": 16946, "left": -30813, "bottom": 18232, "right": 4036,
         "x_coords": None, "y_coords": None, "paths": None}))
    full = imagej_roi_to_mask(roi, 1, 18001) > 0
    assert full[18000, 0]
    got = imagej_roi_to_mask(roi, 1, 6001, sample_stride=3) > 0
    np.testing.assert_array_equal(got, full[::3, ::3])


@pytest.mark.parametrize("bad, error", [(2.9, TypeError), (0, ValueError), (-1, ValueError)])
@pytest.mark.parametrize("kind", ["traced", "rect"])
def test_sample_stride_must_be_a_positive_whole_number(kind, bad, error):
    from montaris.io.imagej_roi import ROI_RECT
    roi = ({"type": ROI_TRACED, "x_coords": np.array([1, 3, 3, 1]), "y_coords": np.array([1, 1, 3, 3]),
            "paths": None, "top": 1, "left": 1, "bottom": 3, "right": 3} if kind == "traced" else
           {"type": ROI_RECT, "top": 1, "left": 1, "bottom": 3, "right": 3, "paths": None})
    with pytest.raises(error):
        imagej_roi_to_mask(roi, 4, 4, sample_stride=bad)
    np.testing.assert_array_equal(imagej_roi_to_mask(roi, 2, 2, sample_stride=np.int64(2)),
                                  imagej_roi_to_mask(roi, 2, 2, sample_stride=2))


def test_an_oversized_zip_is_fitted_around_zero(app, tmp_path):
    """Not downsampled: a ZIP drawn on a 12x12 image fitted onto 3x3 scales
    from the image corner (rows [6,12) -> [1.5,3), cols [9,12) -> [2.25,3))."""
    from montaris.layers import ImageLayer
    app.layer_stack.set_image(ImageLayer("img", np.zeros((3, 3), np.uint8)))
    app.canvas.refresh_image()
    big = np.zeros((12, 12), np.uint8)
    big[6:12, 9:12] = 255
    path = tmp_path / "big.zip"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("big.roi", write_imagej_roi_bytes(mask_to_imagej_roi(big, "big")))
    app.import_roi_zip(str(path))
    want = np.zeros((3, 3), bool)
    want[2, 2] = True
    np.testing.assert_array_equal(_restored(app, "big"), want)


@pytest.mark.parametrize("size, saved_ds, shown_ds, saved_px, want_px", [
    (9, 2, 8, 4, 1),     # 2x shows full-size 0,2,..,8; 8x shows 0 and 8
    (9, 3, 4, 2, 2),     # saved pixel 2 covers full-size 6..8; 4x shows 8 as pixel 2
    (11, 2, 3, 4, 3),    # saved pixel 4 covers 8..9; 3x shows 9 as pixel 3
])
def test_a_session_restored_at_a_coarser_downsample_keeps_the_shown_pixel(
        app, tmp_path, monkeypatch, size, saved_ds, shown_ds, saved_px, want_px):
    from types import SimpleNamespace
    from montaris.layers import ImageLayer
    n_shown, n_saved = -(-size // shown_ds), -(-size // saved_ds)
    app.layer_stack.set_image(ImageLayer("img", np.zeros((n_shown, n_shown), np.uint8)))
    app.canvas.refresh_image()
    monkeypatch.setattr(app, "_documents", [SimpleNamespace(downsample_factor=shown_ds)])
    monkeypatch.setattr(app, "_active_doc_index", 0)
    saved = np.zeros((n_saved, n_saved), np.uint8)
    saved[saved_px, saved_px] = 255
    folder = tmp_path / "s"
    folder.mkdir()
    (folder / "0000_corner.roi").write_bytes(write_imagej_roi_bytes(mask_to_imagej_roi(saved, "corner")))
    meta = {"roi_names": ["corner"], "roi_files": ["0000_corner.roi"],
            "roi_coordinate_space": "pixel_edges", "downsample_factor": saved_ds}
    app._restore_session_rois(str(folder), meta)
    want = np.zeros((n_shown, n_shown), bool)
    want[want_px, want_px] = True
    np.testing.assert_array_equal(_restored(app, "corner"), want)


def test_a_downsampled_path_near_a_pixel_centre_keeps_its_full_size_decision():
    """A float edge 2**-25 left of a pixel centre: the full-size fill counts
    that pixel in (ImageJ's 1e-8 nudge), and so must the 4x import."""
    from montaris.io.imagej_roi import ROI_RECT
    x = 0.5 - 2 ** -25
    roi = read_imagej_roi(write_imagej_roi_bytes(
        {"type": ROI_RECT, "top": 4, "left": 0, "bottom": 8, "right": 12,
         "x_coords": None, "y_coords": None,
         "paths": [[(x, 4), (12, 4), (12, 8), (x, 8)]]}))
    full = imagej_roi_to_mask(roi, 12, 12) > 0
    assert full[4, 0]
    got = imagej_roi_to_mask(roi, 3, 3, sample_stride=4) > 0
    np.testing.assert_array_equal(got, full[::4, ::4])


def test_a_downsampled_path_near_the_image_edge_keeps_its_full_size_decision():
    """Codex's mirror case: a vertex 1e-8 left of the image edge; the
    full-size fill leaves pixel (0, 0) out, so the 4x import must too."""
    from montaris.io.imagej_roi import ROI_RECT
    x = float(np.float32(-1e-8 * 75 / 71))
    roi = read_imagej_roi(write_imagej_roi_bytes(
        {"type": ROI_RECT, "top": 0, "left": -1, "bottom": 10, "right": 12,
         "x_coords": None, "y_coords": None,
         "paths": [[(x, 0), (12, 0), (12, 9.375), (9.375, 9.375)]]}))
    full = imagej_roi_to_mask(roi, 12, 12) > 0
    assert not full[0, 0] and full[0, 4]
    got = imagej_roi_to_mask(roi, 3, 3, sample_stride=4) > 0
    np.testing.assert_array_equal(got, full[::4, ::4])


@pytest.mark.parametrize("ds", [2, 3, 4, 8])
def test_downsampled_import_equals_the_full_size_fill_at_the_shown_pixels(ds):
    """Random outlines with coordinates on, and a hair either side of, pixel
    centres and edges: at any whole-number downsample the import holds
    exactly the shown pixels (data[::ds]) of the full-size fill -- through
    traced coordinates and through composite paths."""
    from montaris.io.imagej_roi import ROI_RECT, _fill_pixel_centres
    rng = np.random.default_rng(100 + ds)
    H, W = 5 * ds + 1, 4 * ds + 3
    h, w = -(-H // ds), -(-W // ds)
    hairs = np.array([0.0, 2 ** -25, -2 ** -25, 1e-9, -1e-9, 3e-8, -3e-8])

    def coords(n, lo, hi):
        base = rng.integers(lo, hi, n) + rng.choice([0.0, 0.5], n)
        return (base + rng.choice(hairs, n)).astype(np.float32).astype(np.float64)

    for _ in range(40):
        k = int(rng.integers(3, 9))
        xs, ys = coords(k, -2, W + 2), coords(k, -2, H + 2)
        traced = {"type": ROI_TRACED, "top": 0, "left": 0, "bottom": H, "right": W,
                  "x_coords": xs, "y_coords": ys, "paths": None}
        shape = {"type": ROI_RECT, "top": 0, "left": 0, "bottom": H, "right": W,
                 "x_coords": None, "y_coords": None,
                 "paths": [list(zip(xs, ys)), list(zip(coords(4, 0, W), coords(4, 0, H)))]}
        for roi in (traced, shape):
            full = imagej_roi_to_mask(roi, W, H) > 0
            got = imagej_roi_to_mask(roi, w, h, sample_stride=ds) > 0
            np.testing.assert_array_equal(got, full[::ds, ::ds])
        # the fill itself also takes different strides across and down
        polys = [(xs, ys)]
        whole = _fill_pixel_centres(polys, H, W) > 0
        for sx_, sy_ in ((ds, 1), (1, ds), (ds, ds + 1)):
            want = whole[::sy_, ::sx_]
            got = _fill_pixel_centres(polys, want.shape[0], want.shape[1],
                                      sample_stride=(sx_, sy_)) > 0
            np.testing.assert_array_equal(got, want)


def _near_centre_rois():
    from montaris.io.imagej_roi import ROI_RECT
    a, b = 0.5 - 2 ** -25, float(np.float32(-1e-8 * 75 / 71))
    return {
        "left of a centre": {"type": ROI_RECT, "top": 4, "left": 0, "bottom": 8, "right": 12,
                             "x_coords": None, "y_coords": None,
                             "paths": [[(a, 4), (12, 4), (12, 8), (a, 8)]]},
        "left of the edge": {"type": ROI_RECT, "top": 0, "left": -1, "bottom": 10, "right": 12,
                             "x_coords": None, "y_coords": None,
                             "paths": [[(b, 0), (12, 0), (12, 9.375), (9.375, 9.375)]]},
    }


def test_a_scaled_roi_fills_from_its_own_outline():
    """scale_roi_dict returns a self-contained ROI: editing the source, or
    scaling the result by 1, leaves its fill as it was."""
    roi = _near_centre_rois()["left of a centre"]
    scaled = scale_roi_dict(roi, 0.25, 0.25, sample_origin=True)
    want = np.zeros((3, 3), np.uint8)
    want[1, 1:] = 255
    np.testing.assert_array_equal(imagej_roi_to_mask(scaled, 3, 3), want)
    roi["paths"][0].clear()
    np.testing.assert_array_equal(imagej_roi_to_mask(scaled, 3, 3), want)
    np.testing.assert_array_equal(imagej_roi_to_mask(scale_roi_dict(scaled, 1, 1), 3, 3), want)


@pytest.mark.parametrize("case", list(_near_centre_rois()))
@pytest.mark.parametrize("route", ["zip", "roi file", "session"])
def test_every_downsampled_import_holds_the_full_size_rois_shown_pixels(app, tmp_path, monkeypatch, case, route):
    """12x12 image shown at 4x (3x3): whichever way the ROI comes in, the
    result is the full-size fill at the shown pixels, near-ties included."""
    import json
    from types import SimpleNamespace
    from PySide6.QtWidgets import QFileDialog
    from montaris.layers import ImageLayer
    data = write_imagej_roi_bytes(_near_centre_rois()[case])
    want = imagej_roi_to_mask(read_imagej_roi(data), 12, 12)[::4, ::4] > 0
    app.layer_stack.set_image(ImageLayer("img", np.zeros((3, 3), np.uint8)))
    app.canvas.refresh_image()
    app._downsample_factor = 4
    if route == "zip":
        path = tmp_path / "edge.zip"
        with zipfile.ZipFile(path, "w") as zf:
            zf.writestr("edge.roi", data)
        app.import_roi_zip(str(path))
    elif route == "roi file":
        path = tmp_path / "edge.roi"
        path.write_bytes(data)
        monkeypatch.setattr(QFileDialog, "getOpenFileNames",
                            staticmethod(lambda *a, **k: ([str(path)], "")))
        app.import_imagej_roi()
    else:
        monkeypatch.setattr(app, "_documents", [SimpleNamespace(downsample_factor=4)])
        monkeypatch.setattr(app, "_active_doc_index", 0)
        folder = tmp_path / "s"
        folder.mkdir()
        (folder / "0000_edge.roi").write_bytes(data)
        meta = {"roi_names": ["edge"], "roi_files": ["0000_edge.roi"],
                "roi_coordinate_space": "pixel_edges", "downsample_factor": 1}
        app._restore_session_rois(str(folder), meta)
    np.testing.assert_array_equal(_restored(app, "edge"), want)
