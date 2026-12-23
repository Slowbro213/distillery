import io

import numpy as np
import pytest
from PIL import Image

from distillery.images import UnreadableImage, center_square, decode, to_input


def data(img, kind="PNG", **kw):
    b = io.BytesIO()
    img.save(b, kind, **kw)
    return b.getvalue()


@pytest.mark.parametrize("orientation", range(1, 9))
def test_every_exif_orientation_ends_upright(orientation):
    upright = np.zeros((40, 60, 3), np.uint8)
    upright[:20, :30] = (250, 0, 0)  # red in the top left
    undo = {
        1: lambda i: i,
        2: lambda i: i.transpose(Image.Transpose.FLIP_LEFT_RIGHT),
        3: lambda i: i.transpose(Image.Transpose.ROTATE_180),
        4: lambda i: i.transpose(Image.Transpose.FLIP_TOP_BOTTOM),
        5: lambda i: i.transpose(Image.Transpose.TRANSPOSE),
        6: lambda i: i.transpose(Image.Transpose.ROTATE_90),
        7: lambda i: i.transpose(Image.Transpose.TRANSVERSE),
        8: lambda i: i.transpose(Image.Transpose.ROTATE_270),
    }
    exif = Image.Exif()
    exif[0x0112] = orientation
    got = np.asarray(decode(data(undo[orientation](Image.fromarray(upright)), exif=exif)))
    assert got.shape == (40, 60, 3) and got[5, 5, 0] > 200 and got[35, 55].max() < 50


def test_transparency_goes_over_white():
    img = Image.new("RGBA", (40, 40), (0, 0, 0, 0))
    assert (np.asarray(decode(data(img))) == 255).all()
    palette = Image.new("P", (40, 40), 0)
    palette.putpalette([0, 0, 0] * 256)
    assert (np.asarray(decode(data(palette, transparency=0))) == 255).all()


def test_sixteen_bit_gray_is_scaled_not_clipped():
    a = np.full((40, 40), 32768, np.uint16)
    assert abs(int(np.asarray(decode(data(Image.fromarray(a))))[0, 0, 0]) - 128) <= 1


@pytest.mark.parametrize("raw", [b"", b"not an image", data(Image.new("RGB", (50, 50)))[:60]])
def test_unreadable_files_are_reported(raw):
    with pytest.raises(UnreadableImage):
        decode(raw)


def test_very_large_images_are_refused_before_decoding():
    with pytest.raises(UnreadableImage, match="too_many_pixels"):
        decode(data(Image.new("L", (400, 400))), max_pixels=1000)


@pytest.mark.parametrize("size", [(300, 200), (64, 90), (33, 40)])
def test_resize_matches_pillow_within_rounding(size):
    rng = np.random.default_rng(1)
    img = Image.fromarray(rng.integers(0, 255, (size[1], size[0], 3), np.uint8))
    ours = to_input(img, 64, (0, 0, 0), (1, 1, 1))[0].transpose(1, 2, 0) * 255
    theirs = np.asarray(center_square(img).resize((64, 64), Image.Resampling.BILINEAR), float)
    assert np.abs(ours - theirs).max() <= 1.01
