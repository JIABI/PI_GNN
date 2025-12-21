import numpy as np

from PIL import Image, ImageDraw


def render_global_frame(p: np.ndarray, v: np.ndarray, H: int = 128, W: int = 128) -> Image.Image:
    """

    Render a global top-down frame for all agents.

    p: [N,2] in [0,1), v: [N,2]

    """

    img = Image.new("RGB", (W, H), (10, 10, 10))

    draw = ImageDraw.Draw(img)

    N = p.shape[0]

    for i in range(N):
        x = int(p[i, 0] * (W - 1))

        y = int(p[i, 1] * (H - 1))

        # velocity arrow

        vx, vy = v[i]

        x2 = int((p[i, 0] + 0.03 * vx) * (W - 1)) % W

        y2 = int((p[i, 1] + 0.03 * vy) * (H - 1)) % H

        r = 2

        draw.ellipse((x - r, y - r, x + r, y + r), fill=(230, 230, 230))

        draw.line((x, y, x2, y2), fill=(120, 200, 255), width=1)

    return img


def crop_agent_view(global_img: Image.Image, p_i: np.ndarray, crop: int = 48) -> Image.Image:
    """

    Crop an egocentric patch centered at agent position (with wrap by tiling).

    """

    W, H = global_img.size

    x = int(p_i[0] * (W - 1))

    y = int(p_i[1] * (H - 1))

    # tile image 3x3 to handle wrap

    big = Image.new("RGB", (W * 3, H * 3))

    for dy in range(3):

        for dx in range(3):
            big.paste(global_img, (dx * W, dy * H))

    x_big = x + W

    y_big = y + H

    half = crop // 2

    patch = big.crop((x_big - half, y_big - half, x_big + half, y_big + half))

    return patch

