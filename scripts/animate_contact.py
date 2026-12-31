"""Animate one test push and what three detectors make of it.

The push is the first test push with the 1 kg load on the first test motion, taken
before looking at any result. Needs a headless OpenGL: MUJOCO_GL=egl or osmesa.
"""

import os

os.environ.setdefault("MUJOCO_GL", "egl")

# isort: off
from common import ROOT, TEST_SEEDS, loaded_arm

# isort: on
import matplotlib
import mujoco
import numpy as np
from contact import (
    LEARNED,
    SEARCHES,
    SHARED,
    draw_push,
    ends,
    preparer,
    read_rows,
    read_settings_of,
    record_one,
    signal,
)
from PIL import Image, ImageDraw, ImageFont

from residual_arm import contact
from residual_arm.model import DT, build_model

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TRIAL = (TEST_SEEDS[0], 1.0, 0)
DETECTORS = [
    ("observer", "Disturbance observer", "#111111"),
    ("ten", "Ten load parameters", "#eda100"),
    ("online", "Online last layer", "#e34948"),
]
SIZE = 420  # pixels per panel
BEFORE, AFTER = 0.2, 0.4  # seconds shown around the onset
STEP = 4  # control steps between frames
FRAME_MS = 80  # so the motion is shown ten times slower than it was


def statistics(run):
    """Statistic of each detector, in units of its own threshold."""
    for key, value in preparer()(run).items():
        SHARED["animation", key] = value[None]
    rates = read_rows("contact_rates.csv")
    out = {}
    for name, _, _ in DETECTORS:
        seed = "0" if name in LEARNED else ""
        row = next(
            r
            for r in rates
            if (int(r["search"]), r["detector"], r["training_seed"]) == (SEARCHES[0], name, seed)
        )
        chosen = read_settings_of(name)
        values = signal(name, chosen, "animation", 0)
        spread = np.array([float(v) for v in row["spread"].split()])
        level = float(row["threshold"])
        out[name] = contact.statistic(values, spread, chosen["combine"])[0] / level
    return out


def chart(values, start, stop, push):
    """The traces as an image, and a function from time to the pixel column."""
    times = ends() * DT
    shown = (times >= start) & (times <= stop)
    since = 1000 * (times - push.onset)
    figure = plt.figure(figsize=(SIZE / 100, SIZE / 100), dpi=100)
    axis = figure.add_axes((0.14, 0.13, 0.82, 0.68))
    axis.axvspan(0, 1000 * push.duration, color="#000000", alpha=0.07)
    for name, label, color in DETECTORS:
        axis.plot(since[shown], values[name][shown], color=color, linewidth=1.8, label=label)
    axis.axhline(1.0, color="#888888", linewidth=1)
    axis.set_yscale("log")
    axis.set_yticks([0.1, 1, 10], ["0.1", "1", "10"])
    axis.set_xlim(1000 * (start - push.onset), 1000 * (stop - push.onset))
    axis.set_xlabel("Time since the push started (ms)")
    axis.set_ylabel("Statistic / threshold")
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), frameon=False, fontsize=9)
    figure.canvas.draw()
    image = Image.fromarray(np.asarray(figure.canvas.buffer_rgba())[..., :3].copy())

    def column(t):
        return axis.transData.transform((1000 * (t - push.onset), 1.0))[0]

    box = axis.get_position()
    edges = (round(SIZE * (1 - box.y1)), round(SIZE * (1 - box.y0)))
    plt.close(figure)
    return image, column, edges


def add_arrow(scene, start, end):
    geom = scene.geoms[scene.ngeom]
    color = np.array([0.89, 0.29, 0.20, 1.0], np.float32)
    kind = mujoco.mjtGeom.mjGEOM_ARROW
    mujoco.mjv_initGeom(geom, kind, np.zeros(3), np.zeros(3), np.eye(3).ravel(), color)
    mujoco.mjv_connector(geom, kind, 0.012, start, end)
    scene.ngeom += 1


def main():
    push = draw_push(*TRIAL)
    run = record_one(TRIAL, push)
    values = statistics(run)
    start, stop = push.onset - BEFORE, push.onset + AFTER
    plot, column, (top, bottom) = chart(values, start, stop, push)

    model = build_model(loaded_arm(TRIAL[1], TRIAL[0]))
    data = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [0.2, 0.0, 0.5]
    camera.distance, camera.azimuth, camera.elevation = 1.55, 120, -15
    body, offset = contact.HAND if push.place == "hand" else contact.FOREARM
    force = np.array(push.force)
    size = np.linalg.norm(force)
    font = ImageFont.load_default(size=18)
    frames = []
    with mujoco.Renderer(model, SIZE, SIZE) as renderer:
        for k in range(round(start / DT), round(stop / DT), STEP):
            data.qpos[:] = run.q[k]
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera)
            share = push.share(k * DT)
            if share > 0:
                link = model.body(body).id
                point = data.xpos[link] + data.xmat[link].reshape(3, 3) @ np.array(offset)
                # The renderer draws half of an arrow, so it is given twice the length.
                tail = point - share * 0.006 * force
                add_arrow(renderer.scene, tail, 2 * point - tail)
            left = Image.fromarray(renderer.render())
            draw = ImageDraw.Draw(left)
            text = f"push of {size:.0f} N on the {push.place}" if share > 0 else "no push"
            draw.text((12, 10), text, fill=(20, 20, 20), font=font)
            draw.text((12, 34), "load: 1 kg, not told", fill=(20, 20, 20), font=font)
            right = plot.copy()
            x = column(k * DT)
            ImageDraw.Draw(right).line([(x, top), (x, bottom)], fill=(90, 90, 90), width=1)
            frame = Image.new("RGB", (2 * SIZE, SIZE), "white")
            frame.paste(left, (0, 0))
            frame.paste(right, (SIZE, 0))
            frames.append(frame)
    palette = frames[len(frames) // 2].quantize(colors=128)
    frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    path = ROOT / "docs" / "figures" / "push.gif"
    frames[0].save(
        path, save_all=True, append_images=frames[1:], duration=FRAME_MS, loop=0, optimize=True
    )
    frames[len(frames) // 2].save(os.environ.get("STILL", os.devnull), format="PNG")
    print(len(frames), "frames,", path.stat().st_size / 1e6, "MB")


if __name__ == "__main__":
    main()
