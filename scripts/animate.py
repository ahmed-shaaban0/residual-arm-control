"""Render the arm on a figure eight with a 3 kg load, without and with load estimation.

Needs a headless OpenGL: MUJOCO_GL=egl or MUJOCO_GL=osmesa.
"""

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from common import ROOT, read_settings  # noqa: E402
from experiments import make_classical as make_controller  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from residual_arm.model import DT, TRUE_ARM, build_model, with_load  # noqa: E402
from residual_arm.simulate import metrics, simulate  # noqa: E402
from residual_arm.trajectory import hand_path, hand_positions  # noqa: E402

ARM = with_load(TRUE_ARM, 3.0, (0.02, 0.02, 0.03))
PANELS = [("computed_torque", "Computed torque"), ("adaptive", "With load estimation")]
SIZE = 420  # pixels per panel
FPS = 20
SECONDS = 6.0
MAGNIFY = 10  # the red path shows the error this many times larger
WANTED = np.array([0.35, 0.35, 0.35, 1.0])
ACTUAL = np.array([0.89, 0.29, 0.20, 1.0])
LOAD = np.array([0.16, 0.47, 0.84, 1.0])


def add_sphere(scene, position, radius, color):
    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        geom,
        mujoco.mjtGeom.mjGEOM_SPHERE,
        np.array([radius, 0, 0]),
        np.asarray(position, float),
        np.eye(3).ravel(),
        color.astype(np.float32),
    )
    scene.ngeom += 1


def add_line(scene, start, end, width, color):
    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        geom,
        mujoco.mjtGeom.mjGEOM_CAPSULE,
        np.zeros(3),
        np.zeros(3),
        np.eye(3).ravel(),
        color.astype(np.float32),
    )
    mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, width, start, end)
    scene.ngeom += 1


def render(run, wanted, label):
    """Frames of one run, with the wanted path in grey and the actual one in red.

    The red path is drawn at wanted + MAGNIFY * (actual - wanted).
    """
    model = build_model(ARM)
    data = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [0.36, 0.0, 0.48]
    camera.distance, camera.azimuth, camera.elevation = 1.2, 164, -10
    actual = hand_positions(run.q)
    drawn = wanted + MAGNIFY * (actual - wanted)
    font = ImageFont.load_default(size=20)
    small = ImageFont.load_default(size=15)
    every = round(1 / (FPS * DT))
    trail = 25  # control steps between trail points
    frames = []
    with mujoco.Renderer(model, SIZE, SIZE, max_geom=2000) as renderer:
        for k in range(0, len(run.q), every):
            data.qpos[:] = run.q[k]
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera)
            scene = renderer.scene
            for i in range(0, len(wanted) - trail, trail):
                add_line(scene, wanted[i], wanted[i + trail], 0.0025, WANTED)
            # The last full period of the actual path.
            for i in range(max(0, k - 2000), k - trail, trail):
                add_line(scene, drawn[i], drawn[i + trail], 0.0035, ACTUAL)
            add_sphere(scene, data.site("tcp").xpos, 0.022, LOAD)
            image = Image.fromarray(renderer.render())
            draw = ImageDraw.Draw(image)
            error = 1000 * np.linalg.norm(actual[k] - wanted[k])
            draw.text((12, 10), label, fill=(20, 20, 20), font=font)
            draw.text((12, 36), f"error {error:4.1f} mm", fill=(20, 20, 20), font=font)
            note = f"red: hand path, error drawn {MAGNIFY} times larger"
            draw.text((12, SIZE - 28), note, fill=(120, 40, 30), font=small)
            frames.append(image)
    return frames


def main():
    settings = read_settings()
    motion = hand_path("eight", SECONDS)
    wanted = hand_positions(motion.q)
    panels = []
    for name, label in PANELS:
        run = simulate(make_controller(name, settings), motion, ARM)
        print(name, metrics(run, motion))
        panels.append(render(run, wanted, label))

    frames = []
    for left, right in zip(*panels, strict=True):
        frame = Image.new("RGB", (2 * SIZE, SIZE), "white")
        frame.paste(left, (0, 0))
        frame.paste(right, (SIZE, 0))
        frames.append(frame)
    # One shared palette keeps the colours steady from frame to frame.
    palette = frames[len(frames) // 2].quantize(colors=128)
    frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    path = ROOT / "docs" / "figures" / "load_3kg.gif"
    path.parent.mkdir(exist_ok=True)
    frames[0].save(
        path, save_all=True, append_images=frames[1:], duration=1000 // FPS, loop=0, optimize=True
    )
    print(path.stat().st_size / 1e6, "MB")


if __name__ == "__main__":
    main()
