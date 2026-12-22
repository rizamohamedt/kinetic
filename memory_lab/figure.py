"""Assemble a comparison from the original rendered frames and a common crop."""

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def font(size, bold=False):
    for name in (
        ["Arial Bold.ttf", "DejaVuSans-Bold.ttf", "arialbd.ttf"]
        if bold
        else ["Arial.ttf", "DejaVuSans.ttf", "arial.ttf"]
    ):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def draw_figure(root):
    stats = json.loads((root / "summary.json").read_text())
    images = root / "examples" / "seed-1200-turn-25"
    ink, muted, teal, clay = "#182e32", "#415A5E", "#0C6F63", "#A7402A"
    page = Image.new("RGB", (1504, 1003), "#F9F9F6")
    d = ImageDraw.Draw(page)

    def label(x, y, txt, size=22, b=False, color=ink):
        ft = font(size, b)
        d.text((x, y), txt, font=ft, fill=color, anchor="lt")

    def image(name, x, y, crop=None):
        pic = Image.open(images / (name + ".png"))
        if crop:
            pic = pic.crop(crop)
            pic = pic.resize((pic.width * 2, pic.height * 2), Image.Resampling.NEAREST)
        page.paste(pic, (x, y))

    label(
        56,
        41,
        "MUJOCO    /    TABLETOP REVISIT                                       SEED 1200    /    25° TURN",
        17,
        True,
        teal,
    )
    label(55, 84, "Where did the mug go?", 48, True)
    label(
        56,
        151,
        "The mug disappears from view. Three earlier RGB-D images let the renderer reconstruct its old location.",
        24,
        False,
        muted,
    )
    names = [
        ("last_input", "Last camera input"),
        ("latest", "Last view only"),
        ("memory", "With 3D memory"),
        ("static", "Actual static scene"),
    ]
    for index, (name, title) in enumerate(names):
        x = 56 + index * 356
        label(x, 210, title, 22, True, teal if name == "memory" else ink)
        image(name, x, 247)

    d.line((56, 526, 1444, 526), fill="#C8D2CF", width=2)
    label(56, 557, "After the robot moves the mug", 33, True)
    label(
        56,
        610,
        "The renderer gets no new observation or action signal. The prediction stays the same in both cases.",
        22,
        False,
        muted,
    )
    for i, (name, caption) in enumerate(
        (
            ("latest", "Last view only"),
            ("memory", "With 3D memory"),
            ("post_action", "Actual scene after the move"),
        )
    ):
        x = 56 + 476 * i
        label(x, 669, caption, 22, True, [ink, teal, clay][i])
        image(name, x, 707, (42, 111, 260, 208))

    groups = stats["groups"]
    both, post = groups["both_both"], groups["post_action_both"]
    loss = (
        post["memory_object_union_pooled_mse"] / post["latest_object_union_pooled_mse"]
    )
    label(56, 946, f"{stats['scenes']} scenes, both turns and outcomes", 20, True, ink)
    label(
        459,
        946,
        f"Whole-frame MSE fell by {100 * (1 - 1 / both['latest_over_memory_mse']):.0f}%.",
        20,
        True,
        teal,
    )
    label(
        775,
        946,
        f"After movement, error in the old and new positions rose {loss:.2f}×.",
        20,
        True,
        clay,
    )
    page.save(root / "revisit.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=Path(__file__).parent / "results")
    draw_figure(p.parse_args().results)
