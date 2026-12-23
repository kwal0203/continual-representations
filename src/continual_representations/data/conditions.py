from PIL import Image, ImageFilter

from .shapes import QUESTIONS


def inputs(root, s, cond, c):
    im = Image.open(root / s.image_path).convert("RGB")
    if cond in ("blur", "combined"):
        im = im.filter(ImageFilter.GaussianBlur(c["blur_radius_px"]))
    q = (
        c.get("paraphrases", {}).get(s.task_id, QUESTIONS.get(s.task_id, ["", ""])[1])
        if cond in ("combined", "paraphrase")
        else s.question
    )
    return im, q


def sheet(root, rows, c):
    canvas = Image.new("RGB", (8 * 96, len(c["conditions"]) * 96))
    for j, cond in enumerate(c["conditions"]):
        for i, s in enumerate(
            [r for r in rows if r.split == "eval" and r.task_id == c["tasks"][0]][:8]
        ):
            canvas.paste(inputs(root, s, cond, c)[0].resize((96, 96)), (96 * i, 96 * j))
    canvas.save(root / "data/contact_sheet.png")
