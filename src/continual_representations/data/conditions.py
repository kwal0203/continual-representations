from PIL import Image, ImageFilter

from ..contracts import Prompt
from .shapes import QUESTIONS


def blur(p, task_id, c):
    if p.image is None:
        raise ValueError("blur requires an image")
    return Prompt(p.image.filter(ImageFilter.GaussianBlur(c["blur_radius_px"])), p.text)


def paraphrase(p, task_id, c):
    q = c.get("paraphrases", {}).get(task_id)
    if not q and c["source"] == "shapes":
        q = QUESTIONS[task_id][1]
    if not p.text or not q:
        raise ValueError("paraphrase requires text and a configured alternative")
    return Prompt(p.image, q)


TRANSFORMS = {
    "clean": lambda p, s, c: p,
    "blur": blur,
    "paraphrase": paraphrase,
    "combined": lambda p, s, c: paraphrase(blur(p, s, c), s, c),
}


def prompt(root, s, cond, c, task):
    from ..registry import conditions

    image = Image.open(root / s.image_path).convert("RGB") if s.image_path else None
    p = conditions[cond](Prompt(image, s.question), s.task_id, c)
    return task.make_prompt(p.image, p.text)


def sheet(root, rows, c, tasks):
    examples = [
        s for s in rows if s.split == "eval" and s.image_path and s.task_id == next(iter(tasks))
    ][:8]
    if not examples:
        return
    canvas = Image.new("RGB", (len(examples) * 96, len(c["conditions"]) * 96))
    for j, cond in enumerate(c["conditions"]):
        for i, s in enumerate(examples):
            canvas.paste(
                prompt(root, s, cond, c, tasks[s.task_id]).image.resize((96, 96)), (96 * i, 96 * j)
            )
    canvas.save(root / "data/contact_sheet.png")
