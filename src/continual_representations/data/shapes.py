import itertools
import random

from PIL import Image, ImageDraw

from ..contracts import Sample
from ..storage import sha

VOCAB = {"colour": ["red", "green", "blue"], "count": ["1", "2", "3"]}
QUESTIONS = {
    "shape": ["What shape are the objects?", "Which shape do you see?"],
    "colour": ["What colour are the objects?", "Which colour do you see?"],
    "count": ["How many objects are there?", "Count the objects."],
}


def generate(root, c, seed):
    counts = c.get("samples_per_task", {})
    if set(counts) != {"train", "probe_fit", "eval"} or any(
        type(n) is not int or n < 0 for n in counts.values()
    ):
        raise ValueError("provide nonnegative train, probe_fit and eval counts")
    if set(c["tasks"]) - QUESTIONS.keys():
        raise ValueError(f"shapes tasks must be selected from {list(QUESTIONS)}")
    rng = random.Random(seed)
    n = c["image_size"]
    for split in ("train", "probe_fit", "eval"):
        total = c["samples_per_task"][split]
        combos = []
        while len(combos) < total:
            block = list(itertools.product(range(3), repeat=3))
            rng.shuffle(block)
            combos.extend(block)
        for i, (colour, count, shape) in enumerate(combos[:total]):
            scene = f"{split}-{i:05}"
            path = f"data/{scene}.png"
            im = Image.new("RGB", (n, n), "white")
            draw = ImageDraw.Draw(im)
            for cell in rng.sample(range(4), count + 1):
                size = rng.randint(n // 5, n // 3)
                x, y = [a * (n // 2) + rng.randrange(n // 2 - size) for a in (cell % 2, cell // 2)]
                box = (x, y, x + size, y + size)
                fill = VOCAB["colour"][colour]
                if shape == 2:
                    draw.polygon([(x + size // 2, y), (x, y + size), (x + size, y + size)], fill)
                else:
                    (draw.ellipse if shape else draw.rectangle)(box, fill)
            im.save(root / path)
            labels = {
                "colour": fill,
                "count": str(count + 1),
                "shape": ["square", "circle", "triangle"][shape],
            }
            for task in c["tasks"]:
                label = labels[task]
                yield Sample(
                    scene + "-" + task,
                    scene,
                    task,
                    split,
                    path,
                    QUESTIONS[task][0],
                    label,
                    sha(root / path),
                )
