from numpy.linalg import norm


def trajectory(steps, arrays, timed=True):
    path = 0.0
    for i, (step, x) in enumerate(zip(steps, arrays, strict=True)):
        if i and step <= steps[i - 1]:
            raise ValueError("non-increasing steps")
        distance = norm(x - arrays[i - 1]) if i else 0.0
        path += distance
        displacement = norm(x - arrays[0])
        yield dict(
            step=step if timed else None,
            distance=distance,
            speed=distance / (step - steps[i - 1]) if i and timed else None,
            path=path,
            displacement=displacement,
            efficiency=displacement / path if path else None,
        )
