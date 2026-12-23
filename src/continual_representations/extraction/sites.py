from ..contracts import Selection, safe


def selections(requests, layouts, available=None):
    result = []
    for item in requests:
        if set(item) != {"site", "reducer"}:
            raise ValueError("unknown capture option")
        site = safe(item["site"])
        reducer = safe(item["reducer"])
        names = [site]
        key = site
        if site not in layouts:
            family, _, index = site.rpartition(".")
            key = family + ".*"
            if key not in layouts or not (index.isdigit() or index in ("last", "all")):
                raise ValueError(f"invalid site {site}, available {list(layouts)}")
            if available is not None and not index.isdigit():
                layers = sorted(
                    [
                        k
                        for k in available
                        if k.rpartition(".")[0] == family and k.rpartition(".")[2].isdigit()
                    ],
                    key=lambda k: int(k.split(".")[-1]),
                )
                if not layers:
                    raise ValueError(f"no layers for {site}")
                names = layers if index == "all" else layers[-1:]
        if reducer not in layouts[key]:
            raise ValueError(f"{site} valid reducers: {layouts[key]}")
        for name in names:
            if available is not None and name not in available:
                raise ValueError(f"missing capture site {name}")
            entry = Selection(name, reducer)
            if entry in result:
                raise ValueError(f"duplicate capture {entry}")
            result.append(entry)
    if not result:
        raise ValueError("empty capture plan")
    return result
