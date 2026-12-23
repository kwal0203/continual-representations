import re
from hashlib import sha256

from ..contracts import Selection, safe


def selections(requests, layouts, available=None):
    result = []
    if not isinstance(requests, list):
        raise ValueError("capture must be a list")
    keys = set()
    for item in requests:
        if not isinstance(item, dict) or ("site" in item) == ("module" in item):
            raise ValueError("capture requires exactly one of site or module")
        if "module" in item:
            entry = physical(item)
            if entry.site in keys:
                raise ValueError(f"duplicate result key {entry.site}, supply a unique alias")
            keys.add(entry.site)
            result.append(entry)
            continue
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
            if any(p.site == name and p.reducer == reducer for p in result):
                raise ValueError(f"duplicate capture {entry}")
            result.append(entry)
    if keys.intersection(p.site for p in result if not p.module):
        raise ValueError("logical and physical cache keys collide")
    if not result:
        raise ValueError("empty capture plan")
    return result


LAYOUTS = {
    "identity": "BD",
    "spatial_mean": "BCHW",
    "mean": "BTD",
    "last": "BTD",
    "visual_mean": "BTD",
    "text_mean": "BTD",
}


def physical(item):
    unknown = item.keys() - {"module", "reducer", "alias", "output_path", "call", "layout", "mask"}
    if unknown:
        raise ValueError(f"unknown module capture options: {unknown}")
    name = item["module"]
    if not isinstance(name, str) or not name:
        raise ValueError("expected nonempty module name")
    reducer = safe(item.get("reducer"))
    if reducer not in LAYOUTS:
        raise ValueError(f"{name}: valid reducers {list(LAYOUTS)}")
    layout = item.get("layout", LAYOUTS[reducer])
    if layout != LAYOUTS[reducer]:
        raise ValueError(f"{name}: {reducer} requires layout {LAYOUTS[reducer]}")
    path = item.get("output_path", [])
    if not isinstance(path, list) or any(type(k) not in (int, str) for k in path):
        raise ValueError(f"{name}: output_path requires a list of indices or keys")
    call = item.get("call")
    if "call" in item and (type(call) is not int or call < 0):
        raise ValueError(f"{name}: call must be a nonnegative integer")
    mask = item.get("mask")
    if "mask" in item and (not isinstance(mask, str) or not mask or layout == "BD"):
        raise ValueError(f"{name}: invalid mask for {layout}")
    alias = safe(item["alias"]) if "alias" in item else None
    # A raw PyTorch name may contain characters unsafe for a file path.

    key = alias or name
    if len(key) > 220 or not re.fullmatch(r"[A-Za-z0-9_.-]+", key):
        key = "encoded." + sha256(key.encode()).hexdigest()
    return Selection("module." + key, reducer, name, alias, tuple(path), call, layout, mask)
