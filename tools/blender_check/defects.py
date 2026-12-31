"""Defect matching shared by mesh checks and both CPU decision gates."""

from collections import defaultdict


def violation_key(row):
    """Read serialized keys without letting stale fields conceal a change."""
    key = row.get("key")
    if isinstance(key, (list, tuple)) and len(key) in (4, 5):
        if len(key) == 4:
            key = (key[0], row.get("object"), *key[1:])
        fields = ("code", "object", "region", "morph", "sample" if "sample" in row else "value")
        if any(name in row and row[name] != value for name, value in zip(fields, key)):
            raise ValueError("inconsistent defect key")
        return tuple(key)
    return (row.get("code", row.get("check")), row.get("object"), row.get("region"),
            row.get("morph"), row.get("sample", row.get("value")))


def defect_identity(v):
    return (v["code"], v.get("object"), v["region"], v.get("morph"), v.get("sample", v.get("value")))


def measured_excess(v):
    x, limit = v.get("measured"), v.get("limit")
    if isinstance(x, (float, int)):
        if isinstance(limit, (float, int)):
            return abs(x - limit)
        if isinstance(limit, (list, tuple)) and len(limit) == 2:
            return max(limit[0] - x, x - limit[1], 0)
    return 1


def defect_regressions(candidate, baseline, best):
    """Match worst to worst within each identity against both reference lists."""

    def grouped(rows):
        groups = defaultdict(list)
        for row in rows:
            groups[violation_key(row)].append(row)
        for group in groups.values():
            group.sort(key=measured_excess, reverse=True)
        return groups

    refs = grouped(baseline), grouped(best)
    return [
        row
        for key, rows in grouped(candidate).items()
        for i, row in enumerate(rows)
        if any(i >= len(ref[key]) or measured_excess(row) > measured_excess(ref[key][i]) for ref in refs)
    ]
