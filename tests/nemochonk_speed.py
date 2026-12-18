"""Profiles, screened head, sweep prefill, lookahead and dynamic drafts keep the serial full-head tokens."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import nemochonk_generation as fixture

# Three prompt rows that end on the token the fixture seeds.
PROMPT = "(hello"
EXPECTED = ["1000", "1001", "1002", "1003"]
UNIT = 11698176


def run(exe, root, *args, env=None, ok=True):
    command = [exe, "--model", str(root), "--prompt", PROMPT, "--tokens", "4", "--digest", "--stats", *args]
    done = subprocess.run(command, capture_output=True, text=True, env=env)
    print(" ".join(args) or "(default)", done.returncode, done.stderr.strip(), flush=True)
    if not ok:
        if not done.returncode:
            raise AssertionError("an invalid invocation succeeded")
        return None
    if done.returncode:
        raise AssertionError("runner failed")
    result = dict(ids=None, tiers=[])
    for line in done.stderr.splitlines():
        words = line.split()
        if words and all(word.isdigit() for word in words):
            result["ids"] = words
        elif line.startswith("hidden digest "):
            result["digest"] = words[2]
        elif line.startswith("profile "):
            result["profile"] = dict(zip(words[0:12:2], words[1:12:2]))
            result["dynamic"] = "dynamic" in words
            result["budget"] = {name: int(words[words.index(name) + 1])
                                for name in ["windows", "drafted", "accepted", "refused", "dropped"]}
        elif line.startswith("screened head "):
            result["screen"] = {words[i]: int(words[i + 1]) for i in range(2, len(words), 2)}
        elif line.startswith("TierStream tiers "):
            result["tiers"].append({name: int(words[words.index(name) + 1])
                                    for name in ["device", "host", "file", "overlap", "held", "held-evicted",
                                                 "held-file-reads", "held-writeback", "landings", "promoted"]})
        elif line.startswith("TierStream expert D2H "):
            result["d2h"] = int(words[3])
    return result


def same(reference, other):
    if other["ids"] != EXPECTED or other["ids"] != reference["ids"]:
        raise AssertionError("tokens differ from the serial full-head run")
    if other["digest"] != reference["digest"]:
        raise AssertionError("committed hidden rows differ from the serial full-head run")


def bank(root):
    """Thirty-seven sparse banks. The zero router picks experts 0..9, whose bytes are zero as in the checkpoint."""
    sources, layers = [], []
    for slot in range(37):
        path = root / f"moe-{slot:02d}.bin"
        with path.open("xb") as file:
            fixture.sparse(file)
            # Only the last byte is written, so the bank occupies no clusters ahead of it.
            file.seek(512 * UNIT - 1)
            file.write(b"\0")
        sources.append(dict(path=path.as_posix(), align=4096))
        part = dict(name="expert", source=slot, format="x-nemochonk-mxfp4-e8m0", offset=0, stride=UNIT, bytes=UNIT)
        layers.append(dict(index=slot, kind="moe", n_units=512, top_k=10, parts=[part]))
    desc = root / "desc.json"
    desc.write_text(json.dumps({"schema": "strix-stream/desc-v1", "engine": "nemochonk", "unit_align": 256,
                                "sources": sources, "layers": layers}), encoding="utf-8")
    return desc


exe, assets, shapes, *options = sys.argv[1:]
with tempfile.TemporaryDirectory() as temp:
    root = Path(temp)
    fixture.model(root, assets, shapes)
    memory = ["--ram-total-gib", "3", "--vram-total-gib", "4"]
    serial = run(exe, root, *memory, "--serial-rows", "--target-only")
    if serial["ids"] != EXPECTED or int(serial["profile"]["prompt"]) < 3:
        raise AssertionError("fixture prompt")

    # Tier words. Every tier keeps the tokens; the tier only selects the schedule.
    exact = run(exe, root, *memory, "--profile", "exact")
    fast = run(exe, root, *memory, "--profile", "fast")
    turbo = run(exe, root, *memory, "--profile", "turbo")
    for word, result, head, ahead, dynamic in [("exact", exact, "full", "0", False), ("fast", fast, "screened", "1", True),
                                               ("turbo", turbo, "screened", "2", True)]:
        same(serial, result)
        profile = result["profile"]
        if (profile["profile"], profile["rows"], profile["head"], profile["lookahead"], profile["drafts"],
                result["dynamic"]) != (word, "sweep", head, ahead, "3", dynamic):
            raise AssertionError("resolved profile " + word)
    run(exe, root, *memory, "--profile", "bogus", ok=False)
    run(exe, root, *memory, "--profile", "quality", ok=False)

    # The fixed three-draft window accepts two drafts and corrects the third.
    if exact["budget"]["drafted"] != 3 or exact["budget"]["accepted"] != 2:
        raise AssertionError("fixed draft window")

    # Screened head: the same argmax from under one percent of the rows.
    screened = run(exe, root, *memory, "--screened-lm-head", "--target-only")
    same(serial, screened)
    screen = screened["screen"]
    if screen["fallbacks"] or screen["picks"] < 4 or screen["candidates"] * 100 > screen["picks"] * screen["rows"]:
        raise AssertionError("screened head did not prune 99% of the rows")

    # Dynamic drafts with a deeper limit only choose how many rows are verified.
    dynamic = run(exe, root, *memory, "--mtp-dynamic", "--mtp-max-drafts", "5")
    same(serial, dynamic)
    if not dynamic["dynamic"] or dynamic["profile"]["drafts"] != "5":
        raise AssertionError("dynamic draft budget")

    if "--tiers" in options:
        desc = bank(root)
        memory = ["--ram-total-gib", "6", "--vram-total-gib", "12", "--experts-dir", str(desc)]
        env = dict(os.environ, DG_HOTPIN="1", DG_PREFILL_TRANSIENT="1", DG_PREFILL_PROMOTE_MAX="16",
                   DG_PREFILL_HOT_PROTECT_PCT="60")
        # Prompt rows hold each layer's union once; decode windows export their rows.
        held = run(exe, root, *memory, "--profile", "fast", env=env)
        same(serial, held)
        tiers = held["tiers"][0]
        # Total D2H includes async RAM refill of persistent victims. Check the held-layer counter separately.
        if tiers["held-writeback"] or tiers["held-file-reads"] > 10 * 37:
            raise AssertionError("transient prefill copied an expert to the host or read one twice")
        # Without the transient switch a tile is the rows one export carries. No clean host copies.
        env = dict(os.environ, DG_HOTPIN="0", DG_PREFILL_TRANSIENT="0")
        tiled = run(exe, root, *memory, "--tier-clean-copies", "0", env=env)
        same(serial, tiled)
        tiers = tiled["tiers"][0]
        if tiers["overlap"] or tiers["held"] or not tiers["device"]:
            raise AssertionError("device and host residents overlap")
print("profiles, screened head, sweep prefill and dynamic drafts match the serial full-head run")
