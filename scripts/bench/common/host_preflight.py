#!/usr/bin/env python3
"""Collect one rank's preflight evidence and apply its declared limits."""

import json
import math
import os
from pathlib import Path
import platform
import shutil
import sys


def read(path):
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return None


def collect(root):
    temperatures = []
    for label in sorted(root.glob("sys/class/hwmon/hwmon*/temp*_label")):
        if read(label) != "Tctl":
            continue
        value = read(label.with_name(label.name.removesuffix("_label") + "_input"))
        try:
            temperatures.append(int(value) / 1000)
        except (TypeError, ValueError):
            continue

    available = None
    for line in (read(root / "proc/meminfo") or "").splitlines():
        fields = line.split()
        if len(fields) == 3 and fields[0] == "MemAvailable:" and fields[1].isdecimal() and fields[2] == "kB":
            available = int(fields[1]) * 1024
            break

    filesystems = {}
    for name in ("tmp", "dev/shm"):
        try:
            usage = shutil.disk_usage(root / name)
        except OSError:
            continue
        filesystems[name] = {"used_bytes": usage.used, "free_bytes": usage.free}

    params = root / "sys/module"
    perfopt = read(params / "amdgpu/parameters/iommu_perfopt")
    if perfopt is None:
        prefix = "amdgpu.iommu_perfopt="
        for word in (read(root / "proc/cmdline") or "").split():
            if word.startswith(prefix):
                perfopt = word.removeprefix(prefix)

    links = {}
    for link in sorted(root.glob("sys/bus/thunderbolt/devices/*")):
        values = {field: read(link / field) for field in ("rx_speed", "rx_lanes", "tx_speed", "tx_lanes")}
        if any(value is not None for value in values.values()):
            links[link.name] = values

    return {"kernel": platform.release(), "tctl_c": max(temperatures, default=None),
            "mem_available_bytes": available, "filesystems": filesystems, "iommu_perfopt": perfopt,
            "usb4_links": links, "usb4_clx_policy": read(params / "thunderbolt/parameters/clx")}


def limit(env, key):
    if not env.get(key):
        return None
    value = float(env[key])
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{key} must be a positive finite number")
    return value


def assess(data, env):
    failures = []
    try:
        max_temp = limit(env, "KIT_MAX_TCTL_C")
        min_memory = limit(env, "KIT_MIN_MEM_GIB")
        max_shm = limit(env, "KIT_MAX_SHM_USED_GIB")
    except ValueError as exc:
        return [str(exc)]
    if max_temp is not None and (data["tctl_c"] is None or data["tctl_c"] > max_temp):
        failures.append(f"Tctl {data['tctl_c']} C exceeds {max_temp} C or is unavailable")
    memory = data["mem_available_bytes"]
    if min_memory is not None and (memory is None or memory < min_memory * 2**30):
        failures.append(f"MemAvailable {memory} bytes is below {min_memory} GiB or is unavailable")
    shm = data["filesystems"].get("dev/shm", {}).get("used_bytes")
    if max_shm is not None and (shm is None or shm > max_shm * 2**30):
        failures.append(f"Shared memory usage {shm} bytes exceeds {max_shm} GiB or is unavailable")
    lock = env.get("KIT_BUILD_LOCK")
    if lock:
        try:
            Path(lock).lstat()
        except FileNotFoundError:
            pass
        except OSError:
            failures.append("Build lock could not be checked")
        else:
            failures.append("Build lock is held")
    return failures


def main():
    data = collect(Path("/"))
    data["failures"] = assess(data, os.environ)
    print(json.dumps(data))
    return 2 if data["failures"] else 0


if __name__ == "__main__":
    sys.exit(main())
