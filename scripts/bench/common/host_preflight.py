#!/usr/bin/env python3
"""Collect one rank's preflight evidence and apply its declared limits.

    host_preflight.py                         evidence + failures as one JSON line (rc 2 when a limit fails)
    host_preflight.py clean PREFIX TTL_S      remove this user's own stale kit scratch (tmp, dev/shm) older than TTL_S

Every limit is opt-in through the environment, so a kit states exactly what its arms need:
    KIT_MAX_TCTL_C, KIT_MAX_GPU_C, KIT_MAX_NVME_C   temperatures (CPU Tctl, GPU hwmon, NVMe composite)
    KIT_MIN_MEM_GIB                                 MemAvailable floor
    KIT_MAX_SHM_USED_GIB, KIT_MAX_OWN_SHM_GIB       shared memory in use (all users / this user)
    KIT_BUILD_LOCK                                  a held build lock refuses the run
    KIT_BUILD_EXCLUSIVE=1                           any running compiler process refuses the run
    KIT_GPU_EXCLUSIVE=1                             any other readable process holding /dev/kfd refuses the run
    KIT_LAST_TURN_FILE + KIT_MIN_GAP_S              seconds since the marker's mtime (the previous GPU turn)
    KIT_REQUIRE_LOCALE_C=1                          numeric locale must be C / POSIX (decimal point is '.')
    KIT_REQUIRE_IOMMU_PERFOPT, KIT_REQUIRE_USB4_CLX expected amdgpu iommu_perfopt / thunderbolt clx values
Each failure names the observed value and the knob that refused it, so a refusal says what to change.
"""

import json
import math
import os
from pathlib import Path
import platform
import shutil
import sys
import time

COMPILERS = frozenset(("cc1", "cc1plus", "clang", "clang++", "clang-offload-bu", "lld", "ld.lld", "ld", "hipcc",
                       "nvcc", "cicc", "ptxas", "ninja", "make"))
SCRATCH = ("tmp", "dev/shm")
OWN_SCAN_LIMIT = 20000


def read(path):
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return None


def hwmon_temps(root, name, label=None):
    """Temperatures (C) of every hwmon device called NAME, restricted to sensors labelled LABEL when given."""
    values = []
    for dev in sorted(root.glob("sys/class/hwmon/hwmon*")):
        if read(dev / "name") != name:
            continue
        for sensor in sorted(dev.glob("temp*_input")):
            if label is not None and read(sensor.with_name(sensor.name.replace("_input", "_label"))) != label:
                continue
            try:
                values.append(int(read(sensor)) / 1000)
            except (TypeError, ValueError):
                continue
    return values


def processes(root):
    """(pid, comm, proc dir) of every numeric /proc entry."""
    for entry in sorted(root.glob("proc/[0-9]*")):
        if entry.name.isdecimal():
            yield int(entry.name), read(entry / "comm") or "", entry


def kfd_holders(root, self_pid):
    """Readable processes other than this one holding /dev/kfd open (other users' fds are unreadable: not listed)."""
    holders = []
    for pid, comm, entry in processes(root):
        if pid == self_pid:
            continue
        try:
            fds = list((entry / "fd").iterdir())
        except OSError:
            continue
        for fd in fds:
            try:
                target = os.readlink(fd)
            except OSError:
                continue
            if target == "/dev/kfd":
                holders.append(f"{pid}:{comm}")
                break
    return holders


def own_bytes(path, uid):
    """Bytes of regular files under PATH owned by UID (no symlink following, bounded scan)."""
    total, seen, stack = 0, 0, [path]
    while stack and seen < OWN_SCAN_LIMIT:
        try:
            entries = list(os.scandir(stack.pop()))
        except OSError:
            continue
        for item in entries:
            seen += 1
            try:
                st = item.stat(follow_symlinks=False)
            except OSError:
                continue
            if item.is_dir(follow_symlinks=False):
                stack.append(item.path)
            elif item.is_file(follow_symlinks=False) and st.st_uid == uid:
                total += st.st_size
    return total


def numeric_locale(env):
    for key in ("LC_ALL", "LC_NUMERIC", "LANG"):
        if env.get(key):
            return env[key]
    return "C"


def collect(root, env=None, self_pid=None, uid=None, now=None):
    env = os.environ if env is None else env
    self_pid = os.getpid() if self_pid is None else self_pid
    uid = getattr(os, "getuid", lambda: -1)() if uid is None else uid
    now = time.time() if now is None else now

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
    for name in SCRATCH:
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

    compilers = sorted(f"{pid}:{comm}" for pid, comm, _ in processes(root) if comm in COMPILERS and pid != self_pid)

    since_turn = None
    marker = env.get("KIT_LAST_TURN_FILE")
    if marker:
        try:
            since_turn = round(now - Path(marker).stat().st_mtime, 1)
        except OSError:
            since_turn = None

    return {"kernel": platform.release(), "tctl_c": max(temperatures, default=None),
            "gpu_temp_c": max(hwmon_temps(root, "amdgpu"), default=None),
            "nvme_temp_c": max(hwmon_temps(root, "nvme", "Composite"), default=None),
            "mem_available_bytes": available, "filesystems": filesystems,
            "own_shm_bytes": own_bytes(root / "dev/shm", uid) if uid >= 0 else None,
            "iommu_perfopt": perfopt, "usb4_links": links, "usb4_clx_policy": read(params / "thunderbolt/parameters/clx"),
            "compile_procs": compilers, "kfd_holders": kfd_holders(root, self_pid),
            "since_last_turn_s": since_turn, "numeric_locale": numeric_locale(env)}


def limit(env, key):
    if not env.get(key):
        return None
    value = float(env[key])
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{key} must be a positive finite number")
    return value


def enabled(env, key):
    value = env.get(key, "")
    if value not in ("", "0", "1"):
        raise ValueError(f"{key} must be 0 or 1")
    return value == "1"


def assess(data, env):
    failures = []
    try:
        max_temp = limit(env, "KIT_MAX_TCTL_C")
        max_gpu = limit(env, "KIT_MAX_GPU_C")
        max_nvme = limit(env, "KIT_MAX_NVME_C")
        min_memory = limit(env, "KIT_MIN_MEM_GIB")
        max_shm = limit(env, "KIT_MAX_SHM_USED_GIB")
        max_own_shm = limit(env, "KIT_MAX_OWN_SHM_GIB")
        min_gap = limit(env, "KIT_MIN_GAP_S")
        build_exclusive = enabled(env, "KIT_BUILD_EXCLUSIVE")
        gpu_exclusive = enabled(env, "KIT_GPU_EXCLUSIVE")
        locale_c = enabled(env, "KIT_REQUIRE_LOCALE_C")
    except ValueError as exc:
        return [str(exc)]
    if max_temp is not None and (data["tctl_c"] is None or data["tctl_c"] > max_temp):
        failures.append(f"Tctl {data['tctl_c']} C exceeds {max_temp} C or is unavailable")
    for key, cap, name in (("gpu_temp_c", max_gpu, "GPU"), ("nvme_temp_c", max_nvme, "NVMe")):
        if cap is not None and (data.get(key) is None or data[key] > cap):
            failures.append(f"{name} temperature {data.get(key)} C exceeds {cap} C or is unavailable "
                            f"(wait for it to cool or raise KIT_MAX_{name.upper()}_C)")
    memory = data["mem_available_bytes"]
    if min_memory is not None and (memory is None or memory < min_memory * 2**30):
        failures.append(f"MemAvailable {memory} bytes is below {min_memory} GiB or is unavailable")
    shm = data["filesystems"].get("dev/shm", {}).get("used_bytes")
    if max_shm is not None and (shm is None or shm > max_shm * 2**30):
        failures.append(f"Shared memory usage {shm} bytes exceeds {max_shm} GiB or is unavailable")
    own_shm = data.get("own_shm_bytes")
    if max_own_shm is not None and (own_shm is None or own_shm > max_own_shm * 2**30):
        failures.append(f"Own shared memory {own_shm} bytes exceeds {max_own_shm} GiB or is unavailable "
                        "(run 'host_preflight.py clean PREFIX TTL_S' for the kit's own scratch)")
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
    if build_exclusive and data.get("compile_procs"):
        procs = data["compile_procs"]
        failures.append(f"{len(procs)} compiler processes are running ({', '.join(procs[:4])}): "
                        "wait for the build or unset KIT_BUILD_EXCLUSIVE")
    if gpu_exclusive and data.get("kfd_holders"):
        failures.append(f"/dev/kfd is held by {', '.join(data['kfd_holders'][:4])}: another GPU process is running")
    if min_gap is not None:
        since = data.get("since_last_turn_s")
        if not env.get("KIT_LAST_TURN_FILE"):
            failures.append("KIT_MIN_GAP_S needs KIT_LAST_TURN_FILE (the previous turn's marker)")
        elif since is not None and since < min_gap:
            failures.append(f"Previous GPU turn ended {since} s ago, below KIT_MIN_GAP_S {min_gap} s")
    if locale_c and data.get("numeric_locale") not in ("C", "POSIX", "C.UTF-8", "C.utf8"):
        failures.append(f"Numeric locale {data.get('numeric_locale')} is not C: run the kit under LC_ALL=C")
    for key, field, name in (("KIT_REQUIRE_IOMMU_PERFOPT", "iommu_perfopt", "amdgpu iommu_perfopt"),
                             ("KIT_REQUIRE_USB4_CLX", "usb4_clx_policy", "thunderbolt clx")):
        if env.get(key) and data.get(field) != env[key]:
            failures.append(f"{name} is {data.get(field)}, the kit requires {env[key]} ({key})")
    return failures


def clean(root, prefix, ttl_s, uid=None, now=None):
    """Remove top-level entries of tmp and dev/shm named PREFIX*, owned by UID and untouched for TTL_S seconds.

    Never follows symlinks (a link is removed as a link), never touches other users' entries."""
    if len(prefix) < 3 or "/" in prefix or prefix.startswith("."):
        raise ValueError("PREFIX must be at least 3 characters, without '/' and not hidden")
    if not math.isfinite(ttl_s) or ttl_s < 60:
        raise ValueError("TTL_S must be at least 60 seconds")
    uid = getattr(os, "getuid", lambda: -1)() if uid is None else uid
    now = time.time() if now is None else now
    removed, kept = [], []
    for name in SCRATCH:
        base = root / name
        try:
            entries = sorted(base.iterdir())
        except OSError:
            continue
        for path in entries:
            if not path.name.startswith(prefix):
                continue
            try:
                st = path.lstat()
            except OSError:
                continue
            if st.st_uid != uid or now - st.st_mtime < ttl_s:
                kept.append(str(path))
                continue
            try:
                if path.is_dir() and not path.is_symlink():
                    shutil.rmtree(path)
                else:
                    path.unlink()
                removed.append(str(path))
            except OSError:
                kept.append(str(path))
    return {"removed": removed, "kept": kept}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "clean":
        if len(argv) != 3:
            print("usage: host_preflight.py clean PREFIX TTL_S", file=sys.stderr)
            return 64
        try:
            print(json.dumps(clean(Path("/"), argv[1], float(argv[2]))))
        except ValueError as exc:
            print(f"host_preflight: {exc}", file=sys.stderr)
            return 64
        return 0
    data = collect(Path("/"))
    data["failures"] = assess(data, os.environ)
    print(json.dumps(data))
    return 2 if data["failures"] else 0


if __name__ == "__main__":
    sys.exit(main())
