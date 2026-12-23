#!/usr/bin/env python3
"""Static hygiene validation for Strix Dockerfiles under packaging/docker/.

Stdlib-only, fast, GPU-free, and secret-free. Safe to run in CI and via ctest.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
import shlex
import unittest


REPO_ROOT = Path(__file__).resolve().parents[2]
DOCKER_DIR = REPO_ROOT / "packaging" / "docker"

SECRET_VALUE_PATTERNS = (
    re.compile(r"\bghp_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bsk-[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
    re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"),
)

SECRET_KEY_RE = re.compile(
    r"(?:^|_)(?:SECRET|TOKEN|PASSWORD|PASSWD|API_KEY|PRIVATE_KEY|ACCESS_KEY)(?:$|_)",
    re.IGNORECASE,
)

ROOT_RATIONALE_RE = re.compile(
    r"^\s*#\s*(?:root-rationale|USER\s+root\s+rationale)\s*:\s*\S+",
    re.IGNORECASE,
)

ALLOWED_ENTRYPOINTS = {
    "strix",
    "strix-serve",
    "/usr/bin/strix",
    "/usr/bin/strix-serve",
}

HEALTHCHECK_OPTIONS = {
    "--interval",
    "--timeout",
    "--start-period",
    "--start-interval",
    "--retries",
}


@dataclass(frozen=True)
class Instruction:
    lineno: int
    keyword: str
    args: str
    stage_index: int


def parse_dockerfile(text: str) -> tuple[list[Instruction], dict[int, list[str]]]:
    """Parse a Dockerfile into logical instructions and per-stage comment lines."""
    instructions: list[Instruction] = []
    stage_comments: dict[int, list[str]] = {-1: []}
    stage_index = -1

    lines = text.splitlines()
    idx = 0
    while idx < len(lines):
        raw = lines[idx]
        stripped = raw.strip()
        if not stripped:
            idx += 1
            continue
        if stripped.startswith("#"):
            stage_comments.setdefault(stage_index, []).append(raw)
            idx += 1
            continue

        start_lineno = idx + 1
        parts = [raw.rstrip()]
        while parts[-1].endswith("\\") and idx + 1 < len(lines):
            parts[-1] = parts[-1][:-1]
            idx += 1
            next_line = lines[idx].strip()
            if next_line.startswith("#"):
                continue
            parts.append(next_line)

        logical = " ".join(part.strip() for part in parts if part.strip())
        match = re.match(r"^([A-Za-z]+)\s+(.*)$", logical)
        if not match:
            raise ValueError(f"Line {start_lineno}: malformed Dockerfile instruction: {logical!r}")

        keyword = match.group(1).upper()
        args = match.group(2).strip()
        if keyword == "FROM":
            stage_index += 1
            stage_comments.setdefault(stage_index, [])
        instructions.append(Instruction(start_lineno, keyword, args, stage_index))
        idx += 1

    return instructions, stage_comments


def expand_arg_vars(value: str, arg_defaults: dict[str, str]) -> str:
    def _replace(match: re.Match[str]) -> str:
        name = match.group(1) or match.group(2)
        return arg_defaults.get(name, match.group(0))

    return re.sub(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}|\$([A-Za-z_][A-Za-z0-9_]*)", _replace, value)


def parse_arg_assignment(args: str) -> tuple[str, str | None]:
    if "=" in args:
        name, val = args.split("=", 1)
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        return name.strip(), val
    return args.strip(), None


def parse_env_assignments(args: str) -> list[tuple[str, str]]:
    tokens = shlex.split(args)
    if not tokens:
        return []
    if "=" in tokens[0]:
        pairs: list[tuple[str, str]] = []
        for token in tokens:
            if "=" in token:
                k, v = token.split("=", 1)
                pairs.append((k, v))
        return pairs
    if len(tokens) >= 2:
        return [(tokens[0], " ".join(tokens[1:]))]
    return []


def validate_dockerfile_text(text: str, repo_root: Path, label: str = "Dockerfile") -> list[str]:
    """Return a list of hygiene errors found in the Dockerfile text (empty if valid)."""
    errors: list[str] = []
    lines = text.splitlines()
    if not lines or not lines[0].strip().startswith("# syntax="):
        errors.append(f"{label}: missing '# syntax=...' BuildKit directive on line 1")

    try:
        instructions, stage_comments = parse_dockerfile(text)
    except ValueError as exc:
        return [f"{label}: {exc}"]

    global_args: dict[str, str] = {}
    stage_names: set[str] = set()
    from_count = 0

    for inst in instructions:
        if inst.stage_index == -1 and inst.keyword == "ARG":
            name, val = parse_arg_assignment(inst.args)
            if val is not None:
                global_args[name] = val

        # 1. Secret / token scanning across all instructions.
        for pattern in SECRET_VALUE_PATTERNS:
            if pattern.search(inst.args):
                errors.append(f"{label}:{inst.lineno}: potential hardcoded secret in {inst.keyword}")

        if inst.keyword == "ARG":
            name, val = parse_arg_assignment(inst.args)
            if SECRET_KEY_RE.search(name) and val:
                errors.append(
                    f"{label}:{inst.lineno}: ARG {name} must not have a hardcoded non-empty default"
                )
        elif inst.keyword == "ENV":
            for key, val in parse_env_assignments(inst.args):
                if SECRET_KEY_RE.search(key) and val:
                    errors.append(
                        f"{label}:{inst.lineno}: ENV {key} must not have a hardcoded non-empty value"
                    )

        # 2. FROM image pinning and stage tracking.
        if inst.keyword == "FROM":
            from_count += 1
            tokens = inst.args.split()
            tokens = [t for t in tokens if not t.startswith("--platform=")]
            if not tokens:
                errors.append(f"{label}:{inst.lineno}: FROM missing base image")
                continue

            image_ref = expand_arg_vars(tokens[0], global_args)
            if "$" in image_ref:
                errors.append(f"{label}:{inst.lineno}: FROM base image has unresolved variable: {image_ref}")
            elif image_ref != "scratch":
                has_digest = "@sha256:" in image_ref
                # Split off registry port if present (e.g. localhost:5000/repo:tag).
                last_segment = image_ref.rsplit("/", 1)[-1]
                has_tag = ":" in last_segment and not has_digest
                if not has_digest and not has_tag:
                    errors.append(
                        f"{label}:{inst.lineno}: FROM image must pin a tag or @sha256 digest: {image_ref}"
                    )
                elif has_tag and last_segment.rsplit(":", 1)[1].lower() == "latest":
                    errors.append(
                        f"{label}:{inst.lineno}: FROM image must not use ':latest': {image_ref}"
                    )

            if len(tokens) >= 3 and tokens[1].upper() == "AS":
                alias = tokens[2]
                if alias in stage_names:
                    errors.append(f"{label}:{inst.lineno}: duplicate FROM stage alias {alias!r}")
                stage_names.add(alias)

        # 3. COPY / ADD source path validation.
        if inst.keyword in ("COPY", "ADD"):
            try:
                tokens = shlex.split(inst.args)
            except ValueError as exc:
                errors.append(f"{label}:{inst.lineno}: invalid {inst.keyword} quoting: {exc}")
                continue

            from_stage: str | None = None
            positional: list[str] = []
            for tok in tokens:
                if tok.startswith("--from="):
                    from_stage = tok.split("=", 1)[1]
                elif tok.startswith("--"):
                    continue
                else:
                    positional.append(tok)

            if len(positional) < 2:
                errors.append(f"{label}:{inst.lineno}: {inst.keyword} requires source and destination")
                continue

            if from_stage is not None:
                is_valid_index = from_stage.isdigit() and int(from_stage) < inst.stage_index
                is_valid_stage = from_stage in stage_names or is_valid_index
                is_external_pinned = (":" in from_stage or "@sha256:" in from_stage) and not from_stage.endswith(":latest")
                if not (is_valid_stage or is_external_pinned):
                    errors.append(
                        f"{label}:{inst.lineno}: {inst.keyword} --from={from_stage!r} does not match an earlier stage"
                    )
            else:
                sources = positional[:-1]
                for src in sources:
                    if src.startswith(("http://", "https://")):
                        continue
                    normalized = src.lstrip("/")
                    if ".." in Path(normalized).parts:
                        errors.append(
                            f"{label}:{inst.lineno}: {inst.keyword} source escapes repo root: {src!r}"
                        )
                        continue
                    if any(ch in normalized for ch in "*?["):
                        matches = list(repo_root.glob(normalized))
                        if not matches:
                            errors.append(
                                f"{label}:{inst.lineno}: {inst.keyword} glob matches nothing in repo: {src!r}"
                            )
                    else:
                        target = (repo_root / normalized).resolve()
                        if not target.is_relative_to(repo_root.resolve()) or not target.exists():
                            errors.append(
                                f"{label}:{inst.lineno}: {inst.keyword} source does not exist in repo: {src!r}"
                            )

        # 4. apt-get layer hygiene.
        if inst.keyword == "RUN" and "apt-get install" in inst.args:
            if "--no-install-recommends" not in inst.args:
                errors.append(
                    f"{label}:{inst.lineno}: apt-get install should pass --no-install-recommends"
                )
            if "/var/lib/apt/lists/*" not in inst.args:
                errors.append(
                    f"{label}:{inst.lineno}: apt-get install should clean /var/lib/apt/lists/*"
                )

    if from_count == 0:
        errors.append(f"{label}: missing FROM instruction")
        return errors

    final_stage = from_count - 1
    final_insts = [i for i in instructions if i.stage_index == final_stage]

    # 5. Non-root USER or explicit documented rationale in final stage.
    user_insts = [i for i in final_insts if i.keyword == "USER"]
    has_rationale = any(ROOT_RATIONALE_RE.match(c) for c in stage_comments.get(final_stage, []))
    if user_insts:
        last_user = user_insts[-1].args.strip()
        user_part = last_user.split(":", 1)[0].strip()
        if user_part in ("", "root", "0") and not has_rationale:
            errors.append(
                f"{label}:{user_insts[-1].lineno}: final stage runs as root without '# root-rationale: ...'"
            )
    elif not has_rationale:
        errors.append(
            f"{label}: final stage must set a non-root USER or document '# root-rationale: ...'"
        )

    # 6. ENTRYPOINT / CMD / HEALTHCHECK validation in final stage.
    entrypoints = [i for i in final_insts if i.keyword == "ENTRYPOINT"]
    healthchecks = [i for i in final_insts if i.keyword == "HEALTHCHECK"]
    if not entrypoints and not healthchecks:
        errors.append(f"{label}: final stage must define ENTRYPOINT or HEALTHCHECK")

    for ep in entrypoints:
        if not ep.args.startswith("["):
            errors.append(f"{label}:{ep.lineno}: ENTRYPOINT should use JSON exec form ([...])")
            continue
        try:
            parsed = json.loads(ep.args)
        except json.JSONDecodeError as exc:
            errors.append(f"{label}:{ep.lineno}: invalid JSON in ENTRYPOINT: {exc}")
            continue
        if not isinstance(parsed, list) or not parsed or not all(isinstance(x, str) and x for x in parsed):
            errors.append(f"{label}:{ep.lineno}: ENTRYPOINT must be a non-empty JSON string array")
        elif parsed[0] not in ALLOWED_ENTRYPOINTS:
            errors.append(
                f"{label}:{ep.lineno}: unexpected ENTRYPOINT executable {parsed[0]!r} "
                f"(expected one of {sorted(ALLOWED_ENTRYPOINTS)})"
            )

    for cmd in (i for i in final_insts if i.keyword == "CMD"):
        if not cmd.args.startswith("["):
            errors.append(f"{label}:{cmd.lineno}: CMD should use JSON exec form ([...])")
            continue
        try:
            parsed = json.loads(cmd.args)
        except json.JSONDecodeError as exc:
            errors.append(f"{label}:{cmd.lineno}: invalid JSON in CMD: {exc}")
            continue
        if not isinstance(parsed, list) or not all(isinstance(x, str) for x in parsed):
            errors.append(f"{label}:{cmd.lineno}: CMD must be a JSON string array")

    for hc in healthchecks:
        if hc.args.upper() == "NONE":
            continue
        tokens = hc.args.split()
        cmd_idx = next((idx for idx, t in enumerate(tokens) if t.upper() == "CMD"), -1)
        if cmd_idx < 0 or cmd_idx == len(tokens) - 1:
            errors.append(f"{label}:{hc.lineno}: HEALTHCHECK must be 'NONE' or '[OPTIONS] CMD <command>'")
            continue
        for opt in tokens[:cmd_idx]:
            opt_name = opt.split("=", 1)[0]
            if opt_name not in HEALTHCHECK_OPTIONS or "=" not in opt:
                errors.append(f"{label}:{hc.lineno}: invalid HEALTHCHECK option {opt!r}")

    return errors


class DockerfileHygieneTests(unittest.TestCase):
    def test_expected_dockerfiles_exist(self) -> None:
        dockerfiles = sorted(DOCKER_DIR.glob("Dockerfile*"))
        names = {p.name for p in dockerfiles}
        self.assertIn("Dockerfile.hip", names)
        self.assertIn("Dockerfile.cuda", names)

    def test_repo_dockerfiles_pass_hygiene(self) -> None:
        dockerfiles = sorted(DOCKER_DIR.glob("Dockerfile*"))
        self.assertTrue(dockerfiles, f"No Dockerfiles found in {DOCKER_DIR}")
        for path in dockerfiles:
            with self.subTest(dockerfile=path.name):
                errors = validate_dockerfile_text(
                    path.read_text(encoding="utf-8"),
                    REPO_ROOT,
                    label=path.relative_to(REPO_ROOT).as_posix(),
                )
                self.assertEqual(errors, [], "\n".join(errors))

    def test_validator_rejects_unpinned_latest(self) -> None:
        bad = (
            "# syntax=docker/dockerfile:1\n"
            "FROM ubuntu:latest AS runtime\n"
            "USER strix\n"
            'ENTRYPOINT ["strix-serve"]\n'
        )
        errors = validate_dockerfile_text(bad, REPO_ROOT, label="bad-latest")
        self.assertTrue(any(":latest" in e for e in errors), errors)

    def test_validator_rejects_root_without_rationale(self) -> None:
        bad = (
            "# syntax=docker/dockerfile:1\n"
            "FROM ubuntu:24.04 AS runtime\n"
            'ENTRYPOINT ["strix-serve"]\n'
        )
        errors = validate_dockerfile_text(bad, REPO_ROOT, label="bad-root")
        self.assertTrue(any("non-root USER" in e for e in errors), errors)

    def test_validator_accepts_documented_root_rationale(self) -> None:
        ok = (
            "# syntax=docker/dockerfile:1\n"
            "FROM ubuntu:24.04 AS runtime\n"
            "# root-rationale: requires privileged host device setup\n"
            'ENTRYPOINT ["strix-serve"]\n'
        )
        errors = validate_dockerfile_text(ok, REPO_ROOT, label="ok-rationale")
        self.assertEqual(errors, [])

    def test_validator_rejects_hardcoded_secret(self) -> None:
        bad = (
            "# syntax=docker/dockerfile:1\n"
            "FROM ubuntu:24.04 AS runtime\n"
            "ENV HF_TOKEN=hf_abcdefghijklmnopqrstuvwxyz1234\n"
            "USER strix\n"
            'ENTRYPOINT ["strix-serve"]\n'
        )
        errors = validate_dockerfile_text(bad, REPO_ROOT, label="bad-secret")
        self.assertTrue(any("secret" in e.lower() or "HF_TOKEN" in e for e in errors), errors)

    def test_validator_rejects_missing_copy_path(self) -> None:
        bad = (
            "# syntax=docker/dockerfile:1\n"
            "FROM ubuntu:24.04 AS runtime\n"
            "COPY does/not/exist.txt /tmp/\n"
            "USER strix\n"
            'ENTRYPOINT ["strix-serve"]\n'
        )
        errors = validate_dockerfile_text(bad, REPO_ROOT, label="bad-copy")
        self.assertTrue(any("does not exist" in e for e in errors), errors)

    def test_validator_rejects_shell_form_entrypoint(self) -> None:
        bad = (
            "# syntax=docker/dockerfile:1\n"
            "FROM ubuntu:24.04 AS runtime\n"
            "USER strix\n"
            "ENTRYPOINT strix-serve\n"
        )
        errors = validate_dockerfile_text(bad, REPO_ROOT, label="bad-entrypoint")
        self.assertTrue(any("JSON exec form" in e for e in errors), errors)


if __name__ == "__main__":
    unittest.main()
