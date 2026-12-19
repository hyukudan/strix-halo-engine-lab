"""Real native-tier regression. Pass SEQS.tsv REPLICA MODEL and storage/draft options.

Use an idle GPU. The fixture needs chat 0 with at least 128 prompt IDs.
Use --check REQUEST.jsonl to validate an existing single-request receipt.
"""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def check(receipt):
    events = [json.loads(line) for line in receipt.read_text().splitlines() if line.strip()]

    def one(name):
        matches = [event for event in events if event["event"] == name]
        if len(matches) != 1:
            raise RuntimeError(f"expected one {name}, got {len(matches)}")
        return matches[0]

    # The worker can exit successfully after a poisoned layer gate.
    if one("request_end")["rc"] or any(e["event"] == "error" for e in events):
        raise RuntimeError("sampled request failed")
    if abs(one("request_start")["sampling_policy"]["temperature"] - 0.6) > 1e-6:
        raise RuntimeError("unexpected sampling temperature")
    summary = one("spec_summary")
    if summary["drafted"] <= 0 or summary["committed"] != 127 or len(one("chat_ids")["tokens"]) != 128:
        raise RuntimeError("incomplete sampled verification")
    print(json.dumps(summary))


def run(sequences, *command):
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        receipt = root / "request.jsonl"
        queue = root / "queue"
        queue.mkdir()
        phase = ["--phases", "schats0", "--chat-steps", "127", "--chats", "0",
                 "--seqs-file", sequences, "--chat-prompt", "128"]
        request = ["--temperature", "0.6", "--seed", "42", *phase, "--json", str(receipt)]
        (queue / "test.req").write_text("\n".join(request), encoding="utf-8")
        subprocess.run([*command, "--slots", "1", "--max-rows", "4", *phase,
                        "--chat-ids", "--serve", directory, "--prompt-rows", "1024",
                        "--serve-max", "1", "--serve-idle", "15", "--warmup-graphs", "none"],
                       env=dict(os.environ, STRIX_DS41_SAMPLED_DSPARK="1"), check=True, timeout=300)
        check(receipt)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--check":
        check(Path(sys.argv[2]))
    elif len(sys.argv) >= 4:
        run(*sys.argv[1:])
    else:
        sys.exit(__doc__)
