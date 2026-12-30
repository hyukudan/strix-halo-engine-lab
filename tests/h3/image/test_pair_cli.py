"""Asset-free image regime inspection and invalid-policy gates."""
import argparse
import json
import os
import subprocess


def run(binary):
    def invoke(*args, valid=True, env=None):
        p = subprocess.run([binary, "--model", "missing-test-assets", "--print-config", *args],
                           capture_output=True, text=True, env=env)
        assert (p.returncode == 0) == valid, (args, p.stdout, p.stderr)
        return json.loads(p.stdout) if valid else p.stderr

    single = invoke()
    assert single["parallel"] == "request" and single["pair_kv_fmt"] == "bf16"
    assert single["attention"] == "FAST-h3-attn-sparse-thr-v1"
    assert invoke()["vae"] == invoke("--vae-fp32-host")["vae"] == "image-vae-fp32-host-v1"
    assert invoke("--vae-fp32-gpu")["vae"] == "image-vae-fp32-gpu-products-v1"
    assert invoke("--fast-vae-fp16")["vae"] == "FAST-image-vae-fp16-v1"
    assert invoke("--decode-latent", "x", "--vae-fp32-gpu")["vae"] == "image-vae-fp32-gpu-products-v1"
    for first, second in [("--fast-vae-fp16", "--vae-fp32-gpu"), ("--vae-fp32-host", "--vae-fp32-gpu"),
                          ("--fast-vae-fp16", "--vae-fp32-host")]:
        invoke(first, second, valid=False)
        invoke(second, first, valid=False)
    pair = invoke("--world", "2", "--rank", "1", "--attn-score-2p15")
    assert pair["attention"] == single["attention"] and pair["pair_kv_fmt"] == "i8"
    help_text = subprocess.check_output([binary, "--help"], text=True)
    assert "--exact" not in help_text and "--no-fast-sparse" in help_text
    assert "unknown image option" in invoke("--exact", valid=False)
    dense = invoke("--world", "2", "--no-fast-sparse")
    assert dense["attention"] == "h3-flash-dense" and dense["pair_kv_fmt"] == "bf16"
    for tail in ("1", "20", "99", "auto"):
        error = invoke("--world", "2", "--pair-split-tail", tail, valid=False)
        assert "--pair-split-tail" in error and "--no-fast-sparse" in error
    invoke("--world", "2", "--fast-sparse", "--pair-kv-fmt", "bf16", "--pair-split-tail", "20", valid=False)
    assert invoke("--world", "2", "--pair-split-tail", "0")["pair_staging"] == "coherent"
    assert invoke("--world", "2", "--pair-split-tail", "20", "--no-fast-sparse")["pair_staging"] == "copy"
    for fmt in ("bf16", "i8", "i4"):
        assert invoke("--pair-kv-fmt", fmt, "--world", "2")["pair_kv_fmt"] == fmt
    assert pair["parallel"] == "sequence" and pair["attn_score_limit"] == "2^15-extended"
    assert pair["transport"] == "usb4gpu" and pair["transport_effective"] == "pending-pairing"
    chunk = os.environ.get("STRIX_DIST_HOST_CHUNK_BYTES")
    assert pair["host_chunk_bytes"] == int(chunk or 4194304)
    # The 1024-square tail is 128 K rows and 128 V rows. The smallest
    # eligible split is 64 rows. start_pipeline needs bytes > chunk.
    clean = os.environ.copy()
    clean.pop("STRIX_DIST_HOST_CHUNK_BYTES", None)
    split = invoke("--world", "2", "--no-fast-sparse", "--pair-staging", "copy", "--pair-split-tail", "auto", env=clean)
    assert split["pair_staging"] == "copy"
    threshold = split["host_chunk_bytes"]
    assert threshold < 64 * 2 * 7168 * 2 < 128 * 2 * 7168 * 2 <= 4194304
    for value in (0, 65536, 4194304, 16777216):
        explicit = dict(clean, STRIX_DIST_HOST_CHUNK_BYTES=str(value))
        assert invoke("--world", "2", env=explicit)["host_chunk_bytes"] == value
    for value in ("1", "65537", "16777280", "1M"):
        invoke("--world", "2", env=dict(clean, STRIX_DIST_HOST_CHUNK_BYTES=value), valid=False)
    assert pair["pair_staging"] == "coherent"
    stage = invoke("--world", "2", "--pair-staging", "coherent", "--pair-crc", "inline")
    assert stage["pair_staging"] == "coherent" and stage["pair_crc_requested"] == "inline"
    assert stage["host_chunk_bytes"] == int(chunk or 4194304)
    invoke("--world", "2", "--no-fast-sparse", "--pair-staging", "coherent", "--pair-split-tail", "20", valid=False)
    invoke("--pair-staging", "coherent", valid=False)
    invoke("--world", "2", "--pair-staging", "unknown", valid=False)
    invoke("--world", "2", "--pair-crc", "off", valid=False)
    assert pair["vae_parallel"] and pair["pair_fc1"] == "fused"
    assert invoke("--world", "2", "--pair-fc1", "plain")["pair_fc1"] == "plain"
    assert invoke("--world", "2", "--pair-fc1", "fused")["pair_fc1"] == "fused"
    assert invoke("--dist", "--pair-fc1", "fused")["pair_fc1"] == "fused"
    invoke("--world", "2", "--pair-fc1", "unknown", valid=False)
    assert invoke("--world", "2", "--fast-sparse")["attention"] == "FAST-h3-attn-sparse-thr-v1"
    assert invoke("--world", "2", "--transport", "usb4auto")["transport"] == "usb4auto"
    assert invoke("--world", "2", "--transport", "usb4-host")["transport"] == "usb4-host"
    batch = invoke("--world", "2", "--rank", "1", "--requests", "5")
    assert batch["pair_kv_fmt"] == "bf16"
    assert batch["parallel"] == "request" and batch["local_requests"] == 2 and batch["transport"] == "none"
    assert invoke("--world", "2", "--rank", "1", "--parallel", "request")["local_requests"] == 0
    assert not invoke("--lazy-prepare")["eager_prepare"]
    assert not invoke("--world", "2", "--vae-parallel", "off")["vae_parallel"]
    assert not invoke("--world", "2", "--latent-only")["vae_parallel"]
    for args in [("--parallel", "cfg"), ("--parallel", "sequence"), ("--requests", "0"),
                 ("--requests", "4097"), ("--seed", "4294967295", "--requests", "2"),
                 ("--world", "3"), ("--rank", "1"),
                 ("--world", "2", "--requests", "2", "--dist"), ("--transport", "private"),
                 ("--vae-parallel", "on"), ("--requests", "2", "--decode-latent", "x")]:
        invoke(*args, valid=False)
    print("pair CLI policy gates passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True)
    run(parser.parse_args().binary)
