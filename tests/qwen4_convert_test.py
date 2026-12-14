#!/usr/bin/env python3
"""tools/qwen4/convert.py + hf_tokenizer.py on a synthetic release: every engine tensor is the named release tensor in
the engine's order (tiled GDN value heads, split HC down/inject, gate|up experts, q|k indexer, [embedding | hidden]
MTP fusion, +1 norm gains, numeric PLE shard order), the packs agree, the tokenizer merge rule, and the refusals."""
import base64
import hashlib
import json
import os
import struct
import sys
import tempfile
from pathlib import Path

try:
    import numpy as np
except ImportError:  # the converter needs numpy; CTest reads 77 as skipped
    print("SKIP qwen4 convert tests: numpy is not installed")
    sys.exit(77)

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "tools", "qwen4"))
import convert as cv  # noqa: E402
import hf_tokenizer as ht  # noqa: E402
sys.path.insert(0, os.path.join(ROOT, "tools", "weight"))
import ggml_ref_quant as gq_quant  # noqa: E402

base = cv.base
LM = cv.LM


def read_gguf(path):
    """metadata dict and tensors name -> (ggml type, torch-order shape, raw bytes)."""
    data = open(path, "rb").read()
    pos = [0]

    def take(fmt):
        v = struct.unpack_from("<" + fmt, data, pos[0])
        pos[0] += struct.calcsize("<" + fmt)
        return v[0] if len(v) == 1 else v

    def s():
        n = take("Q")
        v = data[pos[0]:pos[0] + n].decode("utf-8")
        pos[0] += n
        return v

    scal = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

    def val(t):
        if t == 8:
            return s()
        if t == 9:
            et, n = take("I"), take("Q")
            return [val(et) for _ in range(n)]
        return take(scal[t])
    assert data[:4] == b"GGUF"
    pos[0] = 4
    _, nt, nkv = take("I"), take("Q"), take("Q")
    meta = {}
    for _ in range(nkv):
        k = s()
        meta[k] = val(take("I"))
    infos = []
    for _ in range(nt):
        name = s()
        nd = take("I")
        ne = [take("Q") for _ in range(nd)]
        infos.append((name, take("I"), tuple(reversed(ne)), take("Q")))
    start = (pos[0] + 31) // 32 * 32
    tensors = {}
    for name, ty, shape, off in infos:
        n = cv.nbytes(shape, ty)
        tensors[name] = (ty, shape, data[start + off:start + off + n])
    return meta, tensors


def f32_of(t):
    ty, shape, raw = t
    if ty == cv.GGML_F32:
        return np.frombuffer(raw, np.float32).reshape(shape)
    if ty == cv.GGML_BF16:
        return base.as_f32(np.frombuffer(raw, np.uint16).reshape(shape))
    q = np.frombuffer(raw, np.uint8).reshape(-1, 34)
    d = q[:, :2].copy().view(np.float16).astype(np.float32)
    return (q[:, 2:].view(np.int8).astype(np.float32) * d).reshape(shape)


def test_gdn_planes4(tmp):
    hf = os.path.join(tmp, "hf_planes4")
    cv.synthetic_hf(hf)
    native = os.path.join(tmp, "native.gguf")
    packed = os.path.join(tmp, "planes4.gguf")
    cv.convert(hf, native, "q8_0")
    selected = ("blk.0.attn_qkv.weight", "blk.2.ssm_out.weight")
    receipt = cv.convert(hf, packed, "q8_0", reuse=native, q8_gdn_planes4=selected)
    check(tuple(receipt["main"]["q8_0_planes4"]) == selected, "explicit planes4 selection in receipt")
    meta_native, tensors_native = read_gguf(native)
    meta_packed, tensors_packed = read_gguf(packed)
    check(meta_native == meta_packed and tensors_native.keys() == tensors_packed.keys(), "planes4 header census")
    for name, old in tensors_native.items():
        new = tensors_packed[name]
        if name not in selected:
            check(old == new, name + " remains byte-identical")
            continue
        _, (rows, width), raw = old
        blocks = width // 32
        rebuilt = bytearray()
        offset = 0
        for first in range(0, rows, 4):
            active = min(4, rows - first)
            scales = offset + active * blocks * 32
            for row in range(active):
                for block in range(blocks):
                    index = block * active + row
                    rebuilt += new[2][scales + index * 2:scales + index * 2 + 2]
                    code = offset + index * 32
                    rebuilt += new[2][code:code + 32]
            offset += active * blocks * 34
        check(new[0] == cv.q8_planes4.GGUF_TYPE and bytes(rebuilt) == raw, name + " preserves scale and code bytes")

    restored = os.path.join(tmp, "restored.gguf")
    restored_receipt = cv.convert(hf, restored, "q8_0", reuse=packed)
    check(read_gguf(restored) == (meta_native, tensors_native), "packed reuse restores the native pack byte-for-byte")
    check(restored_receipt["main"]["reused_tensors"] == len(tensors_native), "packed planes4 tensors reused")
    mixed = os.path.join(tmp, "mixed.gguf")
    mixed_selection = (selected[0], "blk.2.attn_gate.weight")
    cv.convert(hf, mixed, "q8_0", reuse=packed, q8_gdn_planes4=mixed_selection)
    _, tensors_mixed = read_gguf(mixed)
    check(tensors_mixed[selected[0]] == tensors_packed[selected[0]], "retained layout preserves packed bytes")
    check(tensors_mixed[selected[1]] == tensors_native[selected[1]], "omitted matrix restores the native layout")
    check(tensors_mixed[mixed_selection[1]][0] == cv.q8_planes4.GGUF_TYPE, "new matrix selects the packed layout")

    # Partitions are deliberately unrelated to blocks, rows and tiles.
    raw = bytes(i % 251 for i in range(7 * 3 * 34))
    reference = b"".join(cv.q8_planes4.pack_chunks([raw], 96))
    for split in (1, 33, 71, 409, 612):
        assert b"".join(cv.q8_planes4.pack_chunks((raw[i:i+split] for i in range(0, len(raw), split)), 96)) == reference
        assert b"".join(cv.q8_planes4.unpack_chunks(
            (reference[i:i+split] for i in range(0, len(reference), split)), 96)) == raw
    for name in ("blk.3.attn_output.weight", "blk.4.attn_qkv.weight", "output.weight"):
        try:
            cv.convert(hf, packed, "q8_0", plan_only=True, q8_gdn_planes4=(name,))
        except cv.Refused:
            pass
        else:
            raise AssertionError("planes4 admitted " + name)


def test_ple_q8_weight_projections(tmp):
    hf = os.path.join(tmp, "hf_ple_proj")
    tc = cv.synthetic_hf(hf)
    reference, candidate, receipt = (os.path.join(tmp, name) for name in ("ple_bf16.gguf", "ple_q8.gguf", "ple.json"))
    cv.convert(hf, reference, "q4_k")
    check(cv.main([hf, candidate, "--pack", "q4_k", "--ple-proj-q8", "--take-from", reference,
                   "--take", "^blk\\.", "--reuse", reference, "--receipt", receipt]) == 0, "PLE Q8 converter CLI")
    ref_meta, ref_tensors = read_gguf(reference)
    meta, tensors = read_gguf(candidate)
    projection_label = "turbo:qwen4-ple-proj-q8-v1"
    check(meta.pop("qwen4exp.ple.projection_pack") == projection_label and meta == ref_meta, "PLE pack identity")
    with open(receipt, encoding="utf-8") as f:
        check(json.load(f)["main"]["ple_projection_pack"] == projection_label, "PLE projection pack receipt")

    layer = cv.ple_layer(tc)
    st = base.SafeTensors(hf)
    for role in ("key", "value"):
        name = f"blk.{layer}.ple_{role}.weight"
        old_type, old_shape, _ = ref_tensors.pop(name)
        ty, shape, raw = tensors.pop(name)
        check(old_type == cv.GGML_BF16 and ty == cv.GGML_Q8_0 and shape == old_shape, f"{role} projection type")
        source = f"{LM}layers.{layer}.ple.{role}_proj.weight"
        block_values = base.as_f32(st.read(source, 0, 3)).reshape(-1, 32)
        blocks = np.frombuffer(raw, np.uint8).reshape(shape[0], shape[1] // 32, 34)[:3].reshape(-1, 34)
        expected = []
        for index, values in enumerate(block_values):
            scale = np.max(np.abs(values)) / np.float32(127)
            normalized = values * (np.float32(1) / scale) if scale else np.zeros_like(values)
            codes = np.copysign(np.floor(np.abs(normalized) + np.float32(0.5)), normalized).astype(np.int8)
            expected.append(codes.astype(np.float32) * np.float32(np.float16(scale)))
            check(blocks[index].tobytes() == struct.pack("<e", scale) + codes.tobytes(),
                  f"{role} Q8_0 block bytes")
        decoded = f32_of((ty, (3, shape[1]), blocks.tobytes())).reshape(-1, 32)
        check(np.array_equal(decoded, expected), f"{role} Q8_0 round trip")
    check(tensors == ref_tensors, "only the PLE projection tensors changed")
    check(cv.main([hf, candidate, "--pack", "bf16", "--ple-proj-q8", "--plan-only"]) == 2,
          "BF16 reference refuses the lossy projection pack")


def check(ok, what):
    if not ok:
        raise AssertionError(what)


def test_layout(tmp):
    hf = os.path.join(tmp, "hf")
    tc = cv.synthetic_hf(hf)
    st = base.SafeTensors(hf)
    R = lambda n: base.as_f32(st.read(n))  # noqa: E731
    out, mtp = os.path.join(tmp, "m.gguf"), os.path.join(tmp, "mtp.gguf")
    rec = cv.convert(hf, out, "bf16", mtp, os.path.join(tmp, "r.json"))
    meta, T = read_gguf(out)
    G = lambda n: f32_of(T[n])  # noqa: E731
    check(meta["general.architecture"] == "qwen4exp" and meta["qwen4exp.block_count"] == 4, "main header")
    check(meta["qwen4exp.attention.recurrent_layers"] == [True, True, True, False], "recurrent layers")
    check(meta["tokenizer.ggml.pre"] == "qwen4", "pre name")
    check(meta["qwen4exp.ple.layers"] == [1] and meta["qwen4exp.ple.layer_multipliers"] == [3, 5, 7], "ple meta")
    tt = meta["tokenizer.ggml.token_type"]
    n_base = 296
    check(tt[n_base:n_base + 4] == [3, 3, 3, 4] and tt[n_base + 4] == 5, "special types (fim user-defined)")
    # GDN tiled value heads
    perm, vrows = cv.tiled(tc)
    check(list(perm) == [0, 2, 1, 3], "tiled perm 4 v heads / 2 k heads")
    g = LM + "layers.0.linear_attn."
    qkv = R(g + "in_proj_qkv.weight")
    check(np.array_equal(G("blk.0.attn_qkv.weight")[:64], qkv[:64]), "q,k rows unchanged")
    check(np.array_equal(G("blk.0.attn_qkv.weight")[64:], qkv[64:][vrows]), "v rows tiled")
    check(np.array_equal(G("blk.0.attn_qkv.weight")[64 + 16:64 + 32], qkv[64 + 32:64 + 48]), "v head 1 = release 2")
    check(np.array_equal(G("blk.0.attn_gate.weight"), R(g + "in_proj_z.weight")[vrows]), "z tiled")
    check(np.array_equal(G("blk.0.ssm_beta.weight"), R(g + "in_proj_b.weight")[perm]), "beta tiled")
    check(np.array_equal(G("blk.0.ssm_alpha.weight"), R(g + "in_proj_a.weight")[perm]), "alpha tiled")
    check(np.array_equal(G("blk.0.ssm_out.weight"), R(g + "out_proj.weight")[:, vrows]), "out columns tiled")
    check(np.array_equal(G("blk.0.ssm_conv1d.weight")[64:], R(g + "conv1d.weight")[64:, 0][vrows]), "conv tiled")
    check(np.array_equal(G("blk.0.ssm_a"), (-np.exp(R(g + "A_log").astype(np.float64))).astype(np.float32)[perm]),
          "ssm_a = -exp(A_log) tiled")
    check(np.array_equal(G("blk.0.ssm_dt.bias"), R(g + "dt_bias")[perm]), "dt tiled")
    check(np.array_equal(G("blk.0.ssm_norm.weight"), R(g + "norm.weight")), "gated norm gain as stored")
    # HC split + norms
    hcp = LM + "layers.2.mlp_hyper_connection."
    check(np.array_equal(G("blk.2.hc_ffn_down.weight"), R(hcp + "input_mix_weight_down.weight")), "hc down")
    check(np.array_equal(G("blk.2.hc_ffn_inject.weight"), R(hcp + "block_inject_weight.weight")), "hc inject")
    check(np.array_equal(G("blk.2.hc_ffn_norm.weight"), R(hcp + "hc_norm.weight") + 1), "hc norm +1")
    check("output_hc_inject.weight" not in T and "output_hc_down.weight" in T, "output mix has no inject")
    # MoE
    gu = R(LM + "layers.3.mlp.experts.gate_up_proj")
    check(np.array_equal(G("blk.3.ffn_gate_exps.weight"), gu[:, :32]), "expert gate = first half")
    check(np.array_equal(G("blk.3.ffn_up_exps.weight"), gu[:, 32:]), "expert up = second half")
    check(G("blk.3.ffn_gate_inp_shexp.weight").shape == (tc["hidden_size"],), "shared gate is a vector")
    # attention + indexer
    a = LM + "layers.3.self_attn."
    qk = R(a + "indexer.index_qk_proj.weight")
    check(np.array_equal(G("blk.3.indexer.q_proj.weight"), qk[:64]) and
          np.array_equal(G("blk.3.indexer.k_proj.weight"), qk[64:]), "indexer q|k")
    check(T["blk.3.indexer.q_proj.weight"][0] == cv.GGML_BF16, "indexer stays BF16")
    check(np.array_equal(G("blk.3.attn_q_norm.weight"), R(a + "q_norm.weight") + 1), "q norm +1")
    check("blk.0.attn_q.weight" not in T and "blk.3.attn_qkv.weight" not in T, "layer kinds")
    # PLE: numeric shard order (shard_10 after shard_9, not after shard_1)
    shards = [R(LM + "layers.1.ple.ple_embedding.ngram_embedding.shard_%d.weight" % i) for i in range(12)]
    check(np.array_equal(G("per_layer_token_embd.weight"), np.concatenate(shards)), "PLE shards in numeric order")
    check(np.array_equal(G("blk.1.ple_norm_conv.weight"), R(LM + "layers.1.ple.norm_conv.weight") + 1), "ple +1")
    check("blk.0.ple_key.weight" not in T and "blk.1.ple_key.weight" in T, "PLE on the layer before ple_layer_ids")
    # MTP file
    mm, M = read_gguf(mtp)
    check(mm["qwen4exp.block_count"] == 5 and mm["qwen4exp.nextn_predict_layers"] == 1, "mtp header")
    eh = f32_of(M["blk.4.nextn.eh_proj.weight"])
    hs = tc["hidden_size"]
    check(np.array_equal(eh[:, :hs], R("mtp.fc_embedding.weight")) and np.array_equal(eh[:, hs:], R("mtp.fc_hidden.weight")),
          "eh_proj = [embedding | hidden]")
    check(np.array_equal(f32_of(M["blk.4.nextn.hnorm.weight"]), R("mtp.pre_fc_norm_hidden.weight") + 1), "hnorm +1")
    check(all(n.startswith("blk.4.") for n in M) and len(M) == 32, "mtp sidecar: the closed 32-tensor census, no copies")
    check(mm["qwen4exp.nextn_shared_target_tensors"] is True and mm["qwen4exp.attention.indexer.head_count"] == 2 and
          mm["qwen4exp.attention.indexer.key_length"] == 32 and mm["qwen4exp.attention.indexer.top_k"] == 64,
          "mtp sidecar header: shared target tensors + the binding's indexer keys")
    check("qwen4exp.nextn_shared_target_tensors" not in meta, "main file declares no sidecar sharing")
    only = os.path.join(tmp, "mtp-only.gguf")
    reco = cv.convert(hf, os.path.join(tmp, "unused.gguf"), "bf16", only, mtp_only=True)
    check("main" not in reco and not os.path.exists(os.path.join(tmp, "unused.gguf")) and
          open(only, "rb").read() == open(mtp, "rb").read(), "--mtp-only writes the same sidecar bytes alone")
    check(rec["skipped_vision"] == 1 and rec["skipped_mtp"] == 0, "receipt skips")
    # Q8_0 pack: same layout, matrices quantized with the shared reference quantizer, gains identical
    out8 = os.path.join(tmp, "m8.gguf")
    cv.convert(hf, out8, "q8_0")
    _, T8 = read_gguf(out8)
    check(set(T8) == set(T), "packs hold the same tensors")
    check(T8["blk.0.attn_qkv.weight"][2] == base.quant_q8_0(G("blk.0.attn_qkv.weight")), "q8_0 = reference quant")
    check(T8["blk.0.ssm_a"][2] == T["blk.0.ssm_a"][2], "gains unchanged by the pack")
    check(T["per_layer_token_embd.weight"][0] == cv.GGML_BF16 and T8["per_layer_token_embd.weight"][0] == cv.GGML_IQ4_NL,
          "PLE table: BF16 in the reference file, IQ4_NL (family product rule) in the Strix packs")
    err = np.abs(f32_of(T8["blk.3.ffn_down_exps.weight"]) - G("blk.3.ffn_down_exps.weight")).max()
    check(err < 0.01, "q8_0 dequant close (%g)" % err)
    # Q4_K product pack: routed gate/up Q4_K, down Q5_1, everything else as the q8_0 pack
    out4 = os.path.join(tmp, "m4.gguf")
    cv.convert(hf, out4, "q4_k")
    _, T4 = read_gguf(out4)
    check(T4["blk.0.ffn_gate_exps.weight"][0] == cv.GGML_Q4_K and T4["blk.0.ffn_up_exps.weight"][0] == cv.GGML_Q4_K
          and T4["blk.0.ffn_down_exps.weight"][0] == cv.GGML_Q5_1, "product expert types")
    check(all(T4[n] == T8[n] for n in T8 if "_exps" not in n), "non-expert tensors equal the q8_0 pack")
    gq = gq_quant.dequant_q4_k(T4["blk.0.ffn_gate_exps.weight"][2], 4 * 32, tc["hidden_size"]).reshape(4, 32, -1)
    err4 = np.abs(gq - G("blk.0.ffn_gate_exps.weight")).max()
    check(err4 < 0.06, "q4_k dequant close (%g)" % err4)
    # --ple-type: the PLE table in another gather type, everything else byte-equal to the default (IQ4_NL) q4_k pack
    table = np.concatenate(shards).astype(np.float32)
    def deq_q8_0(raw, rows, k):
        b = np.frombuffer(raw, np.uint8).reshape(-1, 34)
        return (b[:, 2:].view(np.int8).astype(np.float32) * b[:, :2].copy().view(np.float16).astype(np.float32)).reshape(rows, k)
    for name, gt, deq in (("q5_1", cv.GGML_Q5_1, gq_quant.dequant_q5_1), ("q8_0", cv.GGML_Q8_0, deq_q8_0),
                          ("iq4_nl", cv.GGML_IQ4_NL, gq_quant.dequant_iq4_nl)):
        outp = os.path.join(tmp, "m4-%s.gguf" % name)
        recp = cv.convert(hf, outp, "q4_k", ple_type=name)
        _, TP = read_gguf(outp)
        pt = TP["per_layer_token_embd.weight"]
        check(pt[0] == gt and recp["ple_type"] == name, "ple type %s stored" % name)
        check(all(TP[n] == T4[n] for n in T4 if n != "per_layer_token_embd.weight"), "only the PLE table changes (%s)" % name)
        y = deq(pt[2], table.shape[0], table.shape[1])
        rel = np.sqrt(((y - table) ** 2).mean()) / np.sqrt((table ** 2).mean())
        check(rel < 0.12, "ple %s relative rms error %g" % (name, rel))
        if name == "q8_0":
            check(rel < 0.01, "ple q8_0 relative rms error %g" % rel)
            try:
                import torch  # noqa: F401  (ref_forward needs it)
            except ImportError:
                print("SKIP reference PackPle Q8_0 rows: torch is not installed")
            else:
                import ref_forward
                pp = ref_forward.PackPle(outp)
                check(pp.type == "Q8_0" and all(np.array_equal(pp.row(r).numpy(), y[r]) for r in (0, 1, table.shape[0] - 1)),
                      "reference PackPle reads the Q8_0 rows the pack stores")
        if name == "iq4_nl":
            check(all(TP[n] == T4[n] for n in T4), "explicit iq4_nl = the q4_k default")
        # --repack-ple: the BF16-PLE q4_k pack re-stored gives the converter's bytes, without the release
        outb = os.path.join(tmp, "m4-bf16ple.gguf")
        if not os.path.exists(outb):
            cv.convert(hf, outb, "q4_k", ple_type="bf16")
        outk = os.path.join(tmp, "m4-%s-repack.gguf" % name)
        reck = cv.repack_ple(outb, outk, name)
        check(reck["bytes"] == recp["main"]["bytes"] and open(outk, "rb").read() == open(outp, "rb").read(),
              "--repack-ple gives the converter's bytes (%s)" % name)
        want = open(outp, "rb").read()
        check(reck["sha256"] == hashlib.sha256(want).hexdigest(), "--repack-ple receipt hash is the file's (%s)" % name)
        check(reck["ple_rows"] == table.shape[0] and reck["ple_width"] == table.shape[1] and
              reck["ple_bytes"] == len(pt[2]) and reck["ple_from"] == "BF16", "--repack-ple receipt table facts (%s)" % name)
        # --ple-source: the default pack (IQ4_NL table), the Q5_1 pack and the Q8_0 pack are re-stored from the BF16
        # table of another file of the checkpoint (the bf16 reference file, or the BF16-PLE pack): the converter's bytes
        for src_name, src_pack in (("default", out4), ("q5_1", os.path.join(tmp, "m4-q5_1.gguf"))):
            for bf16_file in (out, outb):
                outs = os.path.join(tmp, "m4-%s-graft.gguf" % name)
                recs = cv.repack_ple(src_pack, outs, name, ple_source=bf16_file, stats=True)
                check(open(outs, "rb").read() == want, "--repack-ple --ple-source gives the converter's bytes "
                      "(%s from the %s pack)" % (name, src_name))
                check(recs["ple_source_check"]["windows"] >= 1 and recs["ple_source_check"]["rows"] >= 1 and
                      recs["ple_from"] == ("IQ4_NL" if src_name == "default" else "Q5_1"), "source check ran (%s)" % name)
                te = recs["table_error"]
                check(abs(te["relative_rms"] - rel) < 1e-6 * max(rel, 1e-3) and te["elements"] == table.size and
                      abs(te["max_abs"] - float(np.abs(y - table).max())) < 1e-6,
                      "--ple-stats reports the table error (%s: %g vs %g)" % (name, te["relative_rms"], rel))
                check(len(te["heads"]) == 4 and [h["first_row"] for h in te["heads"]] == [0, 11, 22, 33] and
                      all(abs(h["relative_rms"] - np.sqrt(((y[a:b] - table[a:b]) ** 2).sum() / (table[a:b] ** 2).sum())) < 1e-6
                          for h, (a, b) in zip(te["heads"], ((0, 11), (11, 22), (22, 33), (33, table.shape[0])))),
                      "--ple-stats per-head error (%s)" % name)
        # worker threads change no byte
        jobs = cv.JOBS
        cv.JOBS = 3
        try:
            outj = os.path.join(tmp, "m4-%s-jobs.gguf" % name)
            recj = cv.repack_ple(out4, outj, name, ple_source=out)
            check(open(outj, "rb").read() == want and recj["jobs"] == 3, "--repack-ple --jobs 3 gives the same bytes (%s)" % name)
        finally:
            cv.JOBS = jobs
        # --reuse: the same file when every other tensor is copied from the default pack
        outr = os.path.join(tmp, "m4-%s-reuse.gguf" % name)
        recr = cv.convert(hf, outr, "q4_k", ple_type=name, reuse=out4)
        check(recr["main"]["reused_tensors"] == len(T4) - (0 if name == "iq4_nl" else 1) and
              open(outr, "rb").read() == open(outp, "rb").read(), "--reuse gives the same bytes (%s)" % name)
    # --repack-ple to BF16 from the reference table: the BF16-PLE pack, and its error report is zero
    outbb = os.path.join(tmp, "m4-bf16-graft.gguf")
    recb = cv.repack_ple(out4, outbb, "bf16", ple_source=out, stats=True)
    check(open(outbb, "rb").read() == open(outb, "rb").read() and recb["table_error"]["relative_rms"] == 0.0 and
          recb["table_error"]["max_abs"] == 0.0, "--repack-ple --ple-type bf16 restores the BF16 table")
    # refusals: a pack without a BF16 table needs --ple-source; a source of another checkpoint or type is refused
    def refused(what, needle, *a, **k):
        try:
            cv.repack_ple(*a, **k)
        except cv.Refused as e:
            check(needle in str(e), "%s refusal names the cause: %s" % (what, e))
        else:
            raise AssertionError("--repack-ple must refuse " + what)
    bad = os.path.join(tmp, "m4-bad.gguf")
    refused("a quantized table without a source", "--ple-source", out4, bad, "q8_0")
    refused("a quantized table as the source", "needs one BF16", out4, bad, "q8_0", ple_source=out4)
    refused("OUT as the source", "one file", out4, bad, "q8_0", ple_source=bad)
    other = os.path.join(tmp, "m4-other-bf16.gguf")
    blob = bytearray(open(out, "rb").read())
    at = cv._gguf_layout(out)
    rel_at = [i for i in at[3] if i[0] == "per_layer_token_embd.weight"][0][3]
    blob[at[4] + rel_at + 1] ^= 0x40  # one BF16 value of row 0: another table
    open(other, "wb").write(bytes(blob))
    refused("another checkpoint's table", "are not the IQ4_NL table", out4, bad, "q8_0", ple_source=other)
    recu = cv.repack_ple(out4, bad, "q8_0", ple_source=other, check_source=False)
    check(recu["ple_source_check"] is None and open(bad, "rb").read() != open(os.path.join(tmp, "m4-q8_0.gguf"), "rb").read(),
          "--no-ple-source-check writes the unverified table and says so")
    short = os.path.join(tmp, "m4-short-bf16.gguf")
    open(short, "wb").write(open(out, "rb").read()[:at[4] + rel_at + 64])
    refused("a truncated source", "truncated", out4, bad, "q8_0", ple_source=short, check_source=False)
    # the command line: PACK OUT with --ple-source, --ple-stats, --jobs and a receipt
    cli_out, cli_rec = os.path.join(tmp, "m4-cli.gguf"), os.path.join(tmp, "m4-cli.json")
    jobs = cv.JOBS
    try:
        rc = cv.main(["--repack-ple", out4, cli_out, "--ple-type", "q8_0", "--ple-source", out, "--ple-stats", "--jobs", "2",
                      "--receipt", cli_rec])
    finally:
        cv.JOBS = jobs
        gq_quant.set_threads(jobs)
    cli = json.load(open(cli_rec))
    check(rc == 0 and open(cli_out, "rb").read() == open(os.path.join(tmp, "m4-q8_0.gguf"), "rb").read() and
          cli["ple_type"] == "q8_0" and cli["table_error"]["relative_rms"] < 0.01 and cli["jobs"] == 2,
          "--repack-ple command line with --ple-source")
    check(cv.main(["--ple-stats", hf, os.path.join(tmp, "x.gguf")]) == 2, "--ple-stats without --repack-ple is refused")
    # --dense-bf16: only the per-token dense matrices change type (Q8_0 -> BF16, release values); embedding / head
    # stay Q8_0 and every other tensor is byte-equal to the default q4_k pack
    outd = os.path.join(tmp, "m4-dense-bf16.gguf")
    recd = cv.convert(hf, outd, "q4_k", dense_bf16=True)
    _, TD = read_gguf(outd)
    dense = [n for n in TD if cv.DENSE_BF16_RE.match(n)]
    check(recd["dense_bf16"] and len(dense) >= 10 and all(TD[n][0] == cv.GGML_BF16 and T4[n][0] == cv.GGML_Q8_0
          for n in dense), "dense matrices stored BF16 (%d)" % len(dense))
    check(any(n.endswith("hc_attn_down.weight") for n in dense) and any(n.endswith("ffn_down_shexp.weight") for n in dense)
          and any(n.endswith("ssm_out.weight") for n in dense), "dense set covers hyper-connection, shexp and GDN out")
    check(TD["token_embd.weight"] == T4["token_embd.weight"] and TD["output.weight"] == T4["output.weight"],
          "embedding and head keep Q8_0")
    check(all(TD[n] == T4[n] for n in T4 if n not in dense), "only the dense matrices change")
    try:
        cv.convert(hf, os.path.join(tmp, "x.gguf"), "q4_k", plan_only=True, dense_bf16=True,
                   take=([out4], r"attn_q\.weight$"))
        raise AssertionError("--take-from of a dense matrix accepted with --dense-bf16")
    except cv.Refused as e:
        check("--dense-bf16 matrix" in str(e), "dense take refusal: %s" % e)
    try:
        cv.convert(hf, os.path.join(tmp, "x.gguf"), "bf16", plan_only=True, ple_type="iq4_nl")
        raise AssertionError("lossy PLE accepted for the bf16 reference")
    except cv.Refused as e:
        check("keeps the BF16 PLE table" in str(e), "lossy PLE refusal: %s" % e)


def test_refusals(tmp):
    hf = os.path.join(tmp, "hf")
    cv.synthetic_hf(hf)
    st_files = sorted(f for f in os.listdir(hf) if f.endswith(".safetensors"))
    # a stray release tensor (not vision, not mapped) is refused
    extra = os.path.join(hf, "model-extra.safetensors")
    cv._write_st(extra, {LM + "layers.0.unknown.weight": np.zeros((2, 2), np.uint16)})
    try:
        cv.convert(hf, os.path.join(tmp, "x.gguf"), "bf16", plan_only=True)
        raise AssertionError("stray tensor accepted")
    except cv.Refused as e:
        check("no engine tensor" in str(e), "stray refusal message")
    os.remove(extra)
    # a release whose layer kinds differ from the config is refused (a GDN tensor is missing on an attention layer)
    cfg = json.load(open(os.path.join(hf, "config.json")))
    cfg["text_config"]["full_attention_interval"] = 2
    cfg["text_config"]["layer_types"] = ["linear_attention", "full_attention"] * 2
    json.dump(cfg, open(os.path.join(hf, "config.json"), "w"))
    try:
        cv.convert(hf, os.path.join(tmp, "x.gguf"), "bf16", plan_only=True)
        raise AssertionError("missing tensor accepted")
    except cv.Refused as e:
        check("release tensor missing: " + LM + "layers.1.self_attn." in str(e), "missing refusal: %s" % e)
    check(len(st_files) == 2, "synthetic shards")


def test_tokenizer_merge_rule(tmp):
    d = os.path.join(tmp, "tok")
    os.makedirs(d)
    toks = [bytes([b]) for b in range(256)] + [b"ab", b"xyz", b"xy", b"pqr", b"abab"]
    with open(os.path.join(d, "tiktoken.model"), "w") as f:
        for r, t in enumerate(toks):
            f.write("%s %d\n" % (base64.b64encode(t).decode(), r))
    json.dump({"text_config": {"vocab_size": len(toks) + ht.RESERVED_SPECIALS}}, open(os.path.join(d, "config.json"), "w"))
    json.dump({"added_tokens_decoder": {}, "eos_token": None}, open(os.path.join(d, "tokenizer_config.json"), "w"))
    t = ht.build(d)
    bu = ht.byte_unicode()
    m = lambda a, b: "".join(bu[x] for x in a) + " " + "".join(bu[x] for x in b)  # noqa: E731
    # ab: one merge; xyz: no lower-rank pair -> last step of full-vocabulary encoding (xy ranks above xyz);
    # xy: one merge; pqr: no merge at all; abab: ab + ab
    check(t["merges"] == [m(b"a", b"b"), m(b"xy", b"z"), m(b"x", b"y"), m(b"ab", b"ab")], "merge rule %r" % t["merges"])
    check(t["tokens"][len(toks)] == "[PAD%d]" % len(toks) and t["token_type"][len(toks)] == 5, "reserved slots")


def test_ref_quantizers(tmp):
    rng = np.random.default_rng(3)
    x = rng.standard_normal((8, 512)).astype(np.float32)
    x[1] = 0.0  # flat block
    x[2] = np.abs(x[2]) + 1.0  # all positive: min clamps to 0 in Q4_K
    r5 = gq_quant.quant_q5_1(x)
    check(len(r5) == 8 * 16 * 24, "q5_1 size")
    y5 = gq_quant.dequant_q5_1(r5, 8, 512)
    step = (x.reshape(-1, 32).max(1) - x.reshape(-1, 32).min(1)) / 31
    check(np.all(np.abs(y5 - x).reshape(-1, 32).max(1) <= step * 0.52 + 1e-3), "q5_1 within half a step (+ fp16 d, m rounding)")
    r4 = gq_quant.quant_q4_k(x)
    check(len(r4) == 8 * 2 * 144, "q4_k size")
    y4 = gq_quant.dequant_q4_k(r4, 8, 512)
    check(np.all(y4[1] == 0), "q4_k flat block is zero")
    rel = np.sqrt(((y4 - x) ** 2).mean()) / np.sqrt((x ** 2).mean())
    check(rel < 0.12, "q4_k relative rms error %g" % rel)
    # the searched scale is never worse than the plain min/max scale (weighted error, per sub-block)
    X = x.reshape(-1, 32)
    W = np.sqrt((X * X).sum(1) / 32)[:, None] + np.abs(X)
    sc, mn, L = gq_quant._make_qkx2(X, W)
    lo = np.minimum(X.min(1), 0)
    rng_ = np.where(X.max(1) > lo, X.max(1) - lo, 1)
    L0 = np.clip(np.rint(15 / rng_[:, None] * (X - lo[:, None])), 0, 15)
    e0 = (W * (rng_[:, None] / 15 * L0 + lo[:, None] - X) ** 2).sum(1)
    e1 = (W * (sc[:, None] * L - mn[:, None] - X) ** 2).sum(1)
    check(np.all(e1 <= e0 + 1e-4), "make_qkx2 search does not lose to its start")
    # Q5_K / Q6_K (--expert-raise): valid streams for the scalar-checked dequantizers, error halves per bit
    rels = {}
    for name, bpb in (("q5_k", 176), ("q6_k", 210)):
        raw = getattr(gq_quant, "quant_" + name)(x)
        check(len(raw) == 8 * 2 * bpb, name + " size")
        y = getattr(gq_quant, "dequant_" + name)(raw, 8, 512)
        check(np.all(y[1] == 0), name + " flat block is zero")
        rels[name] = np.sqrt(((y - x) ** 2).mean()) / np.sqrt((x ** 2).mean())
    check(rels["q5_k"] < 0.6 * rel and rels["q6_k"] < 0.6 * rels["q5_k"], "k-quant errors %g %g %g" % (rel, rels["q5_k"], rels["q6_k"]))
    g = np.round(rng.standard_normal((1, 256)) * 10).astype(np.float32)  # integers in [-31, 31] x d: Q6_K exact
    g = np.clip(g, -31, 31) * np.float32(0.5)
    g[0, ::16] = np.float32(-16.0)  # each 16-group's max magnitude -32 x 0.5: iscale -128 / max, scale 4 x 0.125
    check(np.array_equal(gq_quant.dequant_q6_k(gq_quant.quant_q6_k(g), 1, 256), g), "q6_k exact on its own grid")


def _iq4nl_scalar(xb):
    """Direct sequential float32 port of ggml quantize_row_iq4_nl_impl for one 32-block (no imatrix, ntry 7)."""
    f = np.float32
    v = [int(t) for t in gq_quant.IQ4NL_VALUES]

    def idx(a):
        if a <= v[0]:
            return 0
        if a >= v[15]:
            return 15
        ml, mu = 0, 15
        while mu - ml > 1:
            mav = (ml + mu) // 2
            if a < v[mav]:
                mu = mav
            else:
                ml = mav
        return mu - 1 if a - f(v[mu - 1]) < f(v[mu]) - a else mu

    amax, mx = f(0), f(0)
    for t in xb:
        if abs(t) > amax:
            amax, mx = f(abs(t)), f(t)
    if amax < f(1e-15):
        d = f(0)
    else:
        def fit(inv):
            sqx, sq2 = f(0), f(0)
            for t in xb:
                q = f(v[idx(f(inv * t))])
                w = f(t * t)
                sqx, sq2 = f(sqx + f(f(w * q) * t)), f(sq2 + f(f(w * q) * q))
            return sqx, sq2
        sqx, sq2 = fit(f(f(1) / f(-mx / f(v[0]))))
        d = f(sqx / sq2)
        best = f(d * sqx)
        for itry in range(-7, 8):
            sqx, sq2 = fit(f(f(itry + v[0]) / mx))
            if sq2 > 0 and f(sqx * sqx) > f(best * sq2):
                d = f(sqx / sq2)
                best = f(d * sqx)
    inv = f(1) / d if d else f(0)
    L = [idx(f(inv * t)) for t in xb]
    return np.float16(d).tobytes() + bytes(L[j] | (L[16 + j] << 4) for j in range(16))


def test_iq4_nl(tmp):
    rng = np.random.default_rng(11)
    x = rng.standard_normal((6, 128)).astype(np.float32)
    x[1] = 0.0                       # flat block: scale 0, every index the table entry nearest 0
    x[2, :32] = 1e-3                 # one repeated value
    x[3] *= np.float32(40)           # large magnitude
    raw = gq_quant.quant_iq4_nl(x)
    check(len(raw) == 6 * 4 * 18, "iq4_nl size")
    y = gq_quant.dequant_iq4_nl(raw, 6, 128)
    check(np.all(y[1] == 0), "iq4_nl flat block is zero")
    rel = np.sqrt(((y - x) ** 2).mean()) / np.sqrt((x ** 2).mean())
    check(rel < 0.12, "iq4_nl relative rms error %g" % rel)
    # vectorised = ggml's sequential algorithm; numpy's pairwise sums may only flip an exact tie, so the weighted
    # error of any differing block must equal the scalar one to float precision
    B = x.reshape(-1, 32)
    same = 0
    for i, xb in enumerate(B):
        a, s = raw[18 * i:18 * i + 18], _iq4nl_scalar(xb)
        if a == s:
            same += 1
            continue
        def objective(enc):  # ggml's selection score (sum w q x)^2 / sum w q^2 of the stored indices, float64
            L = np.frombuffer(enc[2:], np.uint8)
            q = gq_quant.IQ4NL_VALUES[np.concatenate([L & 0x0F, L >> 4])].astype(np.float64)
            w = xb.astype(np.float64) ** 2
            return (w * q * xb).sum() ** 2 / (w * q * q).sum()
        oa, os_ = objective(a), objective(s)
        check(abs(oa - os_) <= 1e-5 * os_, "iq4_nl block %d differs from the scalar port beyond a tie (%g vs %g)" % (i, oa, os_))
    check(same >= len(B) - 1, "iq4_nl byte-equal to the scalar port on %d/%d blocks" % (same, len(B)))


def test_h32_iq4_nl(tmp):
    # Dense Sylvester matrix gives an independent reference for block order,
    # sign placement and the transposed inverse.
    h = np.ones((1, 1), dtype=np.float64)
    for _ in range(5):
        h = np.block([[h, h], [h, -h]])
    signs = np.array([-1 if (0x6A09E667 >> i) & 1 else 1 for i in range(32)])
    basis = signs[:, None] * h / np.sqrt(32.0)
    rng = np.random.default_rng(59)
    w = rng.standard_normal((6, 96), dtype=np.float32)
    w[0, :32] = 0.0
    w[1, 32:64] = np.eye(32, dtype=np.float32)[3]
    x = rng.standard_normal((4, 96), dtype=np.float32)
    wr = (w.reshape(-1, 32) @ basis).reshape(w.shape)
    xr = (x.reshape(-1, 32) @ basis).reshape(x.shape)
    got = gq_quant.h32_transform(w)
    np.testing.assert_allclose(got, wr, atol=6e-7, rtol=0)
    np.testing.assert_allclose(gq_quant.h32_transform(got, inverse=True), w, atol=7e-7, rtol=0)
    np.testing.assert_allclose(xr @ wr.T, x.astype(np.float64) @ w.T, atol=2e-14, rtol=0)

    raw = gq_quant.quant_h32_iq4_nl(w)
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 18)
    scales = blocks[:, :2].copy().view("<f2").astype(np.float64)
    codes = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113])
    q = blocks[:, 2:]
    qr = np.concatenate((codes[q % 16], codes[q // 16]), axis=1) * scales
    ref = (qr @ basis.T).reshape(w.shape)
    np.testing.assert_allclose(gq_quant.dequant_h32_iq4_nl(raw, *w.shape), ref, atol=7e-7, rtol=0)
    actual = gq_quant.h32_transform(x) @ gq_quant.dequant_iq4_nl(raw, *w.shape).T
    np.testing.assert_allclose(actual, x @ ref.T, atol=5e-6, rtol=0)
    check(np.linalg.norm(actual - x @ w.T) < 0.14 * np.linalg.norm(x @ w.T),
          "H32 IQ4_NL matmul quality on the synthetic fixture")

    hf, bf16, packed, mtp = (os.path.join(tmp, p) for p in ("hf", "bf16.gguf", "h32.gguf", "mtp.gguf"))
    cv.synthetic_hf(hf)
    cv.convert(hf, bf16, "bf16")
    rec = cv.convert(hf, packed, "h32_iq4_nl", mtp_out=mtp)
    _, original = read_gguf(bf16)
    candidate_meta, candidate = read_gguf(packed)
    draft_meta, draft = read_gguf(mtp)
    check(candidate_meta["strix.expert_basis"] == "h32-iq4-nl-v1", "versioned GGUF expert basis")
    check("strix.expert_basis" not in draft_meta, "MTP has its own unrotated contract")
    check(rec["main"]["expert_basis"] == "h32-iq4-nl-v1", "versioned basis receipt")
    check(candidate["per_layer_token_embd.weight"] == original["per_layer_token_embd.weight"], "BF16 PLE passthrough")
    experts = {n for n in candidate if n.endswith("_exps.weight")}
    check(bool(experts), "synthetic release has routed experts")
    for n in experts:
        gt, shape, raw = candidate[n]
        check(gt == 201 and raw == gq_quant.quant_h32_iq4_nl(f32_of(original[n])), "H32 pack expert " + n)
    check(all(gt != 201 for n, (gt, _, _) in candidate.items() if n not in experts), "H32 is routed only")
    check(all(gt != 201 for gt, _, _ in draft.values()), "draft keeps the Q8_0 pack")
    # --repack-h32: a q4_k / q8_0 template + the bf16 file give the converter's h32 bytes for the template's PLE type
    for tpack, ple in (("q4_k", "bf16"), ("q8_0", "iq4_nl")):
        tmpl, want, got = (os.path.join(tmp, "rh-%s-%s.gguf" % (tpack, s)) for s in ("tmpl", "want", "got"))
        cv.convert(hf, tmpl, tpack, ple_type=ple)
        cv.convert(hf, want, "h32_iq4_nl", ple_type=ple)
        rr = cv.repack_h32(bf16, tmpl, got)
        wb = open(want, "rb").read()
        check(open(got, "rb").read() == wb and rr["sha256"] == hashlib.sha256(wb).hexdigest(),
              "--repack-h32 gives the converter's h32 bytes (%s template, ple %s)" % (tpack, ple))
        check(rr["h32_experts"] == len(experts) and len(rr["manifest"]) == rr["tensors"] and
              sum(rr["dense_verified"].values()) == rr["tensors"] - len(experts), "repack-h32 receipt counts")
    for src, bad, why in ((bf16, packed, "H32 template"), (tmpl, tmpl, "non-BF16 expert source")):
        try:
            cv.repack_h32(src, bad, os.path.join(tmp, "rh-bad.gguf"))
        except cv.Refused:
            pass
        else:
            raise AssertionError("--repack-h32 must refuse a " + why)
    # a template whose dense tensor is not the source's checkpoint is refused
    _, tens_t = read_gguf(tmpl)
    dense = next(n for n, (gt, _, _) in tens_t.items() if gt == 8)
    data = bytearray(open(tmpl, "rb").read())
    at = data.find(tens_t[dense][2])
    data[at + 2] ^= 1
    bent = os.path.join(tmp, "rh-bent.gguf")
    with open(bent, "wb") as f:
        f.write(bytes(data))
    try:
        cv.repack_h32(bf16, bent, os.path.join(tmp, "rh-bad.gguf"))
    except cv.Refused:
        pass
    else:
        raise AssertionError("--repack-h32 must refuse a template of another checkpoint")
    try:
        gq_quant.h32_transform(np.zeros((2, 33), dtype=np.float32))
    except ValueError:
        pass
    else:
        raise AssertionError("partial H32 block must be refused")


def test_golden_compare(tmp):
    import golden_compare as gc
    g = {"gen": [5, 6, 7, 8], "steps": [{"margin": 1.0}, {"margin": 0.01}, {"margin": 2.0}, {"margin": 2.0}]}
    check(gc.compare(g, [5, 6, 7, 8], 0.05)["cls"] == "equal", "equal ids")
    r = gc.compare(g, [5, 9, 1, 1], 0.05)
    check(r["cls"] == "near-tie" and r["ok"] and r["first_diff"] == 1, "divergence at a near tie passes")
    r = gc.compare(g, [5, 6, 9, 8], 0.05)
    check(r["cls"] == "DIVERGED" and not r["ok"] and r["match"] == 2, "confident divergence fails")
    check(not gc.compare(g, [5, 6], 0.05)["ok"], "short output fails")


def test_ref_tools(tmp):
    """tools/qwen4/ref_forward.py PLE context rule, --ple-pack rows, --teacher spool; logit_compare.py on it."""
    try:
        import torch
    except ImportError:
        print("SKIP test_ref_tools: torch is not installed")
        return
    import logit_compare as lc
    import ref_forward as rf
    hf = os.path.join(tmp, "hf")
    tc = cv.synthetic_hf(hf)
    eos = tc["eos_token_id"]
    from safetensors import safe_open
    wmap = {}
    for fn in sorted(f for f in os.listdir(hf) if f.endswith(".safetensors")):
        with safe_open(os.path.join(hf, fn), framework="pt") as f:
            wmap.update({k: fn for k in f.keys()})
    with open(os.path.join(hf, "model.safetensors.index.json"), "w") as f:
        json.dump({"weight_map": wmap}, f)
    # The synthetic release is a converter-layout fixture: its table (42 rows of 32) is smaller than its hash ranges
    # (4 x 11) and narrower than the projection input (256). Narrow the ranges to the table and tile the gathered rows
    # to the input width so the forward runs; the tools under test (context rule, pack rows, spool) are unchanged.
    init0, gather0 = rf.Model.__init__, rf.Model.ple_gather

    def init(self, *a, **k):
        init0(self, *a, **k)
        self.voc, self.off = [10] * 4, [0, 10, 20, 30]
    rf.Model.__init__, rf.Model.ple_gather = init, lambda self, rows: torch.cat([gather0(self, rows)] * 2)
    try:
        _ref_tools_checks(tmp, hf, tc, rf, lc, torch)
    finally:
        rf.Model.__init__, rf.Model.ple_gather = init0, gather0


def _ref_tools_checks(tmp, hf, tc, rf, lc, torch):
    eos = tc["eos_token_id"]
    m = rf.Model(hf)

    def rows_of(ctx):  # the release n-gram hash of an explicit context (token, previous, the one before)
        out, M = [], (1 << 64) - 1
        for n in range(2, tc["ngram_size"] + 1):
            mixed = 0
            for i in range(n):
                mixed ^= (ctx[i] * m.mult[i]) & M
            for slot in range(tc["heads_per_ngram"]):
                h = (n - 2) * tc["heads_per_ngram"] + slot
                out.append(mixed % m.voc[h] + m.off[h])
        return out
    m.tokens = [7, eos, 9, 11, 13]
    check(m.ple_rows(0) == rows_of([7, eos, eos]), "PLE: positions before the start read as EOS")
    check(m.ple_rows(1) == rows_of([eos, 7, eos]), "PLE: the token's own EOS does not cut its context")
    check(m.ple_rows(2) == rows_of([9, eos, eos]), "PLE: an EOS predecessor cuts itself and every older one")
    check(m.ple_rows(4) == rows_of([13, 11, 9]), "PLE: plain context")
    # --ple-pack on the bf16 pack: the same rows as the release shards, bit for bit
    pack = os.path.join(tmp, "m.gguf")
    cv.convert(hf, pack, "bf16")
    mp = rf.Model(hf, pack)
    rows = m.ple_rows(4) + m.ple_rows(1)
    check(torch.equal(rf.Model.ple_gather(mp, rows), rf.Model.ple_gather(m, rows)) and mp.ple_pack is not None,
          "PLE rows from the bf16 pack equal the release rows")
    check(mp.ple_pack.type == "BF16", "pack table type")
    mp.ple_pack.f.close()
    # --teacher: one spool row per input but the last, equal to the incremental logits
    prompts, gen, out = (os.path.join(tmp, d) for d in ("p", "g", "o"))
    for d in (prompts, gen):
        os.makedirs(d)
    ids_p, ids_g = [3, 17, 40, eos, 5, 9], [12, 30, 30, 2]
    with open(os.path.join(prompts, "c.u32"), "wb") as f:
        f.write(struct.pack("<6I", *ids_p))
    with open(os.path.join(gen, "c.gen.u32"), "wb") as f:
        f.write(struct.pack("<4I", *ids_g))
    check(rf.main([hf, "--prompts", prompts, "--out", out, "--teacher", gen]) == 0, "teacher run")
    spool = os.path.join(out, "c.tml")
    got = list(lc.records.read_spool(spool))
    ids = ids_p + ids_g
    check(len(got) == len(ids) - 1 and [r.label for r in got] == ids[1:], "spool rows and labels")
    m.reset()
    inc = torch.cat([m.forward([t]) for t in ids[:-1]])
    err = max(float(np.abs(r.logits - inc[i].numpy()).max()) for i, r in enumerate(got))
    check(err < 1e-3, "teacher spool rows equal the incremental logits (max diff %g)" % err)
    s = lc.summarize(lc.compare_rows(lc.records.read_spool(spool), lc.records.read_spool(spool)))
    check(s["top1_agree"] == len(ids) - 1 and s["kl_max"] == 0.0 and s["first_diff"] is None, "self comparison")
    check(lc.main([spool, spool, "--prompt-len", str(len(ids_p)), "--json", os.path.join(tmp, "c.json")]) == 0,
          "compare CLI")
    try:
        rf.main([hf, "--prompts", prompts, "--out", out, "--teacher", gen])
        check(False, "an existing spool must not be overwritten")
    except FileExistsError:
        pass


def test_take_from(tmp):
    """--take-from: the q8_0 pack + the q4_k pack's experts taken byte for byte (with their stored types) IS the q4_k
    pack; refusals for a part listed twice, a shape mismatch and a pattern that matches nothing; k-quant sizes."""
    hf = os.path.join(tmp, "hf")
    cv.synthetic_hf(hf)
    q4 = os.path.join(tmp, "q4.gguf")
    cv.convert(hf, q4, "q4_k")
    out = os.path.join(tmp, "q8-take.gguf")
    rec = cv.convert(hf, out, "q8_0", take=([q4], cv.re.escape("_exps.weight") + "$"))
    tk = rec["main"]["taken"]
    check(tk["tensors"] > 0 and set(tk["types"]) == {"Q4_K", "Q5_1"}, "taken experts keep their types %s" % tk["types"])
    check(open(out, "rb").read() == open(q4, "rb").read(), "q8_0 + taken q4_k experts == the q4_k pack, byte for byte")
    plain = os.path.join(tmp, "q8.gguf")
    cv.convert(hf, plain, "q8_0")
    check(cv.gguf_index(plain)["blk.0.ffn_gate_exps.weight"][0] == cv.GGML_Q8_0, "no --take-from: plan unchanged")
    for take, what in ((([q4, q4], "_exps"), "appears in two parts"), (([q4], "^output\\.weight$|_exps"), None),
                       (([q4], "no_such_tensor"), "matches no tensor")):
        try:
            cv.convert(hf, os.path.join(tmp, "x.gguf"), "q8_0", plan_only=True, take=take)
            check(what is None, "refusal expected: %s" % what)
        except cv.Refused as e:
            check(what is not None and what in str(e), "refusal %s: %s" % (what, e))
    check(cv.nbytes((4, 512), cv.GGML_Q6_K) == 4 * 2 * 210 and cv.nbytes((4, 512), cv.GGML_Q5_K) == 4 * 2 * 176 and
          cv.nbytes((4, 32), cv.GGML_F16) == 256, "k-quant / f16 sizes")
    # a shape mismatch is refused
    p, _ = cv.plan_main(cv.base.SafeTensors(hf), cv.text_config(hf), "q8_0")
    name = "blk.0.ffn_down_exps.weight"
    i = [n for n, _, _, _ in p.items].index(name)
    n0, sh, t0, pr = p.items[i]
    p.items[i] = (n0, (sh[0], sh[1] * 2, sh[2] // 2), t0, pr)
    try:
        cv.take_from(p, [q4], cv.re.escape(name))
        raise AssertionError("shape mismatch accepted")
    except cv.Refused as e:
        check("shape" in str(e), "shape refusal: %s" % e)


def _k4(sc12, j):
    if j < 4:
        return sc12[j] & 63, sc12[j + 4] & 63
    return (sc12[j + 4] & 0xF) | ((sc12[j - 4] >> 6) << 4), (sc12[j + 4] >> 4) | ((sc12[j] >> 6) << 4)


def test_kquant_dequant(tmp):
    """dequant_q5_k / dequant_q6_k / dequant_q8_0 against scalar ports of ggml dequantize_row_q5_K / _q6_K / _q8_0
    on random blocks (finite f16 scales)."""
    import numpy as np
    q = cv.ggml_ref_quant
    rng = np.random.default_rng(3)

    def blocks(n, size, f16_at):
        b = rng.integers(0, 256, size=(n, size), dtype=np.uint8)
        for o in f16_at:
            b[:, o:o + 2] = rng.uniform(-0.1, 0.1, n).astype(np.float16)[:, None].view(np.uint8)
        return b
    b = blocks(3, 176, (0, 2))
    want = []
    for blk in b:
        d, m = float(blk[0:2].view(np.float16)[0]), float(blk[2:4].view(np.float16)[0])
        sc, qh, ql = [int(x) for x in blk[4:16]], blk[16:48], blk[48:]
        u1, u2, y = 1, 2, []
        for j in range(4):
            s1, m1 = _k4(sc, 2 * j)
            s2, m2 = _k4(sc, 2 * j + 1)
            c = ql[32 * j:32 * j + 32]
            y += [d * s1 * ((c[l] & 0xF) + (16 if qh[l] & u1 else 0)) - m * m1 for l in range(32)]
            y += [d * s2 * ((c[l] >> 4) + (16 if qh[l] & u2 else 0)) - m * m2 for l in range(32)]
            u1, u2 = u1 << 2, u2 << 2
        want += y
    got = q.dequant_q5_k(b.tobytes(), 3, 256).reshape(-1)
    check(np.allclose(got, np.float32(want), rtol=1e-5, atol=1e-6), "q5_k dequant == ggml scalar")
    b = blocks(3, 210, (208,))
    want = []
    for blk in b:
        d = float(blk[208:210].view(np.float16)[0])
        sc = blk[192:208].view(np.int8).astype(int)
        y = [0.0] * 256
        for n in range(2):
            ql, qh, s = blk[64 * n:64 * n + 64].astype(int), blk[128 + 32 * n:160 + 32 * n].astype(int), sc[8 * n:8 * n + 8]
            for l in range(32):
                i = l // 16
                y[128 * n + l] = d * s[i] * (((ql[l] & 0xF) | ((qh[l] & 3) << 4)) - 32)
                y[128 * n + l + 32] = d * s[i + 2] * (((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32)
                y[128 * n + l + 64] = d * s[i + 4] * (((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32)
                y[128 * n + l + 96] = d * s[i + 6] * (((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32)
        want += y
    got = q.dequant_q6_k(b.tobytes(), 3, 256).reshape(-1)
    check(np.allclose(got, np.float32(want), rtol=1e-5, atol=1e-6), "q6_k dequant == ggml scalar")
    b = blocks(2, 34, (0,))
    want = [float(blk[0:2].view(np.float16)[0]) * int(v) for blk in b for v in blk[2:].view(np.int8)]
    check(np.allclose(q.dequant_q8_0(b.tobytes(), 2, 32).reshape(-1), np.float32(want)), "q8_0 dequant == ggml scalar")


def test_expert_raise(tmp):
    """--expert-raise gate_up:q5_k@1-1 with --take-from: block 1 gate and up are Q5_K from the release (one type),
    its down and every other expert tensor the take pack's bytes; a down Q6_K at K % 256 != 0 and bad terms refuse."""
    hf = os.path.join(tmp, "hf")
    cv.synthetic_hf(hf)
    q4, q8 = os.path.join(tmp, "q4.gguf"), os.path.join(tmp, "q8.gguf")
    cv.convert(hf, q4, "q4_k")
    cv.convert(hf, q8, "q8_0")
    out = os.path.join(tmp, "raise.gguf")
    raises = cv.parse_expert_raise("gate_up:q5_k@1-1", 4)
    check(raises == (("gate_up", cv.GGML_Q5_K, (1,)),), "parse %r" % (raises,))
    rec = cv.convert(hf, out, "q4_k", take=([q4], cv.re.escape("_exps.weight") + "$"), raises=raises)
    check(rec["main"]["raised_experts"]["names"] == [["blk.1.ffn_gate_exps.weight", "Q5_K"],
                                                     ["blk.1.ffn_up_exps.weight", "Q5_K"]], "raised names")
    check(rec["main"]["taken"]["tensors"] == 10, "10 taken")
    im, i4, i8 = cv.gguf_index(out), cv.gguf_index(q4), cv.gguf_index(q8)
    raw = lambda path, ix, n: open(path, "rb").read()[ix[n][2]:ix[n][2] + cv.nbytes(ix[n][1], ix[n][0])]
    for n in im:
        if n in ("blk.1.ffn_gate_exps.weight", "blk.1.ffn_up_exps.weight"):
            check(im[n][0] == cv.GGML_Q5_K, n + " Q5_K")
            r, k = int(np.prod(im[n][1][:-1])), im[n][1][-1]
            y, ref = gq_quant.dequant_q5_k(raw(out, im, n), r, k), gq_quant.dequant_q8_0(raw(q8, i8, n), r, k)
            check(np.sqrt(((y - ref) ** 2).mean() / (ref ** 2).mean()) < 0.06, n + " near the release")
        else:
            check(im[n][0] == i4[n][0] and raw(out, im, n) == raw(q4, i4, n), "bytes of " + n)
    for bad, q8l in (("down:q6_k", ()), ("gate:q5_k", ()), ("down:q4_k@0-1", ()), ("down:q6_k@0", ()),
                     ("gate_up:q5_k@3-1", ()), ("gate_up:q5_k,gate_up:q8_0@1-1", ()), ("gate_up:q5_k@1-1", (1,))):
        try:
            cv.convert(hf, out + "x", "q4_k", plan_only=True, raises=cv.parse_expert_raise(bad, 4), q8_expert_layers=q8l)
            check(False, "refuse " + bad)
        except cv.Refused:
            pass


def test_q8_expert_layers(tmp):
    """--q8-expert-layers with --take-from: the raised block's experts are the q8_0 pack's bytes, every other tensor
    the take pack's; expert_attr resumes bit-exactly and its pack reader agrees with the release on a Q8_0 pack."""
    try:
        import torch
    except ImportError:
        print("SKIP test_q8_expert_layers: torch is not installed")
        return
    hf = os.path.join(tmp, "hf")
    cv.synthetic_hf(hf)
    q4, q8 = os.path.join(tmp, "q4.gguf"), os.path.join(tmp, "q8.gguf")
    cv.convert(hf, q4, "q4_k")
    cv.convert(hf, q8, "q8_0")
    out = os.path.join(tmp, "mix.gguf")
    rec = cv.convert(hf, out, "q4_k", take=([q4], cv.re.escape("_exps.weight") + "$"), q8_expert_layers=(1,))
    check(len(rec["main"]["q8_0_experts"]) == 3 and rec["main"]["taken"]["tensors"] == 9, "1 raised block, 3 taken")
    im, i4, i8 = cv.gguf_index(out), cv.gguf_index(q4), cv.gguf_index(q8)
    raw = lambda path, ix, n, t: open(path, "rb").read()[ix[n][2]:ix[n][2] + cv.nbytes(ix[n][1], t)]
    for n in im:
        src, ix = (q8, i8) if n.startswith("blk.1.ffn_") and n.endswith("_exps.weight") else (q4, i4)
        check(im[n][0] == ix[n][0] and raw(out, im, n, im[n][0]) == raw(src, ix, n, ix[n][0]), "bytes of " + n)
    try:
        cv.convert(hf, out + "x", "q4_k", plan_only=True, q8_expert_layers=(9,))
        check(False, "a block without experts must be refused")
    except cv.Refused:
        pass
    import expert_attr as ea
    from safetensors import safe_open
    wmap = {}
    for fn in sorted(f for f in os.listdir(hf) if f.endswith(".safetensors")):
        with safe_open(os.path.join(hf, fn), framework="pt") as f:
            wmap.update({k: fn for k in f.keys()})
    with open(os.path.join(hf, "model.safetensors.index.json"), "w") as f:
        json.dump({"weight_map": wmap}, f)
    rf = ea.rf  # the synthetic table fixture of test_ref_tools
    init0, gather0 = rf.Model.__init__, rf.Model.ple_gather

    def init(self, *a, **k):
        init0(self, *a, **k)
        self.voc, self.off = [10] * 4, [0, 10, 20, 30]
    rf.Model.__init__, rf.Model.ple_gather = init, lambda self, rows: torch.cat([gather0(self, rows)] * 2)
    try:
        _attr_checks(ea, hf, q8, torch)
    finally:
        rf.Model.__init__, rf.Model.ple_gather = init0, gather0


def _attr_checks(ea, hf, q8, torch):
    m = ea.Swap(hf)
    m.pack = ea.PackExperts(q8)
    ids = list(range(1, 12))
    cache = {}
    full = m.forward(ids, on_layer=lambda i, W: cache.__setitem__(i, W.clone()))
    m.reset()
    check(torch.equal(m.forward(ids, start=2, W=cache[2]), full), "resume at a block == full forward")
    gu, dn = m.pack.expert(1, 0)
    rgu, rdn = ea.rf.Model.expert_weights(m, ea.rf.LM + "layers.1.", 0)
    check(gu.shape == rgu.shape and dn.shape == rdn.shape and float((gu - rgu).abs().max()) < 0.02 * float(rgu.abs().max()),
          "pack Q8_0 expert ~ release expert")


def test_pack_ref_q8_0(tmp):
    """pack_ref.q8_0_round_trip (the pack-exact reference's Q8_0 matrices) equals dequant_q8_0(quant_q8_0(x)) bit for
    bit, including zero blocks, exact .5 ties and the amax element."""
    import numpy as np
    try:
        import torch
    except ImportError:
        print("SKIP test_pack_ref_q8_0: torch is not installed")
        return
    import pack_ref
    rng = np.random.default_rng(11)
    x = (rng.standard_normal((6, 128)) * rng.choice([1e-3, 1.0, 40.0], (6, 1))).astype(np.float32)
    x[1, 32:64] = 0.0
    x[2, :32] = np.arange(32, dtype=np.float32) - 15.5  # amax 15.5: many values on half steps of d
    x[3, :2] = (-1e-4, 1e-4)  # codes 0 of both signs: +0 after dequantization, as ggml
    x[3, 2:32] = 1.0
    want = cv.ggml_ref_quant.dequant_q8_0(cv.base.quant_q8_0(x), 6, 128).astype(np.float32)
    got = pack_ref.q8_0_round_trip(torch.from_numpy(x)).numpy()
    assert np.array_equal(got.view(np.uint32), want.view(np.uint32)), "Q8_0 round trip differs from the ggml pair"
    print("ok test_pack_ref_q8_0")



def test_q8hc_recipe(tmp):
    recipes = Path(cv.__file__).parent / "recipes"
    work = Path(tmp)
    hf = str(work / "hf")
    cv.synthetic_hf(hf)
    out, ref, mtp = (str(work / name) for name in ("q8hc.gguf", "bf16.gguf", "mtp.gguf"))
    receipt = work / "receipt.json"
    assert cv.main([hf, out, "--recipe", str(recipes / "q8hc.json"), "--receipt", str(receipt),
                    "--mtp-out", mtp]) == 0
    cv.convert(hf, ref, "bf16")
    _, tensors = read_gguf(out)
    _, reference = read_gguf(ref)
    assert tensors.keys() == reference.keys()
    for name, old in reference.items():
        ty, shape, raw = tensors[name]
        assert shape == old[1], name
        hc = name.startswith("output_hc_") or ".hc_attn_" in name or ".hc_ffn_" in name
        if hc or old[0] == cv.GGML_F32:
            assert (ty, raw) == (old[0], old[2]), name
        else:
            assert ty == cv.GGML_Q8_0 and raw == base.quant_q8_0(f32_of(old).reshape(-1, shape[-1])), name
    rec = json.loads(receipt.read_text(encoding="utf-8"))
    assert rec["pack"] == "qwen4-strix-q8hc-v1" and rec["ple_type"] == "q8_0"
    assert rec["main"]["bytes"] == sum(len(t[2]) for t in tensors.values())
    legacy_mtp = str(work / "legacy-mtp.gguf")
    cv.convert(hf, out, "q8_0", mtp_out=legacy_mtp, mtp_only=True)
    assert Path(mtp).read_bytes() == Path(legacy_mtp).read_bytes()

    # The legacy dense-BF16 mix is expressible while preserving its Q8 embedding, head and output mixer.
    recipe_path = work / "mixed.json"
    mixed = json.loads((recipes / "q8hc.json").read_text(encoding="utf-8"))
    mixed["id"] = "qwen4-test-mixed-v1"
    mixed["formats"].update(dense="BF16", hc_output="Q8_0", indexer="BF16", ple_proj="BF16")
    recipe_path.write_text(json.dumps(mixed), encoding="utf-8")
    cv.convert(hf, out, "bf16", recipe=cv.read_recipe(recipe_path))
    cv.convert(hf, ref, "q4_k", ple_type="q8_0", dense_bf16=True,
               raises=cv.parse_expert_raise("gate_up:q8_0,down:q8_0", 4))
    assert Path(out).read_bytes() == Path(ref).read_bytes()


def test_g5_recipe(tmp):
    work = Path(tmp)
    hf = str(work / "hf")
    cv.synthetic_hf(hf, expert_width=256)
    source, legacy, out = (str(work / name) for name in ("source.gguf", "legacy.gguf", "g5.gguf"))
    cv.convert(hf, source, "q4_k", ple_type="q5_1", raises=cv.parse_expert_raise(
        "gate_up:q5_k@2-3,down:q5_k@0-1,down:q6_k@2-3", 4))
    recipe_path = Path(cv.__file__).parent / "recipes" / "g5.json"
    recipe = cv.read_recipe(recipe_path)
    assert recipe.id == "qwen4-udplus-g5-q5ple-v1"
    plan = cv.convert(hf, out, "bf16", plan_only=True, recipe=recipe, recipe_source=source)
    assert plan["main"]["taken"]["tensors"] == 4  # only downs are in the copy range of this four-block fixture
    assert not Path(out).exists()
    data = json.loads(recipe_path.read_text(encoding="utf-8"))
    data["formats"]["expert_gate_up"]["copy_from_block"] = 2
    fixture_recipe = work / "g5.json"
    fixture_recipe.write_text(json.dumps(data), encoding="utf-8")
    recipe = cv.read_recipe(fixture_recipe)
    cv.convert(hf, legacy, "q4_k", ple_type="q5_1", take=([source], r"\.ffn_(gate|up|down)_exps\.weight$"),
               raises=cv.parse_expert_raise("gate_up:q5_k@0-1", 4))
    rec = cv.convert(hf, out, "bf16", recipe=recipe, recipe_source=source)
    assert rec["main"]["taken"]["types"] == {"Q5_K": 6, "Q6_K": 2}
    assert Path(out).read_bytes() == Path(legacy).read_bytes()
    # g5-q8ple.json: G5 with only the PLE table Q8_0. Converting with it gives the bytes of the G5 file re-stored by
    # --repack-ple --ple-type q8_0 from the BF16 table of the reference file (no second conversion of the experts).
    q8_path = Path(cv.__file__).parent / "recipes" / "g5-q8ple.json"
    q8_data = json.loads(q8_path.read_text(encoding="utf-8"))
    g5_formats = json.loads(recipe_path.read_text(encoding="utf-8"))["formats"]
    assert q8_data["id"] == "qwen4-udplus-g5-q8ple-v1" and q8_data["formats"]["ple_table"] == "Q8_0"
    assert {k: v for k, v in q8_data["formats"].items() if k != "ple_table"} ==         {k: v for k, v in g5_formats.items() if k != "ple_table"}
    q8_data["formats"]["expert_gate_up"]["copy_from_block"] = 2
    fixture_q8 = work / "g5-q8ple.json"
    fixture_q8.write_text(json.dumps(q8_data), encoding="utf-8")
    out_q8, reference, graft = (str(work / name) for name in ("g5-q8ple.gguf", "reference-bf16.gguf", "g5-graft.gguf"))
    rec_q8 = cv.convert(hf, out_q8, "bf16", recipe=cv.read_recipe(fixture_q8), recipe_source=source)
    assert rec_q8["pack"] == "qwen4-udplus-g5-q8ple-v1" and rec_q8["ple_type"] == "q8_0"
    cv.convert(hf, reference, "bf16")
    rec_graft = cv.repack_ple(out, graft, "q8_0", ple_source=reference)
    assert rec_graft["ple_from"] == "Q5_1" and rec_graft["ple_source_check"]["type"] == "Q5_1"
    assert Path(graft).read_bytes() == Path(out_q8).read_bytes()
    for kwargs in ({}, {"recipe_source": source, "ple_type": "bf16"}, {"recipe_source": out}):
        try:
            cv.convert(hf, out, "bf16", recipe=recipe, plan_only=True, **kwargs)
        except cv.Refused:
            pass
        else:
            raise AssertionError("recipe accepted conflicting arguments: %r" % kwargs)
    data["formats"]["ple_table"] = "Q5_K"
    fixture_recipe.write_text(json.dumps(data), encoding="utf-8")
    try:
        cv.read_recipe(fixture_recipe)
    except cv.Refused:
        pass
    else:
        raise AssertionError("recipe accepted an unsupported PLE format")


def test_ple_gather_fixture_bytes(tmp):
    """tests/ple_gather_fixture.hpp holds the bytes the converter stores for one Q8_0 and one Q5_1 PLE row and the BF16
    RNE of their F32 dequant; the C++ host and CUDA gather tests decode them. Keep the three in step."""
    import re
    with open(os.path.join(ROOT, "tests", "ple_gather_fixture.hpp"), encoding="utf-8") as f:
        src = f.read()

    def hexconst(name):
        m = re.search(r"%s =\s*((?:\"[0-9a-f]*\"\s*)+);" % name, src)
        return bytes.fromhex("".join(re.findall(r'"([0-9a-f]*)"', m.group(1))))

    def bf16const(name):
        m = re.search(r"%s\{([^}]*)\}" % name, src)
        return [int(v, 16) for v in re.findall(r"0x[0-9a-f]+", m.group(1))]

    i = np.arange(64, dtype=np.int64)
    x = (((i * 7919) % 1000).astype(np.float32) / np.float32(250) - np.float32(2)).astype(np.float32)
    x[5], x[40], x[63] = np.float32(0), np.float32(3.75), np.float32(-0.001)
    x = x.reshape(1, 64)

    def bf16(v):
        b = np.asarray(v, np.float32).view(np.uint32).astype(np.uint64)
        return [int(w) for w in ((b + 0x7FFF + ((b >> 16) & 1)) >> 16).ravel()]

    q8, q5 = base.quant_q8_0(x), gq_quant.quant_q5_1(x)
    check(q8 == hexconst("kConverterQ8_0Hex"), "fixture Q8_0 bytes == converter quant_q8_0")
    check(q5 == hexconst("kConverterQ5_1Hex"), "fixture Q5_1 bytes == converter quant_q5_1")
    check(bf16(gq_quant.dequant_q8_0(q8, 1, 64)) == bf16const("kConverterQ8_0Bf16"), "fixture Q8_0 BF16 == converter dequant")
    check(bf16(gq_quant.dequant_q5_1(q5, 1, 64)) == bf16const("kConverterQ5_1Bf16"), "fixture Q5_1 BF16 == converter dequant")
    # the converter's PLE writer uses these quantizers for --ple-type q8_0 / q5_1
    check(cv.PLE_TYPES["q8_0"] == cv.GGML_Q8_0 and cv.PLE_TYPES["q5_1"] == cv.GGML_Q5_1, "PLE table types")
    check(cv.Writer.quantizers.get(cv.GGML_Q5_1) is not None, "Q5_1 writer quantizer present")


def test_mixpack(tmp):
    hf = os.path.join(tmp, "hf")
    cv.synthetic_hf(hf, k_quant_width=256)
    mixed, sidecar = (os.path.join(tmp, name) for name in ("mix.gguf", "mtp.gguf"))
    plan = cv.convert(hf, mixed, "mixpack", sidecar, plan_only=True)
    check(not os.path.exists(mixed) and not os.path.exists(sidecar), "mixpack plan writes no weights")
    rec = cv.convert(hf, mixed, "mixpack", sidecar)
    meta, tensors = read_gguf(mixed)
    check(meta[cv.MIXPACK_KEY] == rec["main"]["pack_id"] == cv.MIXPACK_ID, "versioned target pack")
    check(rec["main"]["bytes_by_type"] == plan["main"]["bytes_by_type"], "plan and converted census agree")
    check(sum(rec["main"]["bytes_by_type"].values()) == rec["main"]["bytes"], "census covers the payload")
    st = base.SafeTensors(hf)
    layer = LM + "layers.0."
    experts = base.as_f32(st.read(layer + "mlp.experts.down_proj")[0])
    check(tensors["blk.0.ffn_down_exps.weight"][2][:len(experts) * 144] == gq_quant.quant_q4_k(experts),
          "routed down is directly quantized from BF16 to Q4_K")
    q = base.as_f32(st.read(LM + "layers.3.self_attn.q_proj.weight"))
    check(tensors["blk.3.attn_q.weight"][2] == gq_quant.quant_q6_k(q), "full attention stored as Q6_K")
    check(tensors["blk.0.hc_attn_up.weight"][0] == cv.GGML_Q6_K, "mixing stored as Q6_K")
    check(tensors["output_hc_down.weight"][0] == cv.GGML_Q6_K, "output mixing stored as Q6_K")
    check(tensors["blk.0.ssm_alpha.weight"][0] == cv.GGML_Q8_0, "recurrent projection remains Q8_0")
    check(tensors["blk.0.ssm_a"][0] == cv.GGML_F32, "recurrent gain remains F32")
    check(tensors["output.weight"][0] == cv.GGML_Q8_0, "LM head remains Q8_0")
    check(tensors["blk.3.indexer.q_proj.weight"][0] == cv.GGML_BF16, "indexer remains BF16")
    check(tensors["per_layer_token_embd.weight"][0] == cv.GGML_Q5_1, "PLE table matches the incumbent format")
    mtp_meta, mtp_tensors = read_gguf(sidecar)
    check(cv.MIXPACK_KEY not in mtp_meta and mtp_meta["qwen4exp.nextn_shared_target_tensors"], "native sidecar header")
    pm = cv.plan_mtp(st, cv.text_config(hf), "q8_0")
    native_sidecar = os.path.join(tmp, "native-mtp.gguf")
    tc = cv.text_config(hf)
    cv.write(pm, native_sidecar, tc, ht.build(hf), tc["num_hidden_layers"] + 1, 1, None)
    check(read_gguf(native_sidecar) == (mtp_meta, mtp_tensors), "mixpack sidecar equals existing Q8_0 recipe")

    reused = os.path.join(tmp, "reuse.gguf")
    rec_reuse = cv.convert(hf, reused, "mixpack", reuse=mixed)
    check(rec_reuse["main"]["reused_tensors"] == len(tensors) and rec_reuse["main"]["sha256"] == rec["main"]["sha256"],
          "reuse of matching target tensors yields identical bytes")
    for opts, expected in (({"ple_type": "bf16"}, "fixes the tensor formats"),
                           ({"reuse": mixed}, "separate source file"),
                           ({"take": ([mixed], "output")}, "fixes the tensor formats"),
                           ({"mtp_out": mixed}, "distinct paths")):
        try:
            cv.convert(hf, mixed, "mixpack", plan_only=True, **opts)
            check(False, "invalid mixpack override")
        except cv.Refused as e:
            check(expected in str(e), str(e))
    with open(os.path.join(hf, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
        json.dump({"weight_map": {"a": "missing-a.safetensors", "b": "missing-b.safetensors"}}, f)
    try:
        cv.convert(hf, mixed, "mixpack", plan_only=True)
        check(False, "incomplete local release")
    except cv.Refused as e:
        check("missing-a.safetensors, missing-b.safetensors" in str(e), str(e))


def main():
    for fn in (test_ple_gather_fixture_bytes, test_q8hc_recipe, test_g5_recipe, test_gdn_planes4, test_ple_q8_weight_projections, test_kquant_dequant, test_pack_ref_q8_0, test_expert_raise, test_q8_expert_layers, test_take_from, test_ref_tools, test_golden_compare, test_ref_quantizers, test_iq4_nl, test_h32_iq4_nl, test_layout, test_refusals, test_mixpack, test_tokenizer_merge_rule):
        with tempfile.TemporaryDirectory() as tmp:
            fn(tmp)
        print("PASS", fn.__name__)
    print("qwen4 convert tests: PASS")


if __name__ == "__main__":
    main()
