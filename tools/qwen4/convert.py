#!/usr/bin/env python3
"""Official Qwen4 MoE release (HF safetensors, BF16) -> GGUF "qwen4exp" in the layout the shared Qwen engine reads.

  convert.py HF_DIR OUT.gguf [--pack bf16|q8_0|q4_k|h32_iq4_nl|mixpack] [--ple-proj-q8] [--mtp-out MTP.gguf] [--receipt OUT.json]
  convert.py HF_DIR OUT.gguf --recipe RECIPE.json [--recipe-source SOURCE.gguf]
  convert.py --repack-ple PACK.gguf OUT.gguf [--ple-type iq4_nl|q5_1|q8_0|bf16] [--ple-source BF16.gguf] [--ple-stats]
        [--jobs N] [--receipt OUT.json]
        (PACK with only its PLE n-gram table re-stored from BF16 values, without the release: the table PACK stores
        BF16, or with --ple-source the BF16 table of another GGUF of the same checkpoint, so an IQ4_NL / Q5_1 pack is
        re-stored as it is; every other byte of PACK is copied)
  convert.py --repack-h32 BF16.gguf --template PACK.gguf OUT.gguf [--receipt OUT.json]
        (h32_iq4_nl from a --pack bf16 file, without the release: PACK's header and non-expert tensors, checked
        against BF16.gguf, and its routed experts re-stored as H32 IQ4_NL from the BF16 experts)
  convert.py --synthetic-hf OUTDIR        (tiny random model in the release's layout, for the tests)

The engine reads the split layout (attn_qkv / attn_gate / ssm_beta / ssm_alpha / hc_*_down / hc_*_inject, separate
expert gate and up). Every engine tensor is built from named release tensors, so no fused-row order is guessed. The
map was checked against an independently published conversion of the same release: every matrix the two share is
byte-identical after our Q8_0 reference quantizer, every norm equals the release value + 1, the GDN value-head order
is the tiled order (GGUF v head t = release head (t % k) * r + t // k), as for the dense 27B.

Packs:
  bf16  matrices BF16, norms / gains / router / conv / ssm_a / dt F32: the reference load and the source of the
        4-bit and NVFP4 packs (strix-pack).
  q8_0  matrices Q8_0 (ggml reference rounding), the indexer projections and the PLE key/value BF16, the PLE
        n-gram table IQ4_NL by the product rule. --ple-type also admits BF16, Q5_1 and Q8_0.
  q4_k  the q8_0 pack with the routed experts in the family's Strix product mix (include/strix/qwen_weight_packs.hpp
        product_rules: gate/up Q4_K, down Q5_1), ggml reference quantizers without an importance matrix
        (tools/weight/ggml_ref_quant.py).
  --ple-proj-q8 explicitly stores the two PLE projections in Q8_0 in a TURBO candidate pack.
  h32_iq4_nl  Q8_0 dense with rotated IQ4_NL routed experts and BF16 PLE storage.
              The optional MTP sidecar keeps the q8_0 layout.
  mixpack  TURBO candidate: Q4_K routed experts, Q6_K hyper-connection and full-attention matrices,
           Q8_0 other matrices and the MTP sidecar; Q5_1 PLE table. BF16/F32 tensor roles keep their native types.
The vision tower (model.visual.*) is not converted; it is listed in the receipt.
Home: model-specific tool (the naming map is model data); the reader, writer and Q8_0 quantizer are the shared
ones of tools/qwen35/convert.py.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import re
import sys
from dataclasses import dataclass

import numpy as np

_here = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("qwen35_convert", os.path.join(_here, "..", "qwen35", "convert.py"))
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)
sys.path.insert(0, _here)
import hf_tokenizer  # noqa: E402
sys.path.insert(0, os.path.join(_here, "..", "weight"))
import ggml_ref_quant  # noqa: E402
import q8_planes4  # noqa: E402

GGML_F32, GGML_Q8_0, GGML_BF16 = base.GGML_F32, base.GGML_Q8_0, base.GGML_BF16
GGML_Q5_1, GGML_Q4_K, GGML_IQ4_NL = 7, 12, 20
GGML_F16, GGML_Q5_K, GGML_Q6_K = 1, 13, 14   # F16 only copied (--take-from); Q5_K / Q6_K: --expert-raise
GGML_H32_IQ4_NL = ggml_ref_quant.GGML_STRIX_H32_IQ4_NL
TYPE_NAMES = {GGML_H32_IQ4_NL: "H32_IQ4_NL", GGML_F32: "F32", GGML_BF16: "BF16", GGML_Q8_0: "Q8_0", GGML_Q5_1: "Q5_1", GGML_Q4_K: "Q4_K",
              GGML_IQ4_NL: "IQ4_NL", GGML_F16: "F16", GGML_Q5_K: "Q5_K", GGML_Q6_K: "Q6_K"}
H32_EXPERT_BASIS = "h32-iq4-nl-v1"
PACKS = ("bf16", "q8_0", "q4_k", "h32_iq4_nl", "mixpack")
MIXPACK_KEY = "strix.qwen4.weight_pack"
MIXPACK_ID = "qwen4-turbo-mixpack-v1"
TYPE_NAMES[q8_planes4.GGUF_TYPE] = "Q8_0_PLANES4"
GDN_PLANES4_NAME = re.compile(r"blk\.[0-9]+\.(attn_qkv|attn_gate|ssm_out)\.weight")
# PLE n-gram table storage: the types the engine's PLE gathers read (include/strix/ple_table.hpp). The family's
# product rules store it IQ4_NL (include/strix/qwen_weight_packs.hpp `ple`), so the Strix packs (q8_0, q4_k) default
# to IQ4_NL; only the bf16 reference file keeps the release BF16 values. --ple-type overrides (judged by gate v2).
# The legacy dense override applies to block projections and shared experts.
# Embedding, output head and the MTP sidecar keep the selected legacy pack's formats.
DENSE_BF16_RE = re.compile(r"^blk\.\d+\.(hc_(attn|ffn)_(down|up|inject)|attn_(qkv|gate|q|k|v|output)|ssm_(out|alpha|beta)"
                           r"|ffn_(gate|up|down)_shexp)\.weight$")
PLE_TYPES = {"bf16": GGML_BF16, "q5_1": GGML_Q5_1, "q8_0": GGML_Q8_0, "iq4_nl": GGML_IQ4_NL}
PLE_DEFAULT = {"bf16": "bf16", "q8_0": "iq4_nl", "q4_k": "iq4_nl", "h32_iq4_nl": "bf16", "mixpack": "q5_1"}
U32, I32, F32, BOOL, STR, ARR, U64 = base.U32, base.I32, base.F32, base.BOOL, base.STR, base.ARR, base.U64
ARCH = "qwen4exp"
LM = "model.language_model."
PLE_PROJECTION_PACK = "turbo:qwen4-ple-proj-q8-v1"
PLE_PROJECTIONS = ("key", "value")


class Refused(Exception):
    pass


# The names here classify stored tensors after the model's layout transforms.
MATRIX_TYPES = (GGML_BF16, GGML_Q8_0)
EXPERT_TYPES = MATRIX_TYPES + (GGML_Q4_K, GGML_Q5_K, GGML_Q6_K, GGML_IQ4_NL)
RECIPE_TYPES = {"dense": MATRIX_TYPES, "embedding_head": MATRIX_TYPES, "hc": MATRIX_TYPES,
                "hc_output": MATRIX_TYPES, "indexer": MATRIX_TYPES, "ple_proj": MATRIX_TYPES,
                "ple_table": tuple(PLE_TYPES.values()), "expert_gate_up": EXPERT_TYPES,
                "expert_down": EXPERT_TYPES + (GGML_Q5_1,), "aux": (GGML_F32,)}
TYPE_IDS = {name: gtype for gtype, name in TYPE_NAMES.items()}


@dataclass
class Recipe:
    id: str
    formats: dict[str, int]
    copies: dict[str, tuple[int, tuple[int, ...]]]


def _unique_keys(items):
    result = {}
    for key, value in items:
        if key in result:
            raise Refused("recipe repeats " + key)
        result[key] = value
    return result


def read_recipe(path):
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f, object_pairs_hook=_unique_keys)
    except (OSError, ValueError) as e:
        raise Refused("recipe %s: %s" % (path, e)) from e
    if (not isinstance(data, dict) or set(data) != {"version", "id", "formats"}
            or type(data["version"]) is not int or data["version"] != 1):
        raise Refused("recipe needs version 1, id and formats")
    pack_id, formats = data["id"], data["formats"]
    if not isinstance(pack_id, str) or not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)+", pack_id):
        raise Refused("invalid recipe id")
    if not isinstance(formats, dict) or set(formats) != set(RECIPE_TYPES):
        raise Refused("recipe formats must name exactly " + ", ".join(RECIPE_TYPES))

    def type_id(cls, name):
        if not isinstance(name, str) or TYPE_IDS.get(name) not in RECIPE_TYPES[cls]:
            raise Refused("recipe %s cannot store %r" % (cls, name))
        return TYPE_IDS[name]

    resolved, copies = {}, {}
    for cls, rule in formats.items():
        if isinstance(rule, str):
            resolved[cls] = type_id(cls, rule)
            continue
        if cls not in ("expert_gate_up", "expert_down") or not isinstance(rule, dict):
            raise Refused("recipe %s needs a format name" % cls)
        allowed = rule.get("copy")
        if not isinstance(allowed, list) or not allowed:
            raise Refused("recipe %s needs a nonempty copy format list" % cls)
        allowed = tuple(type_id(cls, name) for name in allowed)
        if set(rule) == {"copy"}:
            first = 0
            resolved[cls] = allowed[0]  # replaced by the verified source type before sizing
        elif set(rule) == {"format", "copy", "copy_from_block"}:
            first = rule["copy_from_block"]
            if type(first) is not int or first < 1:
                raise Refused("recipe %s copy_from_block must be a positive integer" % cls)
            resolved[cls] = type_id(cls, rule["format"])
        else:
            raise Refused("recipe %s copy rule needs copy, or format + copy + copy_from_block" % cls)
        copies[cls] = (first, allowed)
    return Recipe(pack_id, resolved, copies)


# ----------------------------------------------------------------------------- config
def text_config(hf_dir):
    cfg = json.load(open(os.path.join(hf_dir, "config.json"), encoding="utf-8"))
    tc = cfg.get("text_config", cfg)
    need = ["hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "head_dim",
            "linear_num_key_heads", "linear_num_value_heads", "linear_key_head_dim", "linear_value_head_dim",
            "linear_conv_kernel_dim", "num_experts", "num_experts_per_tok", "moe_intermediate_size",
            "shared_expert_intermediate_size", "hc_count", "hc_lowrank", "full_attention_interval", "vocab_size",
            "ple_layer_ids", "ngram_size", "heads_per_ngram", "ple_conv_kernel_size", "indexer_n_heads",
            "indexer_head_dim", "indexer_budget", "indexer_compress_ratio", "rms_norm_eps", "max_position_embeddings"]
    miss = [k for k in need if k not in tc]
    if miss:
        raise Refused("config.json text_config misses " + ", ".join(miss))
    if tc.get("output_gate_type", "sigmoid") != "sigmoid" or tc.get("hidden_act", "silu") != "silu":
        raise Refused("only the sigmoid output gate and SiLU experts are mapped")
    if tc.get("mtp_use_dedicated_embeddings"):
        raise Refused("dedicated MTP embeddings are not mapped")
    return tc


def layer_kinds(tc):
    lt = tc.get("layer_types")
    n, iv = tc["num_hidden_layers"], tc["full_attention_interval"]
    kinds = ["attn" if (i + 1) % iv == 0 else "gdn" for i in range(n)]
    if lt is not None and [("attn" if t == "full_attention" else "gdn") for t in lt] != kinds:
        raise Refused("layer_types is not the every-%d full attention cadence the engine runs" % iv)
    return kinds


def ple_layer(tc):
    """The release names the PLE module on the layer before the 1-based id of ple_layer_ids."""
    ids = tc["ple_layer_ids"]
    if len(ids) != 1:
        raise Refused("exactly one PLE layer is mapped")
    return ids[0] - 1


def rope_dims(tc):
    rp = tc.get("rope_parameters", {})
    frac = rp.get("partial_rotary_factor", tc.get("partial_rotary_factor", 1.0))
    return int(tc["head_dim"] * frac), float(rp.get("rope_theta", tc.get("rope_theta", 1e6)))


# ----------------------------------------------------------------------------- tensor plan
class Plan:
    """Ordered engine tensors: (name, shape, ggml type, producer of row chunks). Producers yield float32 / BF16 raw."""

    def __init__(self, st, pack, ple_type=None, dense_bf16=False, recipe=None, ple_proj_q8=False):
        ple_type = PLE_DEFAULT.get(pack, "bf16") if ple_type is None else ple_type
        if ple_type not in PLE_TYPES:
            raise Refused("unknown PLE table type " + str(ple_type))
        if ple_type != "bf16" and pack == "bf16":
            raise Refused("the bf16 reference file keeps the BF16 PLE table (%s refused)" % ple_type)
        if ple_proj_q8 and pack == "bf16":
            raise Refused("--ple-proj-q8 requires --pack q8_0 or q4_k")
        self.st, self.pack, self.items, self.used = st, pack, [], set()
        self.ple_proj_q8 = bool(ple_proj_q8)
        matrix = GGML_BF16 if pack == "bf16" else GGML_Q8_0
        experts = {"h32_iq4_nl": GGML_H32_IQ4_NL, "mixpack": GGML_Q4_K}.get(pack, matrix)
        # mixpack: Q6_K hyper-connection and full-attention matrices, Q4_K routed experts (gate, up and down).
        mixing = GGML_Q6_K if pack == "mixpack" else matrix
        self.dense_bf16 = bool(dense_bf16)
        self.formats = recipe.formats if recipe else {
            "dense": matrix, "embedding_head": matrix, "hc": mixing, "hc_output": mixing, "attn": mixing,
            "indexer": GGML_BF16, "ple_proj": GGML_Q8_0 if ple_proj_q8 else GGML_BF16,
            "ple_table": PLE_TYPES[ple_type], "expert_gate_up": GGML_Q4_K if pack == "q4_k" else experts,
            "expert_down": GGML_Q5_1 if pack == "q4_k" else experts, "aux": GGML_F32,
        }
        self.ple_type = TYPE_NAMES[self.formats["ple_table"]].lower()
        self.copies = recipe.copies if recipe else {}
        self.copy_types = {}

    def src(self, name):
        if name not in self.st.index:
            raise Refused("release tensor missing: " + name)
        self.used.add(name)
        return name

    def mat_type(self, cls="dense"):
        # Recipes without an "attn" class keep the attention projections in their dense format.
        return self.formats[cls] if cls in self.formats or cls != "attn" else self.formats["dense"]

    def expert_type(self, name, role):
        cls = "expert_down" if role == "down" else "expert_gate_up"
        if cls in self.copies:
            first, allowed = self.copies[cls]
            if int(name.split(".")[1]) >= first:
                self.copy_types[name] = allowed
        return self.formats[cls]

    def add(self, name, shape, gtype, producer):
        if self.dense_bf16 and gtype == GGML_Q8_0 and DENSE_BF16_RE.match(name):
            gtype = GGML_BF16
        self.items.append((name, tuple(int(x) for x in shape), gtype, producer))

    # whole-tensor helpers ---------------------------------------------------
    def read(self, name):
        return self.st.read(self.src(name))

    def matrix(self, out, name, rows=None, cls="dense"):
        """2-D weight [out, in] (optionally a row selection) as BF16 or Q8_0."""
        src = self.src(name)
        shape = self.st.shape(src)
        n_rows = shape[0] if rows is None else len(rows)
        step = 16384

        def prod():
            if rows is not None:
                yield self.st.read(src)[rows]
                return
            for r0 in range(0, n_rows, step):
                yield self.st.read(src, r0, min(n_rows, r0 + step))
        self.add(out, (n_rows,) + tuple(shape[1:]), self.mat_type(cls), prod)

    def gain(self, out, name, plus_one=False, perm=None):
        """1-D gain / bias as F32 (+1: the release stores zero-centred RMSNorm gains, the engine multiplies by w)."""
        src = self.src(name)

        def prod():
            v = base.as_f32(self.st.read(src)).reshape(-1).astype(np.float32)
            if perm is not None:
                v = v[perm]
            return [v + np.float32(1) if plus_one else v]
        self.add(out, (int(np.prod(self.st.shape(src))),), self.formats["aux"], prod)


def tiled(tc):
    k, v, d = tc["linear_num_key_heads"], tc["linear_num_value_heads"], tc["linear_value_head_dim"]
    if v % k:
        raise Refused("value heads not a multiple of key heads")
    perm = base.tiled_perm(v, k)
    return perm, base.block_rows(perm, d)


def add_hc(p, out, s, inject=True, cls="hc"):
    p.gain(out + "_norm.weight", s + ".hc_norm.weight", plus_one=True)
    p.matrix(out + "_down.weight", s + ".input_mix_weight_down.weight", cls=cls)
    p.matrix(out + "_up.weight", s + ".input_mix_weight_up.weight", cls=cls)
    if inject:
        p.matrix(out + "_inject.weight", s + ".block_inject_weight.weight", cls=cls)


def add_moe(p, blk, src, tc):
    e, ff, h = tc["num_experts"], tc["moe_intermediate_size"], tc["hidden_size"]
    gu, dn = p.src(src + "mlp.experts.gate_up_proj"), p.src(src + "mlp.experts.down_proj")
    if p.st.shape(gu) != (e, 2 * ff, h) or p.st.shape(dn) != (e, h, ff):
        raise Refused("%s: expert shapes %s %s" % (src, p.st.shape(gu), p.st.shape(dn)))
    router = p.src(src + "mlp.gate.weight")
    p.add(blk + "ffn_gate_inp.weight", (e, h), GGML_F32, lambda: [p.st.read(router)])
    # gate_up_proj rows: [gate (ff) | up (ff)] per expert (checked against the published Q8_0 sidecar).
    p.add(blk + "ffn_gate_exps.weight", (e, ff, h), p.expert_type(blk + "ffn_gate_exps.weight", "gate"),
          lambda: (p.st.read(gu, i, i + 1)[0, :ff] for i in range(e)))
    p.add(blk + "ffn_up_exps.weight", (e, ff, h), p.expert_type(blk + "ffn_up_exps.weight", "up"),
          lambda: (p.st.read(gu, i, i + 1)[0, ff:] for i in range(e)))
    p.add(blk + "ffn_down_exps.weight", (e, h, ff), p.expert_type(blk + "ffn_down_exps.weight", "down"), lambda: (p.st.read(dn, i, i + 1)[0] for i in range(e)))
    p.matrix(blk + "ffn_gate_shexp.weight", src + "mlp.shared_expert.gate_proj.weight")
    p.matrix(blk + "ffn_up_shexp.weight", src + "mlp.shared_expert.up_proj.weight")
    p.matrix(blk + "ffn_down_shexp.weight", src + "mlp.shared_expert.down_proj.weight")
    p.gain(blk + "ffn_gate_inp_shexp.weight", src + "mlp.shared_expert_gate.weight")


def add_attention(p, blk, src, tc):
    a = src + "self_attn."
    p.matrix(blk + "attn_q.weight", a + "q_proj.weight", cls="attn")  # per head [q | gate]
    p.matrix(blk + "attn_k.weight", a + "k_proj.weight", cls="attn")
    p.matrix(blk + "attn_v.weight", a + "v_proj.weight", cls="attn")
    p.matrix(blk + "attn_output.weight", a + "o_proj.weight", cls="attn")
    p.gain(blk + "attn_q_norm.weight", a + "q_norm.weight", plus_one=True)
    p.gain(blk + "attn_k_norm.weight", a + "k_norm.weight", plus_one=True)
    qk = p.src(a + "indexer.index_qk_proj.weight")
    nq = tc["indexer_n_heads"] * tc["indexer_head_dim"]
    nk = tc.get("indexer_kv_heads", 1) * tc["indexer_head_dim"]
    if p.st.shape(qk)[0] != nq + nk:
        raise Refused("%s: indexer rows %d != %d + %d" % (qk, p.st.shape(qk)[0], nq, nk))
    # index_qk_proj rows: [q (heads x dim) | k (dim)].
    p.add(blk + "indexer.q_proj.weight", (nq, tc["hidden_size"]), p.mat_type("indexer"), lambda: [p.st.read(qk, 0, nq)])
    p.add(blk + "indexer.k_proj.weight", (nk, tc["hidden_size"]), p.mat_type("indexer"), lambda: [p.st.read(qk, nq, nq + nk)])
    p.gain(blk + "indexer.q_norm.weight", a + "indexer.q_layernorm.weight", plus_one=True)
    p.gain(blk + "indexer.k_norm.weight", a + "indexer.k_layernorm.weight", plus_one=True)


def add_gdn(p, blk, src, tc):
    g = src + "linear_attn."
    perm, vrows = tiled(tc)
    qk_rows = 2 * tc["linear_num_key_heads"] * tc["linear_key_head_dim"]
    qkv_rows = np.concatenate([np.arange(qk_rows), qk_rows + vrows])
    p.matrix(blk + "attn_qkv.weight", g + "in_proj_qkv.weight", rows=qkv_rows)
    p.matrix(blk + "attn_gate.weight", g + "in_proj_z.weight", rows=vrows)
    p.matrix(blk + "ssm_beta.weight", g + "in_proj_b.weight", rows=perm)
    p.matrix(blk + "ssm_alpha.weight", g + "in_proj_a.weight", rows=perm)
    conv = p.src(g + "conv1d.weight")
    p.add(blk + "ssm_conv1d.weight", (len(qkv_rows), tc["linear_conv_kernel_dim"]), GGML_F32,
          lambda: [base.as_f32(p.st.read(conv))[:, 0, :][qkv_rows]])
    alog = p.src(g + "A_log")
    # ssm_a = -exp(A_log), computed in float64 and rounded once to float32. Deliberate: 7 tensors then differ by 1 ulp
    # from the third-party Q8_0 file (which rounds through float32); ours is the correctly rounded value, keep it.
    p.add(blk + "ssm_a", (len(perm),), GGML_F32,
          lambda: [(-np.exp(base.as_f32(p.st.read(alog)).astype(np.float64))).astype(np.float32)[perm]])
    p.gain(blk + "ssm_dt.bias", g + "dt_bias", perm=perm)
    p.gain(blk + "ssm_norm.weight", g + "norm.weight")  # gated-norm gain is stored as used (no +1)
    out = p.src(g + "out_proj.weight")
    p.add(blk + "ssm_out.weight", (tc["hidden_size"], len(vrows)), p.mat_type(), lambda: [p.st.read(out)[:, vrows]])


def add_ple(p, blk, src, tc):
    x = src + "ple."
    for role in PLE_PROJECTIONS:
        p.matrix(blk + f"ple_{role}.weight", x + f"{role}_proj.weight", cls="ple_proj")
    for n in ("norm_key", "norm_query", "norm_conv"):
        p.gain(blk + "ple_%s.weight" % n, x + n + ".weight", plus_one=True)
    conv = p.src(x + "conv1d.weight")
    p.add(blk + "ple_conv1d.weight", (p.st.shape(conv)[0], p.st.shape(conv)[2]), GGML_F32,
          lambda: [base.as_f32(p.st.read(conv))[:, 0, :]])


def ple_table(p, src):
    pre = src + "ple.ple_embedding.ngram_embedding.shard_"
    shards = sorted((int(m.group(1)), k) for k in p.st.index
                    for m in [re.fullmatch(re.escape(pre) + r"(\d+)\.weight", k)] if m)
    if not shards or [i for i, _ in shards] != list(range(len(shards))):
        raise Refused("PLE n-gram shards are not 0..N-1")
    names = [p.src(k) for _, k in shards]
    rows = sum(p.st.shape(k)[0] for k in names)
    dim = p.st.shape(names[0])[1]
    chunk = 1 << 18

    def prod():
        for k in names:
            n = p.st.shape(k)[0]
            for r0 in range(0, n, chunk):
                yield p.st.read(k, r0, min(n, r0 + chunk))
    p.add("per_layer_token_embd.weight", (rows, dim), p.formats["ple_table"], prod)
    return rows, dim


def ple_meta(p, src):
    e = src + "ple.ple_embedding."
    out = {}
    for n in ("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes"):
        path, dt, shape, s, t = p.st.index[p.src(e + n)]
        if dt != "I64":
            raise Refused(e + n + " is not I64")
        with open(path, "rb") as f:
            f.seek(s)
            out[n] = np.frombuffer(f.read(t - s), dtype=np.int64).tolist()
    return out


# ----------------------------------------------------------------------------- metadata
def add_meta(g, tc, tok, blocks, nextn, ple):
    pfx = ARCH + "."
    rot, theta = rope_dims(tc)
    n = tc["num_hidden_layers"]
    kinds = layer_kinds(tc) + (["attn"] * nextn)
    g.kv("general.architecture", STR, ARCH)
    g.kv("general.name", STR, "Qwen4-35B-A3B")
    g.kv("general.source", STR, "official BF16 release, converted by tools/qwen4/convert.py")
    u = lambda k, v: g.kv(pfx + k, U32, int(v))  # noqa: E731
    u("vocab_size", tc["vocab_size"])
    u("block_count", blocks)
    u("context_length", tc["max_position_embeddings"])
    u("embedding_length", tc["hidden_size"])
    u("attention.head_count", tc["num_attention_heads"])
    u("attention.head_count_kv", tc["num_key_value_heads"])
    u("attention.key_length", tc["head_dim"])
    u("attention.value_length", tc["head_dim"])
    u("attention.full_attention_interval", tc["full_attention_interval"])
    u("full_attention_interval", tc["full_attention_interval"])
    u("rope.dimension_count", rot)
    g.kv(pfx + "rope.freq_base", F32, theta)
    g.kv(pfx + "attention.layer_norm_rms_epsilon", F32, float(tc["rms_norm_eps"]))
    u("expert_count", tc["num_experts"])
    u("expert_used_count", tc["num_experts_per_tok"])
    u("expert_feed_forward_length", tc["moe_intermediate_size"])
    u("expert_shared_feed_forward_length", tc["shared_expert_intermediate_size"])
    u("nextn_predict_layers", nextn)
    if nextn:
        # sidecar header keys of the engine's MTP binding (shared target tensors, attention.indexer.* names)
        g.kv(pfx + "nextn_shared_target_tensors", BOOL, True)
        u("attention.indexer.head_count", tc["indexer_n_heads"])
        u("attention.indexer.key_length", tc["indexer_head_dim"])
        u("attention.indexer.top_k", tc["indexer_budget"])
    u("ssm.conv_kernel", tc["linear_conv_kernel_dim"])
    u("ssm.state_size", tc["linear_key_head_dim"])
    u("ssm.group_count", tc["linear_num_key_heads"])
    u("ssm.time_step_rank", tc["linear_num_value_heads"])
    u("ssm.inner_size", tc["linear_num_value_heads"] * tc["linear_value_head_dim"])
    g.kv(pfx + "attention.recurrent_layers", ARR, (BOOL, [k == "gdn" for k in kinds[:blocks]]))
    u("hyper_connection.count", tc["hc_count"])
    u("hyper_connection.low_rank", tc["hc_lowrank"])
    u("indexer.head_count", tc["indexer_n_heads"])
    u("indexer.head_count_kv", tc.get("indexer_kv_heads", 1))
    u("indexer.head_dim", tc["indexer_head_dim"])
    u("indexer.top_k", tc["indexer_budget"])
    u("indexer.compress_ratio", tc["indexer_compress_ratio"])
    g.kv(pfx + "attention.compress_ratios", ARR,
         (I32, [tc["indexer_compress_ratio"] if k == "attn" else 0 for k in kinds[:blocks]]))
    if ple:
        g.kv(pfx + "ple.layers", ARR, (I32, [ple["layer"]]))
        u("ple.ngram_size", tc["ngram_size"])
        u("ple.heads_per_ngram", tc["heads_per_ngram"])
        u("ple.conv_kernel", tc["ple_conv_kernel_size"])
        u("ple.eos_token_id", tc["eos_token_id"])
        u("embedding_length_per_layer_input", ple["dim"])
        g.kv(pfx + "ple.layer_multipliers", ARR, (U64, ple["layer_multipliers"]))
        g.kv(pfx + "ple.head_offsets", ARR, (U64, ple["ngram_heads_offsets"]))
        g.kv(pfx + "ple.head_vocab_sizes", ARR, (U64, ple["ngram_heads_vocab_sizes"]))
    g.kv("tokenizer.ggml.model", STR, "gpt2")
    g.kv("tokenizer.ggml.pre", STR, tok["pre"])
    g.kv("tokenizer.ggml.tokens", ARR, (STR, tok["tokens"]))
    g.kv("tokenizer.ggml.token_type", ARR, (I32, tok["token_type"]))
    g.kv("tokenizer.ggml.merges", ARR, (STR, tok["merges"]))
    if tok["eos"] is not None:
        g.kv("tokenizer.ggml.eos_token_id", U32, tok["eos"])
    if tok["pad"] is not None:
        g.kv("tokenizer.ggml.padding_token_id", U32, tok["pad"])
    g.kv("tokenizer.ggml.add_bos_token", BOOL, False)
    if tok.get("chat_template"):
        g.kv("tokenizer.chat_template", STR, tok["chat_template"])


def _kv_u64_array_patch():
    """The shared writer packs integer arrays as I32/U32/F32; the PLE multipliers need U64 (values > 2^32)."""
    orig = base._kv

    def kv(key, typ, val):
        if typ == ARR and val[0] == U64:
            items = val[1]
            import struct
            return base._s(key) + struct.pack("<I", ARR) + struct.pack("<IQ", U64, len(items)) + \
                struct.pack("<%dQ" % len(items), *items)
        if typ == ARR and val[0] == BOOL:
            import struct
            items = val[1]
            return base._s(key) + struct.pack("<I", ARR) + struct.pack("<IQ", BOOL, len(items)) + \
                bytes(1 if x else 0 for x in items)
        return orig(key, typ, val)
    return kv


JOBS = 1
_POOL = None


def _rows_parallel(fn):
    """fn over row slices in worker processes; rows are independent blocks, so the bytes are those of fn(x)."""
    def run(x):
        global _POOL
        if JOBS <= 1 or x.shape[0] < 2 * JOBS:
            return fn(x)
        if _POOL is None:
            from concurrent.futures import ProcessPoolExecutor
            _POOL = ProcessPoolExecutor(JOBS)
        return b"".join(_POOL.map(fn, np.array_split(x, JOBS)))
    return run


def _shutdown_pool():
    global _POOL
    if _POOL is not None:
        _POOL.shutdown()
        _POOL = None


class Raw(bytes):
    """A chunk already in the tensor's stored format (copied from a reused pack)."""


def gguf_index(path):
    """name -> (ggml type, torch-order shape, absolute byte offset) of a GGUF file (header only)."""
    with open(path, "rb") as f:
        data = f.read(1 << 26)
    pos = [4]

    def take(fmt):
        v = base.struct.unpack_from("<" + fmt, data, pos[0])
        pos[0] += base.struct.calcsize("<" + fmt)
        return v[0]

    def s():
        n = take("Q")
        pos[0] += n
        return data[pos[0] - n:pos[0]].decode("utf-8")
    scal = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

    def val(t):
        if t == 8:
            return s()
        if t == 9:
            et, n = take("I"), take("Q")
            return [val(et) for _ in range(n)]
        return take(scal[t])
    if data[:4] != b"GGUF":
        raise Refused("not a GGUF file: " + path)
    _, nt, nkv = take("I"), take("Q"), take("Q")
    for _ in range(nkv):
        s()
        val(take("I"))
    rows = []
    for _ in range(nt):
        name = s()
        ne = [take("Q") for _ in range(take("I"))]
        rows.append((name, take("I"), tuple(reversed(ne)), take("Q")))
    start = (pos[0] + base.ALIGN - 1) // base.ALIGN * base.ALIGN
    return {n: (t, sh, start + o) for n, t, sh, o in rows}


def reuse_from(p, path, exclude=()):
    """Plan items whose name, type and shape equal a tensor of `path` copy its stored bytes instead of re-quantizing
    (the same deterministic quantizers wrote them). Q8_0 GDN tensors may also be reused across the two layouts.
    Returns the reused names."""
    idx, reused = gguf_index(path), []
    for i, (name, shape, gtype, prod) in enumerate(p.items):
        hit = idx.get(name)
        if name in exclude or not hit or tuple(hit[1]) != tuple(shape):
            continue
        source_type, _, offset = hit
        permute = None
        if source_type != gtype:
            if ({source_type, gtype} != {GGML_Q8_0, q8_planes4.GGUF_TYPE} or
                    not GDN_PLANES4_NAME.fullmatch(name)):
                continue
            permute = q8_planes4.pack_chunks if gtype == q8_planes4.GGUF_TYPE else q8_planes4.unpack_chunks

        def copy(off=offset, n=nbytes(shape, source_type)):
            with open(path, "rb") as f:
                f.seek(off)
                while n:
                    b = f.read(min(n, 1 << 26))
                    if not b:
                        raise Refused("reused pack is truncated: " + path)
                    n -= len(b)
                    yield Raw(b)
        produce = copy
        if permute:
            def produce(copy=copy, width=shape[-1], permute=permute):
                return (Raw(chunk) for chunk in permute(copy(), width))
        p.items[i] = (name, shape, gtype, produce)
        reused.append(name)
    return reused


RAISE_TYPES = {"q5_k": GGML_Q5_K, "q6_k": GGML_Q6_K, "q8_0": GGML_Q8_0}
RAISE_ROLES = {"gate_up": ("gate", "up"), "down": ("down",)}


def parse_expert_raise(text, blocks=None):
    """--expert-raise ROLE:TYPE[@LO-HI][,..] -> ((role, ggml type, layers), ..); ROLE gate_up | down, TYPE q5_k |
    q6_k | q8_0, no range = every block (blocks = their count)."""
    out = []
    for term in (t for t in text.split(",") if t):
        m = re.fullmatch(r"(gate_up|down):(q5_k|q6_k|q8_0)(?:@(\d+)-(\d+))?", term)
        if not m:
            raise Refused("--expert-raise term %r: ROLE:TYPE[@LO-HI], ROLE gate_up|down, TYPE q5_k|q6_k|q8_0" % term)
        if m.group(3) is None and blocks is None:
            raise Refused("--expert-raise %r needs a block range here" % term)
        lo, hi = (int(m.group(3)), int(m.group(4))) if m.group(3) is not None else (0, blocks - 1)
        if lo > hi:
            raise Refused("--expert-raise term %r: empty block range" % term)
        out.append((m.group(1), RAISE_TYPES[m.group(2)], tuple(range(lo, hi + 1))))
    return tuple(out)


def expert_raise(p, raises):
    """Store routed expert roles of chosen blocks at a higher type quantized from the release: (role, ggml type,
    layers) per raise; role gate_up keeps gate == up (one type, the decode gate/up kernels need it). Q8_0 of whole
    blocks is the few-block raise a gate window attributes its loss to (tools/qwen4/expert_attr.py); Q5_K / Q6_K of a
    role in every block is the broad raise. Returns {name: type name} of the changed tensors."""
    want = {}
    for role, gtype, layers in raises:
        for layer in layers:
            for r in RAISE_ROLES[role]:
                name = "blk.%d.ffn_%s_exps.weight" % (layer, r)
                if name in want:
                    raise Refused("expert raise: %s named twice" % name)
                want[name] = gtype
    names = {}
    for i, (name, shape, gtype, prod) in enumerate(p.items):
        if name in want:
            p.items[i] = (name, shape, want[name], prod)
            names[name] = TYPE_NAMES[want[name]]
    missing = sorted({int(n.split(".")[1]) for n in want if n not in names})
    if missing:
        raise Refused("expert raise: no routed experts in block(s) %s" % missing)
    return names


def expert_q8_0(p, layers):
    """--q8-expert-layers: every routed expert of blocks `layers` as Q8_0 from the release. Returns the names."""
    try:
        return list(expert_raise(p, [(role, GGML_Q8_0, tuple(layers)) for role in RAISE_ROLES]))
    except Refused as e:
        raise Refused("--q8-expert-layers: " + str(e).split(": ", 1)[1])


def take_from(p, paths, pattern=None, allowed_types=None):
    """Plan items whose name matches `pattern` are copied byte for byte from the (possibly multi-part) GGUF `paths`
    with THAT file's stored type (e.g. a published pack's imatrix experts next to our Q8_0 dense tensors). Every match
    must exist there with the same torch-order shape and lie inside its file; the rest of the plan is unchanged.
    Returns [(name, type name, source path)]."""
    idx = {}
    for path in paths:
        size = os.path.getsize(path)
        for name, (gtype, shape, off) in gguf_index(path).items():
            if name in idx:
                raise Refused("--take-from: %s appears in two parts" % name)
            idx[name] = (gtype, tuple(shape), off, path, size)
    selected = allowed_types.__contains__ if allowed_types is not None else re.compile(pattern).search
    taken = []
    for i, (name, shape, gtype, prod) in enumerate(p.items):
        if not selected(name):
            continue
        if p.dense_bf16 and DENSE_BF16_RE.match(name):
            raise Refused("--take-from: %s is a --dense-bf16 matrix (it would keep the source type)" % name)
        hit = idx.get(name)
        if hit is None:
            raise Refused("--take-from: %s is not in %s" % (name, ", ".join(paths)))
        src_type, src_shape, off, path, size = hit
        if src_type == q8_planes4.GGUF_TYPE and not GDN_PLANES4_NAME.fullmatch(name):
            raise Refused("--take-from: planes4 requires a GDN projection: " + name)
        if src_type == GGML_H32_IQ4_NL:
            raise Refused("--take-from: H32 experts require --pack h32_iq4_nl (use --reuse for H32 tensors)")
        if src_shape != tuple(shape):
            raise Refused("--take-from: %s shape %s, the plan has %s" % (name, src_shape, tuple(shape)))
        if src_type not in TYPE_NAMES:
            raise Refused("--take-from: %s has ggml type %d (not readable by this writer)" % (name, src_type))
        if allowed_types is not None and src_type not in allowed_types[name]:
            raise Refused("recipe source %s: %s needs one of %s, got %s" % (
                path, name, ", ".join(TYPE_NAMES[t] for t in allowed_types[name]), TYPE_NAMES[src_type]))
        n = nbytes(shape, src_type)
        if off + n > size:
            raise Refused("--take-from: %s runs past the end of %s" % (name, path))

        def copy(off=off, n=n, path=path):
            with open(path, "rb") as f:
                f.seek(off)
                while n:
                    b = f.read(min(n, 1 << 26))
                    if not b:
                        raise Refused("taken pack is truncated: " + path)
                    n -= len(b)
                    yield Raw(b)
        p.items[i] = (name, shape, src_type, copy)
        taken.append((name, TYPE_NAMES[src_type], os.path.abspath(path)))
    if not taken:
        raise Refused("--take %r matches no tensor of the plan" % pattern)
    return taken


def _gguf_layout(src):
    """GGUF v3 header of `src`: (raw key/value bytes, key count, key names, [[name, ne, type, data-relative offset]],
    absolute data start)."""
    import struct
    with open(src, "rb") as f:
        head = f.read(1 << 26)
    pos = [4]

    def take(fmt):
        v = struct.unpack_from("<" + fmt, head, pos[0])
        pos[0] += struct.calcsize("<" + fmt)
        return v[0]

    def skip_s():
        n = take("Q")
        pos[0] += n
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

    def skip_val(t):
        if t == 8:
            skip_s()
        elif t == 9:
            et, n = take("I"), take("Q")
            for _ in range(n):
                skip_val(et)
        else:
            pos[0] += sizes[t]
    if head[:4] != b"GGUF" or take("I") != 3:
        raise Refused("not a GGUF v3 file: " + src)
    nt, nkv = take("Q"), take("Q")
    kv0 = pos[0]
    keys = []
    for _ in range(nkv):
        n = take("Q")
        keys.append(head[pos[0]:pos[0] + n].decode("utf-8"))
        pos[0] += n
        skip_val(take("I"))
    kv_raw = head[kv0:pos[0]]
    infos = []
    for _ in range(nt):
        n = take("Q")
        name = head[pos[0]:pos[0] + n].decode("utf-8")
        pos[0] += n
        ne = [take("Q") for _ in range(take("I"))]
        infos.append([name, ne, take("I"), take("Q")])
    return kv_raw, nkv, keys, infos, (pos[0] + base.ALIGN - 1) // base.ALIGN * base.ALIGN


def _gguf_header(kv_raw, nkv, plan):
    """GGUF v3 header bytes for key/values `kv_raw` and tensor infos (name, ne, type, data-relative offset)."""
    import struct
    hdr = b"GGUF" + struct.pack("<IQQ", 3, len(plan), nkv) + kv_raw
    for name, ne, gt, o in plan:
        hdr += base._s(name) + struct.pack("<I", len(ne)) + struct.pack("<%dQ" % len(ne), *ne) + struct.pack("<IQ", gt, o)
    return hdr + b"\0" * ((-len(hdr)) % base.ALIGN)


def _read_exact(f, n, what):
    b = f.read(n)
    if len(b) != n:
        raise Refused("%s is truncated" % what)
    return b


def _requant(gt):
    """The converter's quantizer for a stored type (None: not re-derivable from BF16 here)."""
    return base.quant_q8_0 if gt == GGML_Q8_0 else Writer.quantizers.get(gt)


EXPERT_NAME_RE = re.compile(r"^blk\.\d+\.ffn_(gate|up|down)_exps\.weight$")


def repack_h32(src, template, out, check_dense=True):
    """OUT = TEMPLATE (a q8_0 / q4_k pack of one checkpoint) with every routed expert re-stored in the H32 IQ4_NL
    basis, quantized once from the BF16 experts of SRC (a --pack bf16 file of the same checkpoint; its PLE table may be
    re-stored). The header key/values and every other tensor are TEMPLATE's bytes; strix.expert_basis is appended as
    convert() writes it, so a template written by convert() gives the bytes of convert(--pack h32_iq4_nl) with the
    template's --ple-type (tested). It needs no release. check_dense: every copied tensor must equal SRC's tensor
    (same type) or SRC's BF16 values quantized to its type (Q8_0), so the pack provably carries one checkpoint.
    Returns the receipt with the file sha256 and a per-tensor manifest (name, shape, type, bytes, sha256)."""
    kv_raw, nkv, keys, infos, data0 = _gguf_layout(template)
    if "strix.expert_basis" in keys or any(gt == GGML_H32_IQ4_NL for _, _, gt, _ in infos):
        raise Refused("--repack-h32 template already carries H32 experts: " + template)
    _, _, _, sinfos, sdata0 = _gguf_layout(src)
    sidx = {name: (ne, gt, sdata0 + rel) for name, ne, gt, rel in sinfos}
    kv_raw += base._kv("strix.expert_basis", STR, H32_EXPERT_BASIS)  # appended last, as write() does
    plan, off, experts = [], 0, 0
    for name, ne, gt, rel in infos:
        hit = sidx.get(name)
        if hit is None or list(hit[0]) != list(ne):
            raise Refused("--repack-h32: %s missing in %s or another shape" % (name, src))
        expert = bool(EXPERT_NAME_RE.match(name))
        if expert and hit[1] != GGML_BF16:
            raise Refused("--repack-h32: %s in %s is %s, BF16 experts are required" % (
                name, src, TYPE_NAMES.get(hit[1], hit[1])))
        if not expert and check_dense and hit[1] != gt and not (hit[1] == GGML_BF16 and _requant(gt)):
            raise Refused("--repack-h32: %s is %s in the template and %s in the source (not verifiable)" % (
                name, TYPE_NAMES.get(gt, gt), TYPE_NAMES.get(hit[1], hit[1])))
        new_gt = GGML_H32_IQ4_NL if expert else gt
        shape = tuple(reversed(ne))
        experts += expert
        plan.append((name, ne, gt, new_gt, data0 + rel, nbytes(shape, gt), nbytes(shape, new_gt), off, hit))
        off += (nbytes(shape, new_gt) + base.ALIGN - 1) // base.ALIGN * base.ALIGN
    if not experts:
        raise Refused("--repack-h32: no routed expert tensor in " + template)
    hdr = _gguf_header(kv_raw, nkv + 1, [(n, ne, ngt, o) for n, ne, _, ngt, _, _, _, o, _ in plan])
    filehash, manifest, verified = hashlib.sha256(), [], {"equal": 0}
    with open(template, "rb") as ft, open(src, "rb") as fs, open(out, "wb") as fo:
        def emit(b, th=None):
            fo.write(b)
            filehash.update(b)
            if th is not None:
                th.update(b)
        emit(hdr)
        for name, ne, gt, new_gt, at, nb_old, nb_new, _, (_, sgt, sat) in plan:
            th, done = hashlib.sha256(), 0
            width, rows = ne[0], int(np.prod(ne[1:]))
            step = max(1, (1 << 24) // width)
            fs.seek(sat)
            if new_gt == GGML_H32_IQ4_NL:
                for r0 in range(0, rows, step):
                    n = min(rows, r0 + step) - r0
                    raw = np.frombuffer(_read_exact(fs, n * width * 2, src), dtype=np.uint16).reshape(n, width)
                    b = ggml_ref_quant.quant_h32_iq4_nl(base.as_f32(raw))
                    emit(b, th)
                    done += len(b)
            else:
                ft.seek(at)
                row_bytes = nb_old // rows
                for r0 in range(0, rows, step):
                    n = min(rows, r0 + step) - r0
                    b = _read_exact(ft, n * row_bytes, template)
                    if check_dense:
                        if sgt == gt:
                            same = _read_exact(fs, len(b), src) == b
                        else:
                            sraw = np.frombuffer(_read_exact(fs, n * width * 2, src), dtype=np.uint16).reshape(n, width)
                            same = _requant(gt)(base.as_f32(sraw)) == b
                        if not same:
                            raise Refused("--repack-h32: %s rows %d.. of the template differ from the source" % (name, r0))
                    emit(b, th)
                    done += len(b)
                if check_dense:
                    key = "equal" if sgt == gt else TYPE_NAMES[gt].lower() + "_of_bf16"
                    verified[key] = verified.get(key, 0) + 1
            if done != nb_new:
                raise RuntimeError("%s: wrote %d bytes, planned %d" % (name, done, nb_new))
            emit(b"\0" * (-nb_new % base.ALIGN))
            manifest.append({"name": name, "shape": list(reversed(ne)), "type": TYPE_NAMES.get(new_gt, str(new_gt)),
                             "bytes": nb_new, "sha256": th.hexdigest()})
    return {"tool": "tools/qwen4/convert.py --repack-h32", "source": os.path.abspath(src),
            "template": os.path.abspath(template), "path": out, "expert_basis": H32_EXPERT_BASIS,
            "tensors": len(plan), "h32_experts": experts, "bytes": sum(p_[6] for p_ in plan),
            "dense_verified": verified if check_dense else None, "sha256": filehash.hexdigest(), "manifest": manifest}


PLE_TABLE = "per_layer_token_embd.weight"


def _ple_quantizer(gt):
    """The converter's row quantizer of a PLE table type and whether its row slices may run on worker threads. Rows
    are independent blocks, so slices give the bytes of one call. numpy releases the GIL in the Q8_0 / Q5_1 passes;
    IQ4_NL runs its own compiled loop (threads = --jobs), so its slices stay sequential."""
    if gt == GGML_Q8_0:
        return base.quant_q8_0, True
    if gt == GGML_Q5_1:
        return ggml_ref_quant.quant_q5_1, True
    return Writer.quantizers[gt], False


def _ple_dequantizer(gt):
    return {GGML_Q8_0: ggml_ref_quant.dequant_q8_0, GGML_Q5_1: ggml_ref_quant.dequant_q5_1,
            GGML_IQ4_NL: ggml_ref_quant.dequant_iq4_nl}[gt]


def _gguf_meta(path, wanted):
    """Values of the header keys in `wanted` (missing keys are absent from the result)."""
    import struct
    with open(path, "rb") as f:
        head = f.read(1 << 26)
    pos = [4]

    def take(fmt):
        v = struct.unpack_from("<" + fmt, head, pos[0])
        pos[0] += struct.calcsize("<" + fmt)
        return v[0]
    scal = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

    def val(t):
        if t == 8:
            n = take("Q")
            pos[0] += n
            return head[pos[0] - n:pos[0]].decode("utf-8", "replace")
        if t == 9:
            et, n = take("I"), take("Q")
            if et in scal:  # one unpack for a numeric array (the tokenizer arrays are strings, read one by one)
                fmt = "<%d%s" % (n, scal[et])
                v = list(struct.unpack_from(fmt, head, pos[0]))
                pos[0] += struct.calcsize(fmt)
                return v
            return [val(et) for _ in range(n)]
        return take(scal[t])
    if head[:4] != b"GGUF" or take("I") != 3:
        raise Refused("not a GGUF v3 file: " + path)
    _, nkv, found = take("Q"), take("Q"), {}
    for _ in range(nkv):
        n = take("Q")
        key = head[pos[0]:pos[0] + n].decode("utf-8")
        pos[0] += n
        v = val(take("I"))
        if key in wanted:
            found[key] = v
    return found


def _ple_heads(path, rows):
    """First row of every n-gram head of the table (ARCH.ple.head_offsets), or None when the header has no usable
    offsets: the per-head part of the storage error report is then left out."""
    off = _gguf_meta(path, {ARCH + ".ple.head_offsets"}).get(ARCH + ".ple.head_offsets")
    if not isinstance(off, list) or not off or off[0] != 0 or any(b <= a for a, b in zip(off, off[1:])):
        return None
    return np.array([o for o in off if o < rows], dtype=np.int64)


def _check_ple_source(pack, pack_at, pack_gt, bf16_path, bf16_at, width, rows, windows=32, window_rows=1024):
    """Sampled proof that `bf16_path` holds the table `pack` was quantized from: evenly spaced row windows of the BF16
    source, re-stored in the pack's table type by the converter's quantizer, must equal the pack's stored bytes."""
    row_old = nbytes((1, width), pack_gt)
    quant = None if pack_gt == GGML_BF16 else _ple_quantizer(pack_gt)[0]
    n = min(rows, window_rows)
    starts = sorted({(rows - n) * i // max(1, windows - 1) for i in range(windows)})
    with open(pack, "rb") as fp, open(bf16_path, "rb") as fb:
        for r0 in starts:
            fb.seek(bf16_at + r0 * width * 2)
            raw = np.frombuffer(_read_exact(fb, n * width * 2, bf16_path), dtype=np.uint16).reshape(n, width)
            fp.seek(pack_at + r0 * row_old)
            stored = _read_exact(fp, n * row_old, pack)
            if (raw.tobytes() if quant is None else quant(base.as_f32(raw))) != stored:
                raise Refused("--ple-source: rows %d.. of %s are not the %s table of %s (another checkpoint, or a table "
                              "this converter did not write; --no-ple-source-check skips the comparison)" % (
                                  r0, bf16_path, TYPE_NAMES[pack_gt], pack))
    return {"type": TYPE_NAMES[pack_gt], "windows": len(starts), "rows": len(starts) * n}


def repack_ple(src, out, ple_type, ple_source=None, stats=False, check_source=True):
    """Rewrite a pack with only its PLE n-gram table stored as `ple_type`: the header key/values and every other tensor
    are copied byte for byte, the table is quantized from BF16 values. For a pack written by convert() this gives the
    bytes convert() writes with --ple-type (tested); it needs no release.

    The BF16 table is the pack's own (ple_source None: `src` must store it BF16), or the table of `ple_source`, another
    GGUF of the same checkpoint that stores it BF16 (the --pack bf16 reference file, or any pack converted with
    --ple-type bf16). With ple_source the pack may store its table in any PLE type, so an existing IQ4_NL / Q5_1 pack is
    re-stored without converting it again. check_source: sampled rows of the BF16 source, quantized to the pack's own
    table type, must equal the pack's stored rows (the two files then carry one checkpoint's table); a pack whose
    table is BF16 is compared directly.

    stats: the receipt gains "table_error", the storage error of the written table against the BF16 values (relative
    RMS, worst element, per n-gram head when the header gives the head offsets). It decodes every written row once.
    Row slices are quantized on --jobs worker threads; the file hash is computed while writing."""
    import time
    from concurrent.futures import ThreadPoolExecutor
    gt_new = PLE_TYPES[ple_type]
    kv_raw, nkv, _, infos, data0 = _gguf_layout(src)
    table = [i for i in infos if i[0] == PLE_TABLE]
    if len(table) != 1:
        raise Refused("repack needs one %s in %s" % (PLE_TABLE, src))
    _, t_ne, t_gt, t_rel = table[0]
    if len(t_ne) != 2 or t_gt not in PLE_TYPES.values():
        raise Refused("repack: %s of %s is not a PLE table type (%s)" % (PLE_TABLE, src, TYPE_NAMES.get(t_gt, t_gt)))
    width, rows = t_ne[0], t_ne[1]
    if ple_source is None:
        if t_gt != GGML_BF16:
            raise Refused("repack needs one BF16 %s in %s (or --ple-source BF16.gguf)" % (PLE_TABLE, src))
        bf16_path, bf16_at = src, data0 + t_rel
    else:
        if os.path.abspath(ple_source) == os.path.abspath(out):
            raise Refused("--ple-source and OUT are one file")
        _, _, _, sinfos, sdata0 = _gguf_layout(ple_source)
        stable = [i for i in sinfos if i[0] == PLE_TABLE]
        if len(stable) != 1 or stable[0][2] != GGML_BF16:
            raise Refused("--ple-source needs one BF16 %s in %s" % (PLE_TABLE, ple_source))
        if list(stable[0][1]) != list(t_ne):
            raise Refused("--ple-source: %s is %s in %s and %s in %s" % (
                PLE_TABLE, list(reversed(stable[0][1])), ple_source, list(reversed(t_ne)), src))
        bf16_path, bf16_at = ple_source, sdata0 + stable[0][3]
    plan, off = [], 0
    for name, ne, gt, rel in infos:
        shape = tuple(reversed(ne))
        new_gt = gt_new if name == PLE_TABLE else gt
        nb_old, nb_new = nbytes(shape, gt), nbytes(shape, new_gt)
        plan.append((name, ne, gt, new_gt, data0 + rel, nb_old, nb_new, off))
        off += (nb_new + base.ALIGN - 1) // base.ALIGN * base.ALIGN
    nt = len(plan)
    hdr = _gguf_header(kv_raw, nkv, [(name, ne, new_gt, o) for name, ne, _, new_gt, _, _, _, o in plan])
    checked = None
    if ple_source is not None and check_source:
        checked = _check_ple_source(src, data0 + t_rel, t_gt, bf16_path, bf16_at, width, rows)
    bf16_out = gt_new == GGML_BF16
    heads = _ple_heads(src, rows) if stats else None
    workers = max(1, JOBS)
    quant, threaded = (None, True) if bf16_out else _ple_quantizer(gt_new)
    dequant = None if bf16_out else _ple_dequantizer(gt_new)
    row_new = nbytes((1, width), gt_new)
    err = {"sq": 0.0, "ref": 0.0, "max": 0.0}
    head_sq = np.zeros(len(heads)) if heads is not None else None
    head_ref = np.zeros(len(heads)) if heads is not None else None

    def encode(job):
        r0, raw = job
        if bf16_out:
            b, x = raw.tobytes(), None
        else:
            x = base.as_f32(raw)
            b = quant(x)
        if not stats:
            return b, None
        if x is None:
            x = base.as_f32(raw)
        y = x if bf16_out else dequant(b, x.shape[0], width)
        d = (y.astype(np.float64) - x) ** 2
        return b, (r0, d.sum(1), (x.astype(np.float64) ** 2).sum(1), float(np.sqrt(d.max())) if d.size else 0.0)

    def account(part):
        if part is None:
            return
        r0, sq, ref, worst = part
        err["sq"] += float(sq.sum())
        err["ref"] += float(ref.sum())
        err["max"] = max(err["max"], worst)
        if heads is not None:
            h = np.searchsorted(heads, np.arange(r0, r0 + len(sq)), side="right") - 1
            head_sq[:] += np.bincount(h, weights=sq, minlength=len(heads))
            head_ref[:] += np.bincount(h, weights=ref, minlength=len(heads))

    filehash, t0, t_table = hashlib.sha256(), time.perf_counter(), 0.0
    # Row slices of about 16 MiB of BF16: long enough numpy passes for the worker threads to run in parallel, small
    # enough temporaries to stay bounded (a window of 2 x jobs slices is in flight).
    step = max(1, (1 << 23) // width)
    window = 2 * workers if threaded else 1
    with open(src, "rb") as fi, open(bf16_path, "rb") as fb, open(out, "wb", buffering=1 << 24) as fo, \
            ThreadPoolExecutor(workers) as pool:
        def emit(b):
            fo.write(b)
            filehash.update(b)
        emit(hdr)
        for name, ne, gt, new_gt, at, nb_old, nb_new, _ in plan:
            if name != PLE_TABLE:
                fi.seek(at)
                left = nb_old
                while left:
                    b = fi.read(min(left, 1 << 26))
                    if not b:
                        raise Refused("source pack is truncated: " + src)
                    emit(b)
                    left -= len(b)
            else:
                t1 = time.perf_counter()
                fb.seek(bf16_at)

                def slices():
                    for r0 in range(0, rows, step):
                        n = min(rows, r0 + step) - r0
                        raw = _read_exact(fb, n * width * 2, bf16_path)
                        yield r0, np.frombuffer(raw, dtype=np.uint16).reshape(n, width)
                done, pending, source = 0, [], slices()
                while True:  # the reader stays ahead of the workers, the writer keeps the row order
                    while len(pending) < window:
                        job = next(source, None)
                        if job is None:
                            break
                        pending.append(pool.submit(encode, job))
                    if not pending:
                        break
                    b, part = pending.pop(0).result()
                    emit(b)
                    account(part)
                    done += len(b)
                if done != nb_new:
                    raise RuntimeError("%s: wrote %d bytes, planned %d" % (name, done, nb_new))
                t_table = time.perf_counter() - t1
            emit(b"\0" * (-nb_new % base.ALIGN))
    rec = {"tool": "tools/qwen4/convert.py --repack-ple", "source": os.path.abspath(src), "path": out,
           "ple_type": ple_type, "tensors": nt, "bytes": sum(p_[6] for p_ in plan), "sha256": filehash.hexdigest(),
           "ple_from": TYPE_NAMES[t_gt], "ple_rows": rows, "ple_width": width, "ple_row_bytes": row_new,
           "ple_bytes": rows * row_new, "jobs": workers, "seconds": round(time.perf_counter() - t0, 3),
           "table_seconds": round(t_table, 3)}
    if ple_source is not None:
        rec["ple_source"] = os.path.abspath(ple_source)
        rec["ple_source_check"] = checked
    if stats:
        ref = err["ref"]
        te = {"against": "BF16", "elements": rows * width,
              "relative_rms": float(np.sqrt(err["sq"] / ref)) if ref else 0.0, "max_abs": err["max"]}
        if heads is not None:
            te["heads"] = [{"first_row": int(heads[i]),
                            "relative_rms": float(np.sqrt(head_sq[i] / head_ref[i])) if head_ref[i] else 0.0}
                           for i in range(len(heads))]
        rec["table_error"] = te
    return rec


class Writer(base.GGUFWriter):
    quantizers = {GGML_Q4_K: _rows_parallel(ggml_ref_quant.quant_q4_k), GGML_Q5_1: _rows_parallel(ggml_ref_quant.quant_q5_1),
                  GGML_Q5_K: _rows_parallel(ggml_ref_quant.quant_q5_k), GGML_Q6_K: _rows_parallel(ggml_ref_quant.quant_q6_k),
                  GGML_IQ4_NL: ggml_ref_quant.quant_iq4_nl,  # compiled loop, threads = --jobs
                  GGML_H32_IQ4_NL: ggml_ref_quant.quant_h32_iq4_nl}


    def kv(self, key, typ, val):
        self.kvs.append(_kv_u64_array_patch()(key, typ, val))


def nbytes(shape, gtype):
    if gtype == q8_planes4.GGUF_TYPE:
        if len(shape) != 2 or not all(0 < axis <= 0xffffffff for axis in shape):
            raise Refused("Q8 planes4 needs a 2-D matrix with 32-bit dimensions")
        return nbytes(shape, GGML_Q8_0)
    n = int(np.prod(shape, dtype=np.int64))
    block = {GGML_Q8_0: (32, 34), GGML_Q5_1: (32, 24), GGML_Q4_K: (256, 144), GGML_IQ4_NL: (32, 18),
             GGML_Q5_K: (256, 176), GGML_Q6_K: (256, 210), GGML_H32_IQ4_NL: (32, 18)}.get(gtype)
    if block:
        if shape[-1] % block[0]:
            raise Refused("%s needs rows %% %d" % (TYPE_NAMES[gtype], block[0]))
        return n // block[0] * block[1]
    if gtype not in (GGML_F32, GGML_BF16, GGML_F16):
        raise Refused("unknown ggml type %s" % gtype)
    return n * (4 if gtype == GGML_F32 else 2)


# ----------------------------------------------------------------------------- build
def plan_main(st, tc, pack, ple_type=None, ple_proj_q8=False, dense_bf16=False, recipe=None):
    p = Plan(st, pack, ple_type, dense_bf16, recipe, ple_proj_q8)
    kinds = layer_kinds(tc)
    ple_i = ple_layer(tc)
    p.matrix("token_embd.weight", LM + "embed_tokens.weight", cls="embedding_head")
    rows, dim = ple_table(p, LM + "layers.%d." % ple_i)
    for i, kind in enumerate(kinds):
        src, blk = LM + "layers.%d." % i, "blk.%d." % i
        add_hc(p, blk + "hc_attn", src + "attn_hyper_connection")
        add_hc(p, blk + "hc_ffn", src + "mlp_hyper_connection")
        if i == ple_i:
            add_ple(p, blk, src, tc)
        (add_attention if kind == "attn" else add_gdn)(p, blk, src, tc)
        add_moe(p, blk, src, tc)
    add_hc(p, "output_hc", LM + "hyper_connection_mixer", inject=False, cls="hc_output")
    p.matrix("output.weight", "lm_head.weight", cls="embedding_head")
    ple = dict(ple_meta(p, LM + "layers.%d." % ple_i), layer=ple_i, rows=rows, dim=dim)
    return p, ple


def plan_mtp(st, tc, pack):
    """The MTP block as its own GGUF sidecar: blk.N (N = hidden layers) only, in the closed census the engine's sidecar
    binding checks (src/qwen35/mtp/mtp_sidecar_binding.cpp specs()). The release has no dedicated MTP embedding/head:
    the sidecar declares `nextn_shared_target_tensors` and borrows the target's token_embd / output at load."""
    p = Plan(st, pack)
    n = tc["num_hidden_layers"]
    if tc.get("mtp_num_hidden_layers", 1) != 1:
        raise Refused("exactly one MTP layer is mapped")
    blk, src = "blk.%d." % n, "mtp.layers.0."
    add_hc(p, blk + "hc_attn", src + "attn_hyper_connection")
    add_hc(p, blk + "hc_ffn", src + "mlp_hyper_connection")
    add_attention(p, blk, src, tc)
    add_moe(p, blk, src, tc)
    p.gain(blk + "nextn.enorm.weight", "mtp.pre_fc_norm_embedding.weight", plus_one=True)
    p.gain(blk + "nextn.hnorm.weight", "mtp.pre_fc_norm_hidden.weight", plus_one=True)
    fe, fh = p.src("mtp.fc_embedding.weight"), p.src("mtp.fc_hidden.weight")
    h = tc["hidden_size"]
    # eh_proj columns: [embedding | hidden] (checked against the published sidecar).
    p.add(blk + "nextn.eh_proj.weight", (h, 2 * h), p.mat_type(),
          lambda: [np.concatenate([base.as_f32(p.st.read(fe)), base.as_f32(p.st.read(fh))], axis=1)])
    p.gain(blk + "nextn.hc_head_norm.weight", "mtp.hyper_connection_mixer.hc_norm.weight", plus_one=True)
    p.matrix(blk + "nextn.hc_head_down.weight", "mtp.hyper_connection_mixer.input_mix_weight_down.weight", cls="hc")
    p.matrix(blk + "nextn.hc_head_up.weight", "mtp.hyper_connection_mixer.input_mix_weight_up.weight", cls="hc")
    return p


def prepare_gdn_planes4(plan, selectors):
    """Choose whole Q8_0 GDN tensors after the source and reuse policies settle."""
    if not selectors:
        return []
    wanted = set(selectors)
    if "all" in wanted and len(wanted) != 1:
        raise Refused("--q8-gdn-planes4-tensor all cannot be combined with tensor names")
    selected = []
    for i, (name, shape, gtype, produce) in enumerate(plan.items):
        eligible = GDN_PLANES4_NAME.fullmatch(name) and gtype in (GGML_Q8_0, q8_planes4.GGUF_TYPE)
        if ("all" in wanted and not eligible) or ("all" not in wanted and name not in wanted):
            continue
        if not eligible:
            raise Refused("Q8 planes4 needs a Q8_0 GDN projection: " + name)
        selected.append(name)
        if gtype == q8_planes4.GGUF_TYPE:
            continue

        def packed(produce=produce, width=shape[-1]):
            native = (chunk if isinstance(chunk, bytes) else base.quant_q8_0(base.as_f32(chunk))
                      for chunk in produce())
            return q8_planes4.pack_chunks(native, width)

        plan.items[i] = (name, shape, q8_planes4.GGUF_TYPE, packed)
    if not selected or ("all" not in wanted and wanted != set(selected)):
        raise Refused("Q8 planes4 selection matches no eligible tensor: " + ", ".join(sorted(wanted - set(selected))))
    return selected


def write(p, path, tc, tok, blocks, nextn, ple):
    g = Writer(path)
    add_meta(g, tc, tok, blocks, nextn, ple)
    if p.ple_proj_q8:
        g.kv(ARCH + ".ple.projection_pack", STR, PLE_PROJECTION_PACK)
    if p.pack == "h32_iq4_nl":
        g.kv("strix.expert_basis", STR, H32_EXPERT_BASIS)
    if p.pack == "mixpack":
        g.kv(MIXPACK_KEY, STR, MIXPACK_ID)
    for name, shape, gtype, prod in p.items:
        g.add(name, shape, gtype, nbytes(shape, gtype), prod)
    g.write()
    return [{"name": n, "shape": list(s), "type": TYPE_NAMES[t]}
            for n, s, t, _ in p.items]


def convert(hf_dir, out, pack, mtp_out=None, receipt=None, plan_only=False, ple_type=None, mtp_only=False, reuse=None,
            take=None, q8_expert_layers=(), raises=(), ple_proj_q8=False, dense_bf16=False, *,
            recipe=None, recipe_source=None, q8_gdn_planes4=()):
    if q8_gdn_planes4 and mtp_only:
        raise Refused("--q8-gdn-planes4-tensor applies to the target pack")
    if ple_proj_q8 and mtp_only:
        raise Refused("--ple-proj-q8 applies to the target pack")
    if recipe and (ple_type or ple_proj_q8 or dense_bf16 or take or q8_expert_layers or raises or reuse or mtp_only):
        raise Refused("--recipe gives the complete target plan and cannot be combined with target overrides")
    if recipe_source and not recipe:
        raise Refused("--recipe-source needs --recipe")
    if recipe_source and any(os.path.realpath(recipe_source) == os.path.realpath(path)
                             for path in (out, mtp_out, receipt) if path):
        raise Refused("--recipe-source must differ from every output")
    if pack == "mixpack":
        if ple_type not in (None, "q5_1") or take or q8_expert_layers or raises or ple_proj_q8 or dense_bf16 or recipe:
            raise Refused("mixpack fixes the tensor formats; use a different pack for type overrides")
        required = ["config.json", "tokenizer_config.json", "tiktoken.model"]
        index_path = os.path.join(hf_dir, "model.safetensors.index.json")
        if os.path.isfile(index_path):
            with open(index_path, encoding="utf-8") as f:
                required.extend(sorted(set(json.load(f)["weight_map"].values())))
        missing = [name for name in required if not os.path.isfile(os.path.join(hf_dir, name))]
        if missing:
            raise Refused("missing local release files: " + ", ".join(missing))
        outputs = [os.path.normcase(os.path.realpath(path)) for path in (out, mtp_out, receipt) if path is not None]
        if len(set(outputs)) != len(outputs):
            raise Refused("mixpack outputs and receipt must use distinct paths")
        if reuse and os.path.normcase(os.path.realpath(reuse)) in outputs:
            raise Refused("--reuse must name a separate source file")
    tc = text_config(hf_dir)
    st = base.SafeTensors(hf_dir)
    tok = hf_tokenizer.build(hf_dir)
    p, ple = plan_main(st, tc, pack, ple_type, ple_proj_q8, dense_bf16, recipe)
    if pack == "h32_iq4_nl" and (take or q8_expert_layers or raises):
        raise Refused("h32_iq4_nl requires all routed experts from the checkpoint in one basis")
    # Recipes describe the target; the fixed runtime sidecar ABI uses its established Q8_0 plan.
    pm = plan_mtp(st, tc, "q8_0" if recipe or pack in ("h32_iq4_nl", "mixpack") else pack) if mtp_out else None
    used = p.used | (pm.used if pm else set())
    skipped = sorted(k for k in st.index if k not in used)
    vision = [k for k in skipped if k.startswith("model.visual.")]
    stray = [k for k in skipped if not k.startswith("model.visual.") and not (k.startswith("mtp.") and not mtp_out)]
    if stray:
        raise Refused("release tensors with no engine tensor: " + ", ".join(stray[:8]))
    hi = expert_q8_0(p, q8_expert_layers)
    raised = expert_raise(p, raises)
    if set(hi) & set(raised):
        raise Refused("--q8-expert-layers and --expert-raise name the same tensors: " + sorted(set(hi) & set(raised))[0])
    taken = []
    ple_from_release = {f"blk.{ple['layer']}.ple_{role}.weight" for role in PLE_PROJECTIONS} if ple_proj_q8 else set()
    if p.copy_types:
        if not recipe_source:
            raise Refused("recipe %s requires --recipe-source GGUF" % recipe.id)
        taken = take_from(p, [recipe_source], allowed_types=p.copy_types)
        types = {name: gtype for name, _, gtype, _ in p.items}
        for name in p.copy_types:
            if name.endswith(".ffn_gate_exps.weight"):
                up = name.replace(".ffn_gate_exps.", ".ffn_up_exps.")
                if types[name] != types[up]:
                    raise Refused("recipe source gate/up types differ for " + name)
    elif recipe_source:
        raise Refused("recipe %s does not copy tensors from a source pack for this checkpoint" % recipe.id)
    if take:
        paths, pattern = take
        keep = sorted(set(hi) | set(raised) | ple_from_release)
        if keep:  # the raised tensors keep their plan (quantized from the release); every other match is taken
            pattern = r"^(?!(?:%s)$)(?:.*?%s)" % ("|".join(re.escape(n) for n in keep), pattern)
        if any(os.path.abspath(x) == os.path.abspath(out) for x in paths):
            raise Refused("--take-from must name other files than OUT")
        taken = take_from(p, paths, pattern)
    rec = {"tool": "tools/qwen4/convert.py", "pack": recipe.id if recipe else pack, "ple_type": p.ple_type,
           "dense_bf16": p.dense_bf16, "source": os.path.abspath(hf_dir),
           "release_tensors": len(st.index), "skipped_vision": len(vision),
           "skipped_mtp": 0 if mtp_out else sum(1 for k in skipped if k.startswith("mtp.")),
           "tokenizer": {"pre": tok["pre"], "tokens": len(tok["tokens"]), "merges": len(tok["merges"])},
           "main": {"path": out, "blocks": tc["num_hidden_layers"], "tensors": len(p.items),
                    "bytes": sum(nbytes(s, t) for _, s, t, _ in p.items)}}
    if ple_proj_q8:
        rec["main"]["ple_projection_pack"] = PLE_PROJECTION_PACK
    if pack == "h32_iq4_nl":
        rec["main"]["expert_basis"] = H32_EXPERT_BASIS
    if hi:
        rec["main"]["q8_0_experts"] = hi
    if raised:
        rec["main"]["raised_experts"] = {"raise": [[r, TYPE_NAMES[t], [min(ls), max(ls)]] for r, t, ls in raises],
                                         "names": sorted([n, t] for n, t in raised.items())}
    if taken:
        types = {}
        for _, t, _ in taken:
            types[t] = types.get(t, 0) + 1
        paths, pattern = take if take else ([recipe_source], None)
        rec["main"]["taken"] = {"pattern": pattern, "from": [os.path.abspath(x) for x in paths], "tensors": len(taken),
                                "types": types, "names": [[n, t] for n, t, _ in taken]}
    if pm:
        rec["mtp"] = {"path": mtp_out, "blocks": tc["num_hidden_layers"] + 1, "tensors": len(pm.items),
                      "bytes": sum(nbytes(s, t) for _, s, t, _ in pm.items)}
    prepare_gdn_planes4(p, q8_gdn_planes4)
    if pack == "mixpack":
        rec["main"]["pack_id"] = MIXPACK_ID
        for part, plan in (("main", p), ("mtp", pm)):
            if plan is not None:
                types = {}
                for _, shape, gtype, _ in plan.items:
                    name = TYPE_NAMES[gtype]
                    types[name] = types.get(name, 0) + nbytes(shape, gtype)
                rec[part]["bytes_by_type"] = types
    if reuse:
        if os.path.abspath(reuse) == os.path.abspath(out):
            raise Refused("--reuse must name another file than OUT")
        rec["main"]["reused_from"] = os.path.abspath(reuse)
        rec["main"]["reused_tensors"] = len(reuse_from(p, reuse, ple_from_release))
    planes4_tensors = [name for name, _, gtype, _ in p.items if gtype == q8_planes4.GGUF_TYPE]
    if planes4_tensors:
        rec["main"]["q8_0_planes4"] = planes4_tensors
    if mtp_only:
        if not pm:
            raise Refused("--mtp-only needs --mtp-out")
        del rec["main"]
    if not plan_only:
        if not mtp_only:
            rec["main"]["layout"] = write(p, out, tc, tok, tc["num_hidden_layers"], 0, ple)
        if pm:
            rec["mtp"]["layout"] = write(pm, mtp_out, tc, tok, tc["num_hidden_layers"] + 1, 1, None)
        for part in ("main", "mtp"):
            if part in rec:
                h = hashlib.sha256()
                with open(rec[part]["path"], "rb") as f:
                    for b in iter(lambda: f.read(1 << 24), b""):
                        h.update(b)
                rec[part]["sha256"] = h.hexdigest()
    if receipt:
        with open(receipt, "w", encoding="utf-8") as f:
            json.dump(rec, f, indent=1)
            f.write("\n")
    return rec


# ----------------------------------------------------------------------------- synthetic release (tests)
def synthetic_hf(out, seed=7, expert_width=32, *, k_quant_width=None):
    """A tiny random model in the release's layout and naming (4 layers, PLE on layer 1, one attention layer, MTP)."""
    # k_quant_width: one K-quant-compatible width for the routed experts, the HC low rank and the attention heads.
    hc_lowrank = 32 if k_quant_width is None else k_quant_width
    expert_width = expert_width if k_quant_width is None else k_quant_width
    import base64
    rng = np.random.default_rng(seed)
    os.makedirs(out, exist_ok=True)
    n_base = 256 + 40  # bytes + the 40 two-byte merges below
    tc = {"hidden_size": 256,  # K % 256 for the Q4_K experts
           "num_hidden_layers": 4, "num_attention_heads": 2, "num_key_value_heads": 1,
          "head_dim": max(32, hc_lowrank // 2), "linear_num_key_heads": 2,
          "linear_num_value_heads": 4, "linear_key_head_dim": 16,
          "linear_value_head_dim": 16, "linear_conv_kernel_dim": 4, "num_experts": 4, "num_experts_per_tok": 2,
          "moe_intermediate_size": expert_width, "shared_expert_intermediate_size": 32, "hc_count": 4, "hc_lowrank": hc_lowrank,
          "full_attention_interval": 4, "vocab_size": n_base + hf_tokenizer.RESERVED_SPECIALS, "ple_layer_ids": [2], "ngram_size": 3,
          "heads_per_ngram": 2, "ple_conv_kernel_size": 4, "ple_embed_dim": 64, "indexer_n_heads": 2,
          "indexer_head_dim": 32, "indexer_kv_heads": 1, "indexer_budget": 64, "indexer_compress_ratio": 4,
          "rms_norm_eps": 1e-6, "max_position_embeddings": 4096, "eos_token_id": n_base, "bos_token_id": n_base,
          "mtp_num_hidden_layers": 1, "mtp_use_dedicated_embeddings": False, "partial_rotary_factor": 0.25,
          "rope_parameters": {"rope_theta": 1e7, "partial_rotary_factor": 0.25},
          "layer_types": ["linear_attention"] * 3 + ["full_attention"], "output_gate_type": "sigmoid",
          "hidden_act": "silu"}
    json.dump({"text_config": tc}, open(os.path.join(out, "config.json"), "w"))
    # byte tokens + 44 merges of printable pairs (each a single merge of lower ranks)
    toks = [bytes([b]) for b in range(256)]
    for a in b"etaoinsrhd":
        for b2 in b"etao":
            if len(toks) < n_base:
                toks.append(bytes([a, b2]))
    with open(os.path.join(out, "tiktoken.model"), "w") as f:
        for r, t in enumerate(toks):
            f.write("%s %d\n" % (base64.b64encode(t).decode(), r))
    assert len(toks) == n_base
    specials = {str(n_base + i): {"content": c, "special": i != 3} for i, c in
                enumerate(["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|fim_prefix|>"])}
    json.dump({"added_tokens_decoder": specials, "eos_token": "<|im_end|>", "pad_token": "<|endoftext|>"},
              open(os.path.join(out, "tokenizer_config.json"), "w"))
    h, v = tc["hidden_size"], tc["vocab_size"]
    hc = tc["hc_count"] * h
    T = {}

    def w(name, *shape):
        T[name] = base.to_bf16(rng.standard_normal(shape).astype(np.float32) * 0.1)

    def hcb(pfx, inject=True):
        w(pfx + ".hc_norm.weight", hc)
        w(pfx + ".input_mix_weight_down.weight", tc["hc_lowrank"], hc)
        w(pfx + ".input_mix_weight_up.weight", hc, tc["hc_lowrank"])
        if inject:
            w(pfx + ".block_inject_weight.weight", tc["hc_count"], hc)

    def moe(src):
        e, ff = tc["num_experts"], tc["moe_intermediate_size"]
        w(src + "mlp.gate.weight", e, h)
        w(src + "mlp.experts.gate_up_proj", e, 2 * ff, h)
        w(src + "mlp.experts.down_proj", e, h, ff)
        for n, s in (("gate_proj", (ff, h)), ("up_proj", (ff, h)), ("down_proj", (h, ff))):
            w(src + "mlp.shared_expert.%s.weight" % n, *s)
        w(src + "mlp.shared_expert_gate.weight", 1, h)

    def attn(src):
        a, hd = src + "self_attn.", tc["head_dim"]
        w(a + "q_proj.weight", 2 * tc["num_attention_heads"] * hd, h)
        w(a + "k_proj.weight", tc["num_key_value_heads"] * hd, h)
        w(a + "v_proj.weight", tc["num_key_value_heads"] * hd, h)
        w(a + "o_proj.weight", h, tc["num_attention_heads"] * hd)
        w(a + "q_norm.weight", hd)
        w(a + "k_norm.weight", hd)
        w(a + "indexer.index_qk_proj.weight", (tc["indexer_n_heads"] + 1) * tc["indexer_head_dim"], h)
        w(a + "indexer.q_layernorm.weight", tc["indexer_head_dim"])
        w(a + "indexer.k_layernorm.weight", tc["indexer_head_dim"])

    w(LM + "embed_tokens.weight", v, h)
    w("lm_head.weight", v, h)
    hcb(LM + "hyper_connection_mixer", inject=False)
    kq = tc["linear_num_key_heads"] * tc["linear_key_head_dim"]
    vd = tc["linear_num_value_heads"] * tc["linear_value_head_dim"]
    for i in range(tc["num_hidden_layers"]):
        src = LM + "layers.%d." % i
        hcb(src + "attn_hyper_connection")
        hcb(src + "mlp_hyper_connection")
        moe(src)
        if i == 3:
            attn(src)
        else:
            g = src + "linear_attn."
            w(g + "in_proj_qkv.weight", 2 * kq + vd, h)
            w(g + "in_proj_z.weight", vd, h)
            w(g + "in_proj_a.weight", tc["linear_num_value_heads"], h)
            w(g + "in_proj_b.weight", tc["linear_num_value_heads"], h)
            w(g + "conv1d.weight", 2 * kq + vd, 1, 4)
            w(g + "A_log", tc["linear_num_value_heads"])
            w(g + "dt_bias", tc["linear_num_value_heads"])
            w(g + "norm.weight", tc["linear_value_head_dim"])
            w(g + "out_proj.weight", h, vd)
    x = LM + "layers.1.ple."
    w(x + "key_proj.weight", hc, h)
    w(x + "value_proj.weight", h, h)
    w(x + "conv1d.weight", hc, 1, 4)
    for n in ("norm_key", "norm_query", "norm_conv"):
        w(x + n + ".weight", hc)
    for s in range(12):  # > 10 shards: the numeric order differs from the lexicographic one
        w(x + "ple_embedding.ngram_embedding.shard_%d.weight" % s, 3 + s % 2, 32)  # width % 32: block PLE types
    T[x + "ple_embedding.layer_multipliers"] = np.array([3, 5, 7], dtype=np.int64)
    T[x + "ple_embedding.ngram_heads_offsets"] = np.array([0, 11, 22, 33], dtype=np.int64)
    T[x + "ple_embedding.ngram_heads_vocab_sizes"] = np.array([11, 11, 11, 11], dtype=np.int64)
    src = "mtp.layers.0."
    hcb(src + "attn_hyper_connection")
    hcb(src + "mlp_hyper_connection")
    attn(src)
    moe(src)
    hcb("mtp.hyper_connection_mixer", inject=False)
    w("mtp.fc_embedding.weight", h, h)
    w("mtp.fc_hidden.weight", h, h)
    w("mtp.pre_fc_norm_embedding.weight", h)
    w("mtp.pre_fc_norm_hidden.weight", hc)
    w("model.visual.blocks.0.attn.qkv.weight", 8, 8)
    names = sorted(T)
    half = len(names) // 2
    for idx, part in enumerate((names[:half], names[half:])):
        _write_st(os.path.join(out, "model-%05d-of-00002.safetensors" % (idx + 1)), {k: T[k] for k in part})
    return tc


def _write_st(path, tensors):
    import struct
    hdr, off = {}, 0
    for k, a in tensors.items():
        dt = {np.dtype(np.uint16): "BF16", np.dtype(np.float32): "F32", np.dtype(np.int64): "I64"}[a.dtype]
        hdr[k] = {"dtype": dt, "shape": list(a.shape), "data_offsets": [off, off + a.nbytes]}
        off += a.nbytes
    h = json.dumps(hdr).encode()
    h += b" " * ((8 - len(h) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)))
        f.write(h)
        for a in tensors.values():
            f.write(np.ascontiguousarray(a).tobytes())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--q8-gdn-planes4-tensor", action="append", default=[], metavar="NAME",
                    help="store one named Q8_0 GDN matrix as planes4 (repeatable, or use all)")
    ap.add_argument("hf_dir", nargs="?")
    ap.add_argument("out", nargs="?")
    selection = ap.add_mutually_exclusive_group()
    selection.add_argument("--pack", choices=PACKS, help="legacy pack (default: bf16)")
    selection.add_argument("--recipe", metavar="JSON", help="target tensor formats and pack identity")
    ap.add_argument("--recipe-source", metavar="GGUF", help="source for the recipe's copied tensors")
    ap.add_argument("--mtp-out")
    ap.add_argument("--receipt")
    ap.add_argument("--plan-only", action="store_true", help="check the map and print sizes, write nothing")
    ap.add_argument("--ple-type", choices=sorted(PLE_TYPES), default=None,
                    help="PLE n-gram table storage override (default: bf16 for the bf16 file, iq4_nl = the family "
                         "product rule for q8_0 / q4_k)")
    ap.add_argument("--ple-proj-q8", action="store_true",
                    help="quantize PLE key/value from the release as Q8_0 (TURBO candidate; default BF16)")
    ap.add_argument("--reuse", metavar="GGUF", help="copy matching tensors from an earlier pack, converting Q8_0 GDN "
                    "layouts by byte permutation when needed")
    ap.add_argument("--repack-ple", metavar="PACK", help="write OUT = PACK with only its PLE table re-stored as "
                    "--ple-type (default iq4_nl) from BF16 values: the table PACK stores BF16, or the one of "
                    "--ple-source; no release needed")
    ap.add_argument("--ple-source", metavar="BF16_GGUF", help="with --repack-ple: take the BF16 PLE table from this "
                    "GGUF of the same checkpoint (PACK may then store its table in any PLE type)")
    ap.add_argument("--no-ple-source-check", action="store_true", help="with --ple-source: skip the sampled comparison "
                    "of PACK's stored table against the BF16 source")
    ap.add_argument("--ple-stats", action="store_true", help="with --repack-ple: report the storage error of the written "
                    "table against the BF16 values (receipt table_error; per n-gram head)")
    ap.add_argument("--repack-h32", metavar="BF16_PACK", help="write OUT = --template with its routed experts re-stored "
                    "as H32 IQ4_NL from this BF16 pack of the same checkpoint (every other tensor checked against it); "
                    "no release needed")
    ap.add_argument("--template", metavar="PACK", help="q8_0 / q4_k pack whose header and non-expert tensors "
                    "--repack-h32 copies")
    ap.add_argument("--take-from", metavar="GGUF[,GGUF2]", help="copy the tensors matching --take byte for byte, with their "
                    "stored type, from this pack (all its parts, comma separated); e.g. a published pack's experts")
    ap.add_argument("--take", metavar="REGEX", default=r"\.ffn_(gate|up|down)_exps\.weight$",
                    help="tensor-name regex for --take-from (default: the routed experts)")
    ap.add_argument("--q8-expert-layers", metavar="L[,L2]", default="", help="store these blocks' routed experts "
                    "Q8_0 from the release (with --take-from: every other block's experts are still taken)")
    ap.add_argument("--expert-raise", metavar="ROLE:TYPE[@LO-HI][,..]", default="", help="store routed expert roles "
                    "(gate_up | down) at q5_k | q6_k | q8_0 quantized from the release, every block or LO-HI (with "
                    "--take-from: every other expert tensor is still taken)")
    ap.add_argument("--dense-bf16", action="store_true", help="store the per-token dense matrices (hyper-connection, "
                    "GDN / attention projections, shared expert) BF16; embedding, head and MTP stay Q8_0")
    ap.add_argument("--mtp-only", action="store_true", help="write only the --mtp-out sidecar (OUT is not written)")
    ap.add_argument("--jobs", type=int, default=1, help="worker processes for the block quantizers (same bytes)")
    ap.add_argument("--synthetic-hf", metavar="OUTDIR")
    a = ap.parse_args(argv)
    global JOBS
    JOBS = max(1, a.jobs)
    ggml_ref_quant.set_threads(JOBS)
    try:
        if a.q8_gdn_planes4_tensor and (a.synthetic_hf or a.repack_ple):
            raise Refused("--q8-gdn-planes4-tensor requires target conversion")
        if a.ple_proj_q8 and (a.synthetic_hf or a.repack_ple):
            raise Refused("--ple-proj-q8 requires conversion from the release")
        if (a.recipe or a.recipe_source) and (a.synthetic_hf or a.repack_ple):
            ap.error("--recipe and --recipe-source require target conversion")
        if a.synthetic_hf:
            synthetic_hf(a.synthetic_hf)
            return 0
        if a.repack_h32:
            out = a.out or a.hf_dir  # one positional: OUT
            if not out or not a.template or os.path.abspath(out) in (os.path.abspath(a.repack_h32),
                                                                     os.path.abspath(a.template)):
                ap.error("--repack-h32 BF16_PACK --template PACK OUT (another file)")
            rec = repack_h32(a.repack_h32, a.template, out)
            if a.receipt:
                with open(a.receipt, "w", encoding="utf-8") as f:
                    json.dump(rec, f, indent=1)
                    f.write("\n")
            print("qwen4 repack-h32: experts=%d tensors=%d bytes=%d dense_verified=%s sha256=%s" % (
                rec["h32_experts"], rec["tensors"], rec["bytes"], rec["dense_verified"], rec["sha256"]))
            return 0
        if (a.ple_source or a.ple_stats or a.no_ple_source_check) and not a.repack_ple:
            raise Refused("--ple-source, --no-ple-source-check and --ple-stats require --repack-ple")
        if a.repack_ple:
            out = a.out or a.hf_dir  # one positional: OUT
            if not out or os.path.abspath(out) == os.path.abspath(a.repack_ple):
                ap.error("--repack-ple PACK OUT (another file)")
            rec = repack_ple(a.repack_ple, out, a.ple_type or "iq4_nl", a.ple_source, a.ple_stats,
                             not a.no_ple_source_check)
            if a.receipt:
                with open(a.receipt, "w", encoding="utf-8") as f:
                    json.dump(rec, f, indent=1)
                    f.write("\n")
            print("qwen4 repack: ple=%s tensors=%d bytes=%d sha256=%s" % (rec["ple_type"], rec["tensors"], rec["bytes"],
                                                                           rec["sha256"]))
            print("qwen4 repack: table %s -> %s rows=%d width=%d bytes=%d in %.1f s (file %.1f s, jobs %d)" % (
                rec["ple_from"], rec["ple_type"], rec["ple_rows"], rec["ple_width"], rec["ple_bytes"],
                rec["table_seconds"], rec["seconds"], rec["jobs"]))
            if "table_error" in rec:
                te = rec["table_error"]
                print("qwen4 repack: table error vs BF16 relative_rms=%.6g max_abs=%.6g%s" % (
                    te["relative_rms"], te["max_abs"],
                    " heads=[%s]" % " ".join("%.4g" % h["relative_rms"] for h in te["heads"]) if "heads" in te else ""))
            return 0
        if not a.hf_dir or not a.out:
            ap.error("HF_DIR and OUT are required")
        take = (a.take_from.split(","), a.take) if a.take_from else None
        recipe = read_recipe(a.recipe) if a.recipe else None
        rec = convert(a.hf_dir, a.out, a.pack or "bf16", a.mtp_out, a.receipt, a.plan_only, a.ple_type, a.mtp_only, a.reuse, take,
                      tuple(int(x) for x in a.q8_expert_layers.split(",") if x),
                      parse_expert_raise(a.expert_raise, text_config(a.hf_dir)["num_hidden_layers"]),
                      ple_proj_q8=a.ple_proj_q8, dense_bf16=a.dense_bf16, recipe=recipe, recipe_source=a.recipe_source,
                      q8_gdn_planes4=a.q8_gdn_planes4_tensor)
        for part in ("main", "mtp"):
            if part in rec:
                r = rec[part]
                print("qwen4 convert %s: pack=%s ple=%s tensors=%d reused=%d bytes=%d%s%s" % (
                    part, "q8_0" if recipe and part == "mtp" else rec["pack"],
                    rec["ple_type"] if part == "main" else "-", r["tensors"], r.get("reused_tensors", 0), r["bytes"],
                    " taken=%d %s" % (r["taken"]["tensors"], r["taken"]["types"]) if "taken" in r else "",
                    " sha256=" + r["sha256"] if "sha256" in r else ""))
        print("qwen4 convert: skipped vision=%d mtp=%d tokenizer pre=%s tokens=%d merges=%d" % (
            rec["skipped_vision"], rec["skipped_mtp"], rec["tokenizer"]["pre"], rec["tokenizer"]["tokens"],
            rec["tokenizer"]["merges"]))
        return 0
    except Refused as e:
        print("qwen4 convert refused: %s" % e, file=sys.stderr)
        return 2
    finally:
        _shutdown_pool()


if __name__ == "__main__":
    sys.exit(main())
