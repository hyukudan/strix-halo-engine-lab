"""Host-only GLM trellis extraction identity; no HIP compiler or device required.

Fingerprints cover the complete original declarations, including template arguments,
from src/glm/moe/glm_trellis_device.hpp at 2261cb42d. Each imported declaration was
byte-identical to moe_core before extraction (LF-normalized, no token rewriting).
This establishes source construction identity, not compiled/device qualification.
Shared primitives that later gained a host emulation are compared through their device
view: `__host__ ` dropped and only the `__HIP_DEVICE_COMPILE__` branch kept.
Two entries are pinned as forwards to the single core implementation instead of the
original body: materialize and hadamard128 (core/hadamard.hpp). The codec primitives
(hash16, mul1_pair, LaneGeom, the address helpers, TileStates) are fingerprinted in
src/core/trellis_codec.hpp. The compute_slot and TileStates pins include the K3/K4
prefetched reader, checked against the ring definition in trellis_codec_tests.hip.
vector_splits is the shared policy (same body as GLM's).
"""
from hashlib import sha256
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
# Original GLM declarations: (exact declaration prefix, SHA-256).
EXPECTED = {'Half2': ('using Half2 =', 'b6555aa71356cdb36d3994f7842cbe84710742e393bcdff3ca96c05e40f20528'),
 'materialize': ('__device__ __forceinline__ float materialize(',
                 'd8e2bfa38fced5874ccca56be89b7a433a23cf5cbea6ddaa3b443e22e50b17a4'),
 'hadamard128': ('using strix::core::hadamard128',
                 '805d28cb942d481051eff23bec9db3b6a33550029a3d8a36db643e9ab1ec81df'),
 'half_bits': ('__device__ __forceinline__ float half_bits(',
               '400a96d242e35c0e5c5ce571d9a3d961cfcc1b59e1ea3ed5164c16d5c9dc9b26'),
 # The three input-transform bodies now live in hip/weight/trellis_sources.hpp (the registered source) under the names
 # input_block / input_values / input_registers; exl3_trellis.hpp keeps the old names as forwarders. The statements are the
 # pinned ones (same text apart from the name and the core:: qualifier of hadamard128), pinned again at the new home.
 'transform_block': ('__device__ __forceinline__ void input_block(const float* x, const std::uint16_t* suh, _Float16* out, unsigned begin, unsigned lane) {' + chr(10) + '    float v[4];',
                     'f0a904c17a3c1d19bae48f862e15bded7f34cbafd39e28fed8c7560714564948'),
 'transform_block_at': ('__device__ __forceinline__ void transform_block_at(',
                        'ca3ec83be67cae50e55a320ad27be0ed3024855645fc23af2641654ed3ee051e'),
 'transform_block_values': ('__device__ __forceinline__ void input_values(',
                            'aecda516097e0174fe77fe1d1a9b228573425f7c4354c658410c211da64b5c51'),
 'hash16': ('template <std::uint32_t Multiplier> __device__ __forceinline__ std::uint32_t hash16(',
            'd7d2186bbf360419b55b3641173e4f7f3ac2bde1bb3ad5d3b09b9f91cc8f539c'),
 'mul1_pair': ('__device__ __forceinline__ Half2 mul1_pair(',
               'bab89ad1a2099b6e9ac8d5cda86ec31f71542b00023b3304c7fad1077fc1fbab'),
 'LaneGeom': ('template <int Bits> struct LaneGeom',
              'a09fa525682d8ce3bc2d6445f64e4337d053decda5d0f6adac692cbf48f8ce50'),
 'GlobalU32': ('using GlobalU32 =', '732234177a16c9da5fe7baa7eb767daf261bf72946839196da7828adb63342cf'),
 'LocalU32': ('using LocalU32 =', '339b89324eba027880e85678bdd1015a9f59ac5332548ca92bafe601d67c8a63'),
 'uniform': ('template <class T> __device__ __forceinline__ const T* uniform(',
             '7fc25172fdd4fbbee530fd5024740edb85f3c32d5450ea24b66ad1b4656f7993'),
 'load_u32': ('__device__ __forceinline__ std::uint32_t load_u32(',
              '4e0f0a28553caff0cb72c7af1d334ef2c5d86db61fe9818c74d2f8593cfc0174'),
 'TileStates': ('template <int Bits> struct TileStates',
                # state<J>() returns the extracted State16 (integer conversion = the original mask); original
                # GLM declaration: 798aa9c356d1e7288aa37fbe191906a705d5375287c124ffb21c26b881458607.
                '78f340a37a2994c35e2c1caaf19bf2f8c5cc47cb676212e621506bd13de16efc'),
 'reduce4': ('__device__ __forceinline__ float reduce4(',
             # DPP xor32<2/1, DppExchange> preserves (v0+v2)+(v1+v3) on (lane & 3) == 0; original GLM declaration:
             # 4ad51702f5a02a032a7c3729ec84949e8640c0366e58d31324ffb7cf861fd6d5.
             '01abe15a6c66b77ecad9753771c1761bae489e9716a18c198b7e5c9e1a63691c'),
 'Slot': ('template <int Bits, int R> struct Slot',
          '04ef312cc30c03ba24a21f800ab460a76af638be01bd2cbd6605bf4044b651a2'),
 'compute_slot': ('template <int Bits, int R, bool UseShort = true>\n__device__ __forceinline__ void compute_slot(',
                  '2f33f78885ef788c07d87519e5a26925e990f61e558b1fc1f49589a750192e30'),
 'transform_values': ('__device__ __forceinline__ void input_registers(',
                      '6dcf0c390811cc273debc456729a317af305eb8ab02d9142f2dd5b9b392347a2'),
 'vector_splits': ('__host__ __device__ constexpr unsigned vector_splits(',
                   'b1df182d0fd0a443356251c8705c9b4e99a00906a4a2c631aa6017286848dcb2')}

# Codec dependencies of the pinned declarations that the adapter does not import by name: TileStates::state<J>()
# returns State16, whose integer conversion is the 16-bit mask, and the pair overload passes the states unmasked.
DEPENDENCIES = {
 'ShortLane': ('template <int Bits> struct ShortLane', 'fe944242b669216c9624180c6db2bf474af94cac80cd819b772b224e2b140507'),
 'State16': ('struct State16', 'e858841c39378d3d13aebc682092e116bc4806706e4abd7a3c6db25ff64393f9'),
 'mul1_pair(State16)': ('Half2 mul1_pair(State16 first, State16 second)',
                        'd6a3ac5a1cffb1b9d23aa45d974c35644f8fbbe4e4f8068541ac0076f22fd93c')}


def declaration(source, marker):
    start = source.index(marker)
    assert source.count(marker) == 1, marker
    if marker.startswith("using "):
        return source[start:source.index(";", start) + 1]
    opening = source.index("{", start)
    depth = 1
    end = opening + 1
    while depth:
        depth += (source[end] == "{") - (source[end] == "}")
        end += 1
    if source[end:end + 1] == ";":
        end += 1
    return source[start:end]


DEVICE_BRANCH = re.compile(
    r"^#if defined\(__HIP_DEVICE_COMPILE__\)\n(.*?)^#else\n.*?^#endif\n", re.MULTILINE | re.DOTALL)


CAPTURE_HOOK = re.compile(
    r"^#if defined\(STRIX_WFMT_CAPTURE\) && STRIX_WFMT_CAPTURE\n.*?^#endif\n", re.MULTILINE | re.DOTALL)


# Arch capability spellings (include/strix/hip/legacy_intrinsics.hpp) that expand to these exact builtins / statements
# on the RDNA3 layout the pinned GLM text was written for.
ARCH_SPELLINGS = (("STRIX_HIP_FDOT2(", "__builtin_amdgcn_fdot2("), ("STRIX_HIP_UDOT4(", "__builtin_amdgcn_udot4("))
RDNA3_ASM = re.compile(r"STRIX_HIP_RDNA3_ASM\((asm\(.*?\))\);")


def device_view(source):
    """Device-compiled text of declarations that also carry a host emulation (test-only capture hooks are no production text)."""
    for spelled, builtin in ARCH_SPELLINGS:
        source = source.replace(spelled, builtin)
    source = RDNA3_ASM.sub(r"\1;", source)
    source = CAPTURE_HOOK.sub("", source)
    source = DEVICE_BRANCH.sub(r"\1", source)
    return source.replace("__host__ __device__ __forceinline__", "__device__ __forceinline__")


SOURCE_DEPENDENCIES = {
    'materialize': ('__device__ __forceinline__ float materialize(', 'ef6358e037a04bbd077ed8e912dd5d9bb742bf8ae79249d2b6d5094352f7b720'),
    'half_bits': ('__device__ __forceinline__ float half_bits(', '400a96d242e35c0e5c5ce571d9a3d961cfcc1b59e1ea3ed5164c16d5c9dc9b26')
}

def main():
    adapter = (ROOT / "src/glm/moe/glm_trellis_device.hpp").read_text()
    # The codec primitives (hash16 .. TileStates) live in the shared codec header; moe_core re-exports them.
    sources = device_view((ROOT / "src/hip/weight/trellis_sources.hpp").read_text())
    moved = ("transform_block", "transform_block_values", "transform_values")
    shared = device_view((ROOT / "src/moe_core/exl3_trellis.hpp").read_text() +
                         (ROOT / "src/core/trellis_codec.hpp").read_text())
    imports = re.findall(r"^using strix::moe_core::(\w+);$", adapter, re.MULTILINE)
    assert sorted(imports) == sorted(EXPECTED), imports
    for name, (marker, expected) in EXPECTED.items():
        actual = sha256(declaration(sources if name in moved else shared, marker).encode()).hexdigest()
        assert actual == expected, name + " original GLM declaration changed"
    for name, (marker, expected) in DEPENDENCIES.items():
        actual = sha256(declaration(shared, marker).encode()).hexdigest()
        assert actual == expected, name + " codec dependency changed"
    # The moved bodies call helpers in their new namespace, not the old forwarder helpers.
    for name, (marker, expected) in SOURCE_DEPENDENCIES.items():
        actual = sha256(declaration(sources, marker).encode()).hexdigest()
        assert actual == expected, name + " moved transform dependency changed"
    # Permit only imports in the adapter (the split policy is the shared one too).
    remainder = re.sub(r"//[^\n]*", "", adapter)
    remainder = re.sub(r"^using strix::moe_core::\w+;$", "", remainder, flags=re.MULTILINE)
    remainder = remainder.replace("#pragma once", "").replace(
        '#include "../../moe_core/exl3_trellis.hpp"', "")
    remainder = remainder.replace("namespace strix::glm::moe::dev {", "").replace("}", "")
    assert not remainder.strip(), "adapter must not acquire primitive bodies"
    print("PASS: %d imported primitive declarations match their pinned fingerprints" % len(EXPECTED))
    print("PASS: %d codec dependency declarations match their pinned fingerprints" % len(DEPENDENCIES))
    print("PASS: thin-adapter contract (imports only)")


if __name__ == "__main__":
    main()
