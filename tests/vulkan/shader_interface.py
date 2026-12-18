"""Reflect the exact scalar RMSNorm ABI without a device or SDK bindings.

Enumerants follow the Khronos SPIR-V unified grammar
https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html
"""
import hashlib
import pathlib
import struct
import sys

ENTRY_POINT, EXECUTION_MODE = 15, 16
INT, FLOAT, RUNTIME_ARRAY, STRUCT, POINTER = 21, 22, 29, 30, 32
VARIABLE, DECORATE, MEMBER_DECORATE = 59, 71, 72
FADD, FMUL = 129, 133
BLOCK, ARRAY_STRIDE, NON_WRITABLE, NON_READABLE = 2, 6, 24, 25
BINDING, DESCRIPTOR_SET, OFFSET, NO_CONTRACTION = 33, 34, 35, 42
PUSH_CONSTANT, STORAGE_BUFFER = 9, 12


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def reflect(binary):
    require(len(binary) >= 20 and len(binary) % 4 == 0, "invalid shader length")
    words = struct.unpack(f"<{len(binary) // 4}I", binary)
    require(words[0] == 0x07230203 and 0x10000 <= words[1] <= 0x10300 and not words[4],
            "expected SPIR-V for Vulkan 1.1")
    ops = {}
    types = {}
    at = 5
    while at < len(words):
        count, op = words[at] >> 16, words[at] & 0xFFFF
        require(count and at + count <= len(words), "invalid instruction extent")
        args = words[at + 1:at + count]
        ops.setdefault(op, []).append(args)
        if op in (INT, FLOAT, RUNTIME_ARRAY, STRUCT, POINTER):
            types[args[0]] = (op, *args[1:])
        at += count

    entry, = ops[ENTRY_POINT]
    require(entry[0] == 5 and entry[2:4] == (0x6E69616D, 0), "expected GLCompute main")
    require((entry[1], 17, 1, 1, 1) in ops[EXECUTION_MODE], "expected one invocation per workgroup")
    dec = set(ops[DECORATE])
    member = set(ops[MEMBER_DECORATE])
    bound = set()
    pushes = 0
    for pointer, var, storage, *_ in ops[VARIABLE]:
        if storage not in (PUSH_CONSTANT, STORAGE_BUFFER):
            require(not any(a == var and b == BINDING for a, b, *_ in dec), "unexpected descriptor type")
            continue
        op, kind, block = types[pointer]
        require(op == POINTER and kind == storage and (block, BLOCK) in dec, "invalid block pointer")
        op, *fields = types[block]
        require(op == STRUCT, "expected block struct")
        if storage == PUSH_CONSTANT:
            pushes += 1
            require([types[t] for t in fields] == [(INT, 32, 0)] * 3 + [(FLOAT, 32)], "push types")
            require(all((block, i, OFFSET, 4 * i) in member for i in range(4)), "push offsets")
            continue
        binding, = [d[2] for d in dec if d[:2] == (var, BINDING)]
        require((var, DESCRIPTOR_SET, 0) in dec and binding not in bound, "descriptor set or duplicate binding")
        bound.add(binding)
        array, = fields
        op, element = types[array]
        require(op == RUNTIME_ARRAY and types[element] == (FLOAT, 32) and
                (array, ARRAY_STRIDE, 4) in dec and (block, 0, OFFSET, 0) in member, "expected tight FP32")
        access = NON_READABLE if binding == 2 else NON_WRITABLE
        require((block, 0, access) in member or (var, access) in dec, "buffer access changed")
    require(bound == {0, 1, 2} and pushes == 1, "incomplete RMSNorm interface")

    products = {op[1] for op in ops[FMUL] if (op[1], NO_CONTRACTION) in dec}
    require(any((op[1], NO_CONTRACTION) in dec and products.intersection(op[2:]) for op in ops[FADD]),
            "the scalar sum must retain a separate precise multiply and add")


def verify_guards(binary):
    """Seed ABI and precision regressions in memory, never submit them."""
    words = list(struct.unpack(f"<{len(binary) // 4}I", binary))
    changed = set()
    at = 5
    while at < len(words):
        count, op = words[at] >> 16, words[at] & 0xFFFF
        args = words[at + 1:at + count]
        if op == EXECUTION_MODE and args[1] == 17:
            name, index, value = "local size", at + 3, 2
        elif op == MEMBER_DECORATE and args[2] == OFFSET and args[1] == 3:
            name, index, value = "push offset", at + 4, 16
        elif op == DECORATE and args[1] == BINDING and args[2] == 2:
            name, index, value = "output binding", at + 3, 1
        elif op == DECORATE and args[1] == NO_CONTRACTION:
            name, index, value = "precise sum", at + 2, 0
        else:
            at += count
            continue
        if name not in changed:
            mutated = words.copy()
            mutated[index] = value
            try:
                reflect(struct.pack(f"<{len(mutated)}I", *mutated))
            except ValueError:
                changed.add(name)
        at += count
    require(len(changed) == 4, "failed to detect seeded shader changes")


if __name__ == "__main__":
    data = pathlib.Path(sys.argv[1]).read_bytes()
    reflect(data)
    verify_guards(data)
    print("RMSNorm SPIR-V interface PASS sha256=" + hashlib.sha256(data).hexdigest())
