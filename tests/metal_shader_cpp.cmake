# Feed the actual operator expressions to the portable lane tests. Strip
# only MSL declaration syntax. Native CI compiles the original files as MSL.
set(code "")
foreach(name rms_norm dense)
    file(READ "${SOURCE}/${name}.metal" body)
    string(APPEND code "${body}\n")
endforeach()
foreach(token "#include <metal_stdlib>" "using namespace metal;" "#pragma METAL fp contract(off)"
              "#pragma METAL fp contract(on)" "kernel " "device ")
    string(REPLACE "${token}" "" code "${code}")
endforeach()
# The evaluator runs a single group at a time. Its lanes share the scratch.
string(REPLACE "threadgroup float partial" "static float partial" code "${code}")
string(REPLACE "constant " "const " code "${code}")
string(REGEX REPLACE "\\[\\[[^]]+\\]\\]" "" code "${code}")
file(WRITE "${OUTPUT}" "${code}")
