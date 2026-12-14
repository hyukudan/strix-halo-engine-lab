"""Step record framing shared by the NumPy reader and standalone validator."""
import struct

STEP_MAGIC = 0x42434C47
STEP_HEADER = struct.Struct("<6I")
