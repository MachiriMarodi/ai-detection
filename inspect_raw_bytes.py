import os
import sys
import struct
import argparse

JPEG_MARKERS = {
    0xFFD8: "SOI (Start of Image)",
    0xFFE0: "APP0 (JFIF Header)",
    0xFFE1: "APP1 (EXIF / XMP Metadata)",
    0xFFE2: "APP2 (ICC Color Profile)",
    0xFFDB: "DQT (Define Quantization Table - Compression Matrix)",
    0xFFC0: "SOF0 (Baseline DCT Frame Header)",
    0xFFC2: "SOF2 (Progressive DCT Frame Header)",
    0xFFC4: "DHT (Define Huffman Table)",
    0xFFDA: "SOS (Start of Scan - Compressed Entropy Data)",
    0xFFD9: "EOI (End of Image)",
}

def dump_hex(data, max_bytes=128):
    chunk = data[:max_bytes]
    for offset in range(0, len(chunk), 16):
        slice_bytes = chunk[offset:offset+16]
        hex_part = " ".join(f"{b:02x}" for b in slice_bytes)
        ascii_part = "".join(chr(b) if 32 <= b <= 126 else "." for b in slice_bytes)
        print(f"  {offset:04x}: {hex_part:<48} |{ascii_part}|")

def parse_jpeg_markers(data):
    print("\n--- JPEG Binary Marker Structure ---")
    i = 0
    length = len(data)
    while i < length - 1:
        if data[i] == 0xFF and data[i+1] != 0x00 and data[i+1] != 0xFF:
            marker = (data[i] << 8) | data[i+1]
            name = JPEG_MARKERS.get(marker, f"Marker 0x{marker:04X}")
            if marker in (0xFFD8, 0xFFD9):
                print(f"  Offset {i:8d} (0x{i:06x}): {name}")
                i += 2
            elif marker == 0xFFDA:
                seg_len = struct.unpack(">H", data[i+2:i+4])[0]
                print(f"  Offset {i:8d} (0x{i:06x}): {name} (Header len: {seg_len} bytes -> followed by raw compressed bitstream)")
                break
            else:
                seg_len = struct.unpack(">H", data[i+2:i+4])[0]
                print(f"  Offset {i:8d} (0x{i:06x}): {name} (Segment length: {seg_len} bytes)")
                if marker == 0xFFDB:
                    # Extract 8x8 Quantization Table (64 bytes after 1-byte precision/ID)
                    qt_vals = list(data[i+5:i+69])
                    if len(qt_vals) == 64:
                        print("    [8x8 Quantization Matrix (Zig-Zag Order)]")
                        for r in range(0, 64, 8):
                            print("     ", " ".join(f"{v:3d}" for v in qt_vals[r:r+8]))
                i += 2 + seg_len
        else:
            i += 1

def parse_mp4_atoms(data):
    print("\n--- MP4 / ISO BMFF Top-Level Atom Tree ---")
    offset = 0
    total = len(data)
    while offset + 8 <= total:
        size, atom_type = struct.unpack(">I4s", data[offset:offset+8])
        atom_name = atom_type.decode("latin1", errors="replace")
        if size == 1 and offset + 16 <= total:
            size = struct.unpack(">Q", data[offset+8:offset+16])[0]
        elif size == 0:
            size = total - offset
        if size < 8:
            break
        print(f"  Offset {offset:10d} (0x{offset:08x}) | Atom: '{atom_name}' | Size: {size:,} bytes")
        offset += size

def inspect_file_bytes(filepath):
    if not os.path.exists(filepath):
        print(f"File not found: {filepath}")
        sys.exit(1)

    with open(filepath, "rb") as f:
        data = f.read()

    print(f"=== RAW BINARY & CONTAINER STRUCTURE: {filepath} ({len(data):,} bytes) ===\n")
    print("--- First 128 Bytes (Hex + ASCII) ---")
    dump_hex(data, 128)

    if data[:2] == b"\xff\xd8":
        parse_jpeg_markers(data)
    elif data[4:8] == b"ftyp":
        parse_mp4_atoms(data)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect raw binary headers, JPEG quantization matrices, and MP4 atoms.")
    parser.add_argument("filepath", help="Path to image or video file")
    args = parser.parse_args()
    inspect_file_bytes(args.filepath)
