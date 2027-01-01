import struct
import subprocess
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CASES = ("albedo", "normal", "metallic_roughness")


def paeth(a, b, c):
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def read_png(path):
    data = path.read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"{path}: invalid PNG signature")
    pos = 8
    idat = []
    width = height = None
    while pos < len(data):
        if pos + 12 > len(data):
            raise ValueError(f"{path}: truncated PNG chunk")
        length = struct.unpack(">I", data[pos:pos + 4])[0]
        kind = data[pos + 4:pos + 8]
        end = pos + 12 + length
        if end > len(data):
            raise ValueError(f"{path}: truncated PNG payload")
        payload = data[pos + 8:pos + 8 + length]
        expected_crc = struct.unpack(">I", data[pos + 8 + length:end])[0]
        if zlib.crc32(kind + payload) & 0xFFFFFFFF != expected_crc:
            raise ValueError(f"{path}: invalid {kind.decode()} CRC")
        if kind == b"IHDR":
            width, height, depth, color, compression, filtering, interlace = struct.unpack(">IIBBBBB", payload)
            if (depth, color, compression, filtering, interlace) != (8, 6, 0, 0, 0):
                raise ValueError(f"{path}: expected non-interlaced 8-bit RGBA")
        elif kind == b"IDAT":
            idat.append(payload)
        elif kind == b"IEND":
            break
        pos = end
    if width is None or not idat:
        raise ValueError(f"{path}: missing image data")
    raw = zlib.decompress(b"".join(idat))
    stride = width * 4
    if len(raw) != height * (stride + 1):
        raise ValueError(f"{path}: unexpected scanline length")
    previous = bytearray(stride)
    pixels = bytearray()
    offset = 0
    for _ in range(height):
        filter_type = raw[offset]
        offset += 1
        row = bytearray(raw[offset:offset + stride])
        offset += stride
        for x in range(stride):
            left = row[x - 4] if x >= 4 else 0
            up = previous[x]
            upper_left = previous[x - 4] if x >= 4 else 0
            if filter_type == 0:
                predictor = 0
            elif filter_type == 1:
                predictor = left
            elif filter_type == 2:
                predictor = up
            elif filter_type == 3:
                predictor = (left + up) // 2
            elif filter_type == 4:
                predictor = paeth(left, up, upper_left)
            else:
                raise ValueError(f"{path}: unsupported PNG filter {filter_type}")
            row[x] = (row[x] + predictor) & 255
        pixels.extend(row)
        previous = row
    return width, height, bytes(pixels)


def run_tool(args):
    result = subprocess.run([str(arg) for arg in args], cwd=ROOT, capture_output=True, text=True)
    if result.returncode:
        sys.stdout.write(result.stdout)
        sys.stderr.write(result.stderr)
        raise RuntimeError(f"command failed: {' '.join(str(arg) for arg in args)}")


def compare_case(name, output_dir):
    base = ROOT / "testdata" / "visual" / f"{name}_base.ktx2"
    overlay = ROOT / "testdata" / "visual" / f"{name}_overlay.ktx2"
    expected = ROOT / "testdata" / "visual" / f"{name}_expected.png"
    actual_ktx = output_dir / f"{name}.ktx2"
    actual_png = output_dir / f"{name}.png"
    run_tool([ROOT / "ktx2copy", base, overlay, actual_ktx])
    run_tool([ROOT / "ktx2png", actual_ktx, actual_png])
    ew, eh, expected_pixels = read_png(expected)
    aw, ah, actual_pixels = read_png(actual_png)
    if (ew, eh) != (aw, ah):
        print(f"FAIL {name}: expected {ew}x{eh}, got {aw}x{ah}")
        return False
    differences = []
    for pixel in range(ew * eh):
        at = pixel * 4
        if expected_pixels[at:at + 4] != actual_pixels[at:at + 4]:
            differences.append(pixel)
    if differences:
        pixel = differences[0]
        at = pixel * 4
        x, y = pixel % ew, pixel // ew
        expected_rgba = tuple(expected_pixels[at:at + 4])
        actual_rgba = tuple(actual_pixels[at:at + 4])
        print(f"FAIL {name}: {len(differences)} pixels differ; first at ({x}, {y}): expected {expected_rgba}, got {actual_rgba}")
        print(f"  actual image: {actual_png}")
        return False
    print(f"PASS {name}: {ew}x{eh}, {ew * eh} pixels match {expected.name}")
    return True


def check_mip_exports(output_dir):
    base = ROOT / "testdata" / "test_uastc.ktx2"
    overlay = ROOT / "testdata" / "mip_overlay.ktx2"
    for mode, options in (("ordinary", []), ("keyed", ["0x8080FF", "8"])):
        for level, size, count, length in (
            ("all", 256, 9, 65536),
            ("0", 256, 1, 65536),
            ("1", 128, 1, 16384),
            ("8", 1, 1, 16),
        ):
            path = output_dir / f"{mode}_mip_{level}.ktx2"
            run_tool([ROOT / "ktx2copy", base, overlay, path, level, *options])
            data = path.read_bytes()
            width, height = struct.unpack_from("<II", data, 20)
            levels = struct.unpack_from("<I", data, 40)[0]
            offset, byte_length = struct.unpack_from("<QQ", data, 80)
            actual = (width, height, levels, byte_length)
            expected = (size, size, count, length)
            if actual != expected:
                raise ValueError(f"{path}: expected (width, height, levels, bytes) {expected}, got {actual}")
            if offset + byte_length > len(data):
                raise ValueError(f"{path}: first mip extends past the end of the file")
        print(f"PASS {mode} mip exports: full chain and levels 0, 1, 8")


def main():
    for tool in ("ktx2copy", "ktx2png"):
        if not (ROOT / tool).is_file():
            print(f"error: missing {tool}; build the native tools first", file=sys.stderr)
            return 2
    output_dir = ROOT / "output" / "visual"
    output_dir.mkdir(parents=True, exist_ok=True)
    passed = True
    try:
        for name in CASES:
            passed = compare_case(name, output_dir) and passed
        check_mip_exports(output_dir)
    except (OSError, ValueError, RuntimeError, struct.error, zlib.error) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
