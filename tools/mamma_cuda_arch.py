"""CUDA 12.8 native target selection and explicit SASS audit for MAMMA on Windows.

This checks build coverage, not driver, package integrity or kernel correctness.
Those remain separate, mandatory acceptance checks in the installer.
"""
from pathlib import Path
import re
import struct

RTX_TARGETS = ("8.6", "8.9", "12.0")
NATIVES = ("sam2/_C.pyd", "bvh_distance_queries_cuda.cp311-win_amd64.pyd",
           "solid_angles_cuda.cp311-win_amd64.pyd")


def targets(device_cap, profile="device"):
    if not isinstance(device_cap, str) or not re.fullmatch(r"[1-9][0-9]?\.[0-9]", device_cap):
        raise ValueError("Invalid reported CUDA compute capability.")
    if profile == "device":
        return (device_cap,)
    if profile == "rtx30-40-50" and device_cap in RTX_TARGETS:
        return RTX_TARGETS
    raise ValueError("The multi-architecture profile targets SM86, SM89 and SM120 only. "
                     "Use the default device build for another architecture.")


def sass_targets(image):
    """List cubins from CUDA 12.8 v1 fatbin containers; never treat PTX as SASS."""
    magic = b"\x50\xed\x55\xba"
    result = set()
    offset = 0
    while True:
        off = image.find(magic, offset)
        if off < 0:
            return result
        offset = off + 4
        if off + 16 > len(image):
            continue
        version, head, size = struct.unpack_from("<HHQ", image, off + 4)
        start, end = off + head, off + head + size
        if version != 1 or head != 16 or end > len(image):
            continue
        found = set()
        while end - start >= 32:
            kind, _, header, payload = struct.unpack_from("<HHIQ", image, start)
            code = start + header
            if header < 32 or payload <= 0 or code + payload > end:
                break
            if kind == 2 and payload >= 64 and image[code:code+6] == b"\x7fELF\x02\x01":
                sm, = struct.unpack_from("<I", image, start+28)
                machine, = struct.unpack_from("<H", image, code+18)
                if machine == 190 and 10 <= sm <= 999:
                    found.add(sm)
            start = code + payload
        if start == end:
            result.update(found)


def check_sass(site, requested):
    # The pinned 12.8 compiler produces uncompressed cubins in these PYDs.
    required = {int(x.replace(".", "")) for x in requested}
    verified = {}
    for rel in NATIVES:
        arches = sass_targets((Path(site) / rel).read_bytes())
        if not required or not required.issubset(arches):
            raise RuntimeError(f"{rel}: missing native CUDA code {sorted(required-arches)} "
                               f"(found SM identifiers: {sorted(arches)}).")
        verified[rel] = sorted(arches)
    return verified
