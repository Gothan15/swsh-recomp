#!/usr/bin/env python3
# Make the button-prompt patch file (prompts.bin) for runtime/nvn/texpatch.c, from the player's own romfs.
#
# The game's button icons live in the layout archives: romfs/bin/appli/<app>/bin/<screen>.arc (a SARC) holds
# timg/__Combined.bntx, and inside it one BRTI texture per icon - button_icon_A_00, button_icon_B_00, and so
# on. Each icon uploads as its own texture, so this tool walks every .arc of the romfs, pulls those textures
# out, and writes one patch entry per icon: the hash the runtime will see when the texture uploads
# (hash_full, runtime/nvn/vulkan/textures.c, over the texture's stored bytes), the button the icon prompts
# for, pregenerated Xbox / PlayStation replacements for the region, and a strip of key-cap glyphs the
# runtime composes the keyboard prompts from (so they follow the player's bindings; see texpatch.h for the
# file format). Everything is drawn here with a tiny built-in vector / bitmap font - no font files, no
# third-party packages, only the standard library.
#
# The BRTI format field is (family << 8) | variant, variant 0x01 = UNORM and 0x06 = SRGB (the block layout
# is the same). The families, every one of them verified by decoding real textures from the game:
#   0x1A BC1 (8-byte blocks)    0x1B BC2 (16)    0x1C BC3 (16)    0x1D BC4 (8)
#   0x1E BC5 (16)               0x20 BC7 (16, no codec here yet - such icons are skipped)
# The stock button icons are BC5: not pictures but two masks - the G channel is the button body's
# silhouette, the R channel the glyph drawn on it - so BC5 entries are patched in mask space (the G
# channel is kept, the R glyph is redrawn), which is also what the runtime's keyboard stamper does.
#
# Usage:  python3 tools/make_prompts.py <romfs dir> [-o prompts.bin] [--png-dir <dir>] [--dump-names]
# The .arc files are only read; prompts.bin is the only output (plus optional debug PNGs - those need PIL,
# and are skipped without it). --dump-names writes no file: it lists, per .arc, every BNTX payload's
# texture names plus a raw 'button_icon' string count, to see where the icons live in a given romfs.
import argparse
import math
import os
import struct
import sys

# ------------------------------------------------------------------ SARC (the .arc layout archives)
# Header (20 bytes, little-endian here), then the SFAT node table, then the SFNT string table, then the
# file data at data_offset. A node's name is a hash plus an offset into the SFNT strings (in 4-byte units).

def sarc_files(data):
    if data[:4] != b'SARC':
        return
    _hs, _bom, _fs, data_off, _ver, _res = struct.unpack_from('<HHIIHH', data, 4)
    fat_off = 20
    if data[fat_off:fat_off + 4] != b'SFAT':
        return
    _fh, nodes, _key = struct.unpack_from('<HHI', data, fat_off + 4)
    fnt_off = fat_off + 12 + nodes * 16
    if data[fnt_off:fnt_off + 4] != b'SFNT':
        return
    strings = fnt_off + 8
    for i in range(nodes):
        _hash, attr, begin, end = struct.unpack_from('<IIII', data, fat_off + 12 + i * 16)
        noff = strings + (attr & 0x00FFFFFF) * 4
        name = data[noff:data.index(b'\0', noff)].decode('utf-8', 'replace')
        yield name, data[data_off + begin:data_off + end]

# ------------------------------------------------------------------ BNTX (the combined texture files)
# Header, a _STR string block, a _DIC dictionary, then one BRTI record per texture and one BRTD block with
# every texture's image data, concatenated in BRTI order. Each BRTI carries its name's offset in the _STR
# block, its pixel format, size, and the byte size of its image data (level 0 only, block-linear).
#
# A stock __Combined.bntx payload is NOT one BNTX: it is several complete BNTX containers concatenated
# (pokebox_top.arc has five: one 90-texture UI container plus four one-texture icon_player_npc ones;
# xmenu_top_00.arc has two). Each container keeps its own header, _STR/_DIC, BRTI records and BRTD block,
# so every container in the payload has to be walked, not just the first. The first container of some
# payloads (pokebox, live_tournament) also has its leading 16 bytes zeroed - the 'BNTX' magic and the
# version/BOM fields are gone - while its NX block at +0x20 is intact, so a container is recognised by
# that NX block, with or without the magic.

def bntx_containers(data):
    """Start offsets of every BNTX container inside a (possibly combined) payload."""
    starts = []
    i = data.find(b'BNTX')
    while i >= 0:
        if data[i + 0x20:i + 0x24] == b'NX  ':
            starts.append(i)
        i = data.find(b'BNTX', i + 1)
    if data[0x20:0x24] == b'NX  ' and (not starts or starts[0] != 0):
        starts = [0] + starts  # first container with its magic zeroed
    return starts

def bntx_textures(data):
    starts = bntx_containers(data)
    for ci, start in enumerate(starts):
        end = starts[ci + 1] if ci + 1 < len(starts) else len(data)
        yield from _bntx_textures_one(data, start, end)

def _bntx_textures_one(data, start, end):
    # The BRTI records start after the _DIC; find them by scanning for the BRTI magic from the first
    # _RLT-free offset: the header is 32 bytes, _STR and _DIC follow; the first BRTI is the first 'BRTI'
    # at or after 32.
    off = data.find(b'BRTI', start + 32, end)
    textures = []
    while 0 <= off < end and data[off:off + 4] == b'BRTI':
        block_size, next_off = struct.unpack_from('<II', data, off + 4)
        fmt, w, h = struct.unpack_from('<III', data, off + 0x1C)[0], \
            struct.unpack_from('<I', data, off + 0x24)[0], struct.unpack_from('<I', data, off + 0x28)[0]
        size = struct.unpack_from('<I', data, off + 0x50)[0]
        name_off = struct.unpack_from('<Q', data, off + 0x60)[0]
        # Name offsets are relative to the container start, not the payload start.
        name_off += start
        # The name is a u16 length followed by the characters, at that offset in the file; the stored
        # length runs 2 bytes past the name (a trailer), so the name proper ends at the first byte that
        # cannot be part of one.
        nlen = struct.unpack_from('<H', data, name_off)[0]
        raw = data[name_off + 2:name_off + 2 + nlen].decode('utf-8', 'replace')
        name = ''
        for ch in raw:
            if ch.isalnum() or ch in '_-.':
                name += ch
            else:
                break
        textures.append({'name': name, 'format': fmt, 'w': w, 'h': h, 'size': size})
        if next_off <= 0:
            break
        off += next_off
    # Image data: the BRTD block starts right after the last BRTI record (inside this container);
    # the blobs are sliced from the payload at that absolute position, concatenated in BRTI order.
    brtd = data.find(b'BRTD', off if textures else start + 32, end)
    if brtd < 0:
        return
    pos = brtd + 16
    for t in textures:
        t['data'] = data[pos:pos + t['size']]
        pos += t['size']
    yield from textures

# ------------------------------------------------------------------ Tegra block-linear layout
# The same layout math the runtime uses (runtime/nvn/vulkan/tegra.c): a surface is stored in GOBs (groups
# of bytes, 64 wide x 8 tall x 512 bytes) grouped into blocks whose height shrinks for small surfaces.

def default_block_height_log2(hb):
    gobs = (hb + 7) // 8
    log2 = 0
    while (1 << log2) < gobs:
        log2 += 1
    return min(log2, 4)

def level_block_height(bh_log2, hb):
    while bh_log2 > 0 and (8 << (bh_log2 - 1)) >= hb:
        bh_log2 -= 1
    return bh_log2

def _gob_offset(xb, y, bh_log2, width_gobs):
    gob_x, gob_y = xb >> 6, y >> 3
    block_y = gob_y >> bh_log2
    gob_in_block_y = gob_y & ((1 << bh_log2) - 1)
    block_size = 512 << bh_log2
    off = block_y * width_gobs * block_size
    off += gob_x * block_size
    off += gob_in_block_y * 512
    xi, yi = xb & 63, y & 7
    off += ((xi >> 5) << 8) | ((yi >> 1) << 6) | (((xi >> 4) & 1) << 5) | ((yi & 1) << 4) | (xi & 0x0F)
    return off

def deswizzle(src, wb, hb, bpb):
    """Block-linear -> linear block rows (wb x hb blocks of bpb bytes)."""
    bh_log2 = level_block_height(default_block_height_log2(hb), hb)
    width_gobs = (wb * bpb + 63) // 64
    row_bytes = wb * bpb
    dst = bytearray(row_bytes * hb)
    for y in range(hb):
        for x in range(0, row_bytes, 16):
            o = _gob_offset(x, y, bh_log2, width_gobs)
            dst[y * row_bytes + x:y * row_bytes + x + 16] = src[o:o + 16]
    return bytes(dst)

def swizzle(lin, wb, hb, bpb):
    """Linear block rows -> block-linear (the inverse of deswizzle)."""
    bh_log2 = level_block_height(default_block_height_log2(hb), hb)
    width_gobs = (wb * bpb + 63) // 64
    row_bytes = wb * bpb
    size = width_gobs * 512 * (1 << bh_log2) * ((hb + (8 << bh_log2) - 1) // (8 << bh_log2))
    dst = bytearray(size)
    for y in range(hb):
        for x in range(0, row_bytes, 16):
            o = _gob_offset(x, y, bh_log2, width_gobs)
            dst[o:o + 16] = lin[y * row_bytes + x:y * row_bytes + x + 16]
    return bytes(dst)

# ------------------------------------------------------------------ hash_full (textures.c)
# An exact port of the runtime's texture hash, so an entry matches the upload it belongs to. It runs over
# the texture's stored bytes: the game's BNTX loader places the BRTD bytes in guest memory unchanged for a
# single-level texture, which is what these icons are.

def hash_full(p):
    M = 0x100000001B3
    MASK = (1 << 64) - 1
    n = len(p)
    h = [0x9E3779B97F4A7C15 ^ n, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9, 0x27D4EB2F165667C5]
    i = 0
    while i + 32 <= n:
        v = struct.unpack_from('<4Q', p, i)
        for j in range(4):
            h[j] = ((h[j] ^ v[j]) * M) & MASK
            h[j] ^= h[j] >> 29
        i += 32
    out = h[0] ^ ((h[1] * 0x9E3779B97F4A7C15) & MASK) ^ ((h[2] * 0xC2B2AE3D27D4EB4F) & MASK) ^ \
        ((h[3] * 0x165667B19E3779F9) & MASK)
    while i < n:
        out = ((out ^ p[i]) * M) & MASK
        i += 1
    return out ^ (out >> 31)

# ------------------------------------------------------------------ BC3 (the icons' block format)
# Decode and encode, written from the format's definition: 8 bytes of interpolated alpha, then a 4-colour
# 565 palette block. The encoder is the simple min/max form - the prompt art is flat, so it stays clean.

def _c565(v):
    r, g, b = (v >> 11) & 31, (v >> 5) & 63, v & 31
    return (r << 3 | r >> 2, g << 2 | g >> 4, b << 3 | b >> 2)

def bc3_decode(data, w, h):
    bw, bh = (w + 3) // 4, (h + 3) // 4
    out = bytearray(w * h * 4)
    for by in range(bh):
        for bx in range(bw):
            blk = data[(by * bw + bx) * 16:(by * bw + bx) * 16 + 16]
            a0, a1 = blk[0], blk[1]
            aidx = int.from_bytes(blk[2:8], 'little')
            if a0 > a1:
                alphas = [a0, a1] + [((7 - i) * a0 + i * a1) // 7 for i in range(1, 7)]
            else:
                alphas = [a0, a1] + [((5 - i) * a0 + i * a1) // 5 for i in range(1, 5)] + [0, 255]
            c0, c1 = struct.unpack('<HH', blk[8:12])
            cols = [_c565(c0), _c565(c1)]
            if c0 > c1:
                cols += [tuple((2 * cols[0][i] + cols[1][i]) // 3 for i in range(3)),
                         tuple((cols[0][i] + 2 * cols[1][i]) // 3 for i in range(3))]
            else:
                cols += [tuple((cols[0][i] + cols[1][i]) // 2 for i in range(3)), (0, 0, 0)]
            cidx = int.from_bytes(blk[12:16], 'little')
            for py in range(4):
                for px in range(4):
                    x, y = bx * 4 + px, by * 4 + py
                    if x >= w or y >= h:
                        continue
                    i = py * 4 + px
                    o = (y * w + x) * 4
                    out[o:o + 3] = bytes(cols[(cidx >> (2 * i)) & 3])
                    out[o + 3] = alphas[(aidx >> (3 * i)) & 7]
    return bytes(out)

def _q565(r, g, b):
    return (r >> 3) << 11 | (g >> 2) << 5 | (b >> 3)

def bc3_encode(rgba, w, h):
    bw, bh = (w + 3) // 4, (h + 3) // 4
    out = bytearray(bw * bh * 16)
    for by in range(bh):
        for bx in range(bw):
            tex = []
            for py in range(4):
                for px in range(4):
                    x = min(bx * 4 + px, w - 1)
                    y = min(by * 4 + py, h - 1)
                    o = (y * w + x) * 4
                    tex.append(tuple(rgba[o:o + 4]))
            blk = bytearray(16)
            amin = min(t[3] for t in tex)
            amax = max(t[3] for t in tex)
            blk[0], blk[1] = amax, amin
            abits = 0
            if amax > amin:
                pal = [((7 - i) * amax + i * amin) // 7 for i in range(8)]
                for i, t in enumerate(tex):
                    best = min(range(8), key=lambda j: abs(pal[j] - t[3]))
                    abits |= best << (3 * i)
            blk[2:8] = abits.to_bytes(6, 'little')
            mn = [min(t[c] for t in tex) for c in range(3)]
            mx = [max(t[c] for t in tex) for c in range(3)]
            c0, c1 = _q565(*mx), _q565(*mn)
            if c0 < c1:
                c0, c1 = c1, c0
            if c0 == c1 and c0 < 0xFFFF:
                c0 += 1
            struct.pack_into('<HH', blk, 8, c0, c1)
            e0, e1 = _c565(c0), _c565(c1)
            pal = [e0, e1,
                   tuple((2 * e0[i] + e1[i]) // 3 for i in range(3)),
                   tuple((e0[i] + 2 * e1[i]) // 3 for i in range(3))]
            cbits = 0
            for i, t in enumerate(tex):
                best = min(range(4), key=lambda j: sum((pal[j][c] - t[c]) ** 2 for c in range(3)))
                cbits |= best << (2 * i)
            blk[12:16] = cbits.to_bytes(4, 'little')
            out[(by * bw + bx) * 16:(by * bw + bx) * 16 + 16] = blk
    return bytes(out)

# ------------------------------------------------------------------ BC4 / BC5 / BC1 / BC2
# BC4 is one channel stored like BC3's alpha block; BC5 is two BC4 channels side by side (R, then G).
# BC1 is BC3's colour block alone (with a 1-bit-alpha mode); BC2 is explicit 4-bit alpha plus a colour
# block. Decoders and encoders for all of them, from the formats' definitions.

def _bc4_palette(a0, a1):
    if a0 > a1:
        return [a0, a1] + [((7 - i) * a0 + i * a1) // 7 for i in range(1, 7)]
    return [a0, a1] + [((5 - i) * a0 + i * a1) // 5 for i in range(1, 5)] + [0, 255]

def _bc4_block_decode(blk):
    pal = _bc4_palette(blk[0], blk[1])
    idx = int.from_bytes(blk[2:8], 'little')
    return [pal[(idx >> (3 * i)) & 7] for i in range(16)]

def _bc4_block_encode(vals):
    """Encode 16 single-channel values (row-major 4x4) as an 8-byte BC4 block."""
    amin, amax = min(vals), max(vals)
    blk = bytearray(8)
    blk[0], blk[1] = amax, amin
    bits = 0
    if amax > amin:
        pal = _bc4_palette(amax, amin)
        for i, v in enumerate(vals):
            best = min(range(8), key=lambda j: abs(pal[j] - v))
            bits |= best << (3 * i)
    blk[2:8] = bits.to_bytes(6, 'little')
    return bytes(blk)

def _blocks(w, h):
    return (w + 3) // 4, (h + 3) // 4

def bc4_decode(data, w, h):
    """BC4 -> one byte per texel (the channel itself)."""
    bw, bh = _blocks(w, h)
    out = bytearray(w * h)
    for by in range(bh):
        for bx in range(bw):
            vals = _bc4_block_decode(data[(by * bw + bx) * 8:(by * bw + bx) * 8 + 8])
            for py in range(4):
                for px in range(4):
                    x, y = bx * 4 + px, by * 4 + py
                    if x < w and y < h:
                        out[y * w + x] = vals[py * 4 + px]
    return bytes(out)

def bc4_encode(chan, w, h):
    bw, bh = _blocks(w, h)
    out = bytearray()
    for by in range(bh):
        for bx in range(bw):
            vals = []
            for py in range(4):
                for px in range(4):
                    x = min(bx * 4 + px, w - 1)
                    y = min(by * 4 + py, h - 1)
                    vals.append(chan[y * w + x])
            out += _bc4_block_encode(vals)
    return bytes(out)

def bc5_decode(data, w, h):
    """BC5 -> (R, G), one byte per texel each."""
    bw, bh = _blocks(w, h)
    r_out, g_out = bytearray(w * h), bytearray(w * h)
    for by in range(bh):
        for bx in range(bw):
            blk = data[(by * bw + bx) * 16:(by * bw + bx) * 16 + 16]
            for chan, dst in ((_bc4_block_decode(blk[0:8]), r_out), (_bc4_block_decode(blk[8:16]), g_out)):
                for py in range(4):
                    for px in range(4):
                        x, y = bx * 4 + px, by * 4 + py
                        if x < w and y < h:
                            dst[y * w + x] = chan[py * 4 + px]
    return bytes(r_out), bytes(g_out)

def bc5_encode(r_chan, g_chan, w, h):
    bw, bh = _blocks(w, h)
    out = bytearray()
    for by in range(bh):
        for bx in range(bw):
            for chan in (r_chan, g_chan):
                vals = []
                for py in range(4):
                    for px in range(4):
                        x = min(bx * 4 + px, w - 1)
                        y = min(by * 4 + py, h - 1)
                        vals.append(chan[y * w + x])
                out += _bc4_block_encode(vals)
    return bytes(out)

def _colour_block_decode(blk, four_always=False):
    """The 8-byte colour block shared by BC1/BC2/BC3 -> 16 RGB texels (+ a transparent flag per texel)."""
    c0, c1 = struct.unpack('<HH', blk[0:4])
    cols = [_c565(c0), _c565(c1)]
    transp = [False] * 16
    if four_always or c0 > c1:
        cols += [tuple((2 * cols[0][i] + cols[1][i]) // 3 for i in range(3)),
                 tuple((cols[0][i] + 2 * cols[1][i]) // 3 for i in range(3))]
    else:
        cols += [tuple((cols[0][i] + cols[1][i]) // 2 for i in range(3)), (0, 0, 0)]
    cidx = int.from_bytes(blk[4:8], 'little')
    out = []
    for i in range(16):
        ci = (cidx >> (2 * i)) & 3
        out.append(cols[ci])
        if not (four_always or c0 > c1) and ci == 3:
            transp[i] = True
    return out, transp

def _colour_block_encode(tex, allow_transparent):
    """Encode 16 RGBA texels as an 8-byte colour block. With allow_transparent, blocks that mix clear and
    opaque texels use the 3-colour + transparent form (BC1); otherwise the 4-colour form (BC2/BC3)."""
    opaque = [t for t in tex if t[3] >= 128]
    use_transp = allow_transparent and 0 < len(opaque) < 16
    src = opaque if opaque else tex
    mn = [min(t[c] for t in src) for c in range(3)]
    mx = [max(t[c] for t in src) for c in range(3)]
    c0, c1 = _q565(*mx), _q565(*mn)
    if use_transp:
        if c0 > c1:
            c0, c1 = c1, c0  # c0 < c1 selects the transparent form
    else:
        if c0 < c1:
            c0, c1 = c1, c0
        if c0 == c1 and c0 < 0xFFFF:
            c0 += 1
    e0, e1 = _c565(c0), _c565(c1)
    if use_transp:
        pal = [e0, e1, tuple((e0[i] + e1[i]) // 2 for i in range(3)), (0, 0, 0)]
    else:
        pal = [e0, e1, tuple((2 * e0[i] + e1[i]) // 3 for i in range(3)),
               tuple((e0[i] + 2 * e1[i]) // 3 for i in range(3))]
    bits = 0
    for i, t in enumerate(tex):
        if use_transp and t[3] < 128:
            bits |= 3 << (2 * i)
            continue
        best = min(range(3 if use_transp else 4),
                   key=lambda j: sum((pal[j][c] - t[c]) ** 2 for c in range(3)))
        bits |= best << (2 * i)
    return struct.pack('<HH', c0, c1) + bits.to_bytes(4, 'little')

def bc1_decode(data, w, h):
    bw, bh = _blocks(w, h)
    out = bytearray(w * h * 4)
    for by in range(bh):
        for bx in range(bw):
            cols, transp = _colour_block_decode(data[(by * bw + bx) * 8:(by * bw + bx) * 8 + 8])
            for py in range(4):
                for px in range(4):
                    x, y = bx * 4 + px, by * 4 + py
                    if x >= w or y >= h:
                        continue
                    i = py * 4 + px
                    o = (y * w + x) * 4
                    out[o:o + 3] = bytes(cols[i])
                    out[o + 3] = 0 if transp[i] else 255
    return bytes(out)

def bc1_encode(rgba, w, h):
    bw, bh = _blocks(w, h)
    out = bytearray()
    for by in range(bh):
        for bx in range(bw):
            tex = []
            for py in range(4):
                for px in range(4):
                    x = min(bx * 4 + px, w - 1)
                    y = min(by * 4 + py, h - 1)
                    o = (y * w + x) * 4
                    tex.append(tuple(rgba[o:o + 4]))
            out += _colour_block_encode(tex, allow_transparent=True)
    return bytes(out)

def bc2_decode(data, w, h):
    bw, bh = _blocks(w, h)
    out = bytearray(w * h * 4)
    for by in range(bh):
        for bx in range(bw):
            blk = data[(by * bw + bx) * 16:(by * bw + bx) * 16 + 16]
            abits = int.from_bytes(blk[0:8], 'little')
            cols, _t = _colour_block_decode(blk[8:16], four_always=True)
            for py in range(4):
                for px in range(4):
                    x, y = bx * 4 + px, by * 4 + py
                    if x >= w or y >= h:
                        continue
                    i = py * 4 + px
                    o = (y * w + x) * 4
                    out[o:o + 3] = bytes(cols[i])
                    out[o + 3] = ((abits >> (4 * i)) & 0xF) * 17
    return bytes(out)

def bc2_encode(rgba, w, h):
    bw, bh = _blocks(w, h)
    out = bytearray()
    for by in range(bh):
        for bx in range(bw):
            tex = []
            for py in range(4):
                for px in range(4):
                    x = min(bx * 4 + px, w - 1)
                    y = min(by * 4 + py, h - 1)
                    o = (y * w + x) * 4
                    tex.append(tuple(rgba[o:o + 4]))
            abits = 0
            for i, t in enumerate(tex):
                abits |= (t[3] * 15 // 255) << (4 * i)
            out += abits.to_bytes(8, 'little') + _colour_block_encode(tex, allow_transparent=False)
    return bytes(out)

# The BRTI formats this tool understands: format -> (codec, bytes per 4x4 block, prompts.bin kind).
# The kind tells the runtime what the texture's blocks are (see texpatch.h). BC7 has no codec here.
FORMATS = {
    0x1A01: ('bc1', 8, 3), 0x1A06: ('bc1', 8, 3),
    0x1B01: ('bc2', 16, 5), 0x1B06: ('bc2', 16, 5),
    0x1C01: ('bc3', 16, 1), 0x1C06: ('bc3', 16, 1),
    0x1D01: ('bc4', 8, 4), 0x1D06: ('bc4', 8, 4),
    0x1E01: ('bc5', 16, 2), 0x1E06: ('bc5', 16, 2),
    0x2001: ('bc7', 16, 6), 0x2006: ('bc7', 16, 6),
}
CODECS = {'bc1': (bc1_decode, bc1_encode), 'bc2': (bc2_decode, bc2_encode),
          'bc3': (bc3_decode, bc3_encode)}

# ------------------------------------------------------------------ a tiny 5x7 font and 2D drawing
# Just enough to draw key caps and pad labels with no font files. Each glyph is 7 rows of 5 bits.

FONT = {
    'A': (".###.", "#...#", "#...#", "#####", "#...#", "#...#", "#...#"),
    'B': ("####.", "#...#", "#...#", "####.", "#...#", "#...#", "####."),
    'C': (".####", "#....", "#....", "#....", "#....", "#....", ".####"),
    'D': ("####.", "#...#", "#...#", "#...#", "#...#", "#...#", "####."),
    'E': ("#####", "#....", "#....", "####.", "#....", "#....", "#####"),
    'F': ("#####", "#....", "#....", "####.", "#....", "#....", "#...."),
    'G': (".####", "#....", "#....", "#.###", "#...#", "#...#", ".###."),
    'H': ("#...#", "#...#", "#...#", "#####", "#...#", "#...#", "#...#"),
    'I': (".###.", "..#..", "..#..", "..#..", "..#..", "..#..", ".###."),
    'J': ("..###", "...#.", "...#.", "...#.", "...#.", "#..#.", ".##.."),
    'K': ("#...#", "#..#.", "#.#..", "##...", "#.#..", "#..#.", "#...#"),
    'L': ("#....", "#....", "#....", "#....", "#....", "#....", "#####"),
    'M': ("#...#", "##.##", "#.#.#", "#.#.#", "#...#", "#...#", "#...#"),
    'N': ("#...#", "##..#", "##..#", "#.#.#", "#..##", "#..##", "#...#"),
    'O': (".###.", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."),
    'P': ("####.", "#...#", "#...#", "####.", "#....", "#....", "#...."),
    'Q': (".###.", "#...#", "#...#", "#...#", "#.#.#", "#..#.", ".##.#"),
    'R': ("####.", "#...#", "#...#", "####.", "#.#..", "#..#.", "#...#"),
    'S': (".####", "#....", "#....", ".###.", "....#", "....#", "####."),
    'T': ("#####", "..#..", "..#..", "..#..", "..#..", "..#..", "..#.."),
    'U': ("#...#", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."),
    'V': ("#...#", "#...#", "#...#", "#...#", "#...#", ".#.#.", "..#.."),
    'W': ("#...#", "#...#", "#...#", "#.#.#", "#.#.#", "##.##", "#...#"),
    'X': ("#...#", ".#.#.", "..#..", "..#..", "..#..", ".#.#.", "#...#"),
    'Y': ("#...#", ".#.#.", "..#..", "..#..", "..#..", "..#..", "..#.."),
    'Z': ("#####", "....#", "...#.", "..#..", ".#...", "#....", "#####"),
    '0': (".###.", "#..##", "#.#.#", "##..#", "#...#", "#...#", ".###."),
    '1': ("..#..", ".##..", "..#..", "..#..", "..#..", "..#..", ".###."),
    '2': (".###.", "#...#", "....#", "...#.", "..#..", ".#...", "#####"),
    '3': ("####.", "....#", "....#", ".###.", "....#", "....#", "####."),
    '4': ("...#.", "..##.", ".#.#.", "#..#.", "#####", "...#.", "...#."),
    '5': ("#####", "#....", "####.", "....#", "....#", "#...#", ".###."),
    '6': (".###.", "#....", "#....", "####.", "#...#", "#...#", ".###."),
    '7': ("#####", "....#", "...#.", "..#..", "..#..", "..#..", "..#.."),
    '8': (".###.", "#...#", "#...#", ".###.", "#...#", "#...#", ".###."),
    '9': (".###.", "#...#", "#...#", ".####", "....#", "....#", ".###."),
    ' ': (".....", ".....", ".....", ".....", ".....", ".....", "....."),
    '-': (".....", ".....", ".....", "#####", ".....", ".....", "....."),
    '=': (".....", ".....", "#####", ".....", "#####", ".....", "....."),
    '+': (".....", "..#..", "..#..", "#####", "..#..", "..#..", "....."),
    '[': ("..###", "..#..", "..#..", "..#..", "..#..", "..#..", "..###"),
    ']': ("###..", "..#..", "..#..", "..#..", "..#..", "..#..", "###.."),
    '\\': ("#....", "#....", ".#...", "..#..", "...#.", "....#", "....#"),
    ';': (".....", "..#..", "..#..", ".....", "..#..", "..#..", ".#..."),
    "'": ("..#..", "..#..", "..#..", ".....", ".....", ".....", "....."),
    '`': ("..#..", "...#.", ".....", ".....", ".....", ".....", "....."),
    ',': (".....", ".....", ".....", ".....", "..#..", "..#..", ".#..."),
    '.': (".....", ".....", ".....", ".....", ".....", "..#..", "..#.."),
    '/': ("....#", "....#", "...#.", "..#..", ".#...", "#....", "#...."),
    '?': (".###.", "#...#", "....#", "...#.", "..#..", ".....", "..#.."),
    '!': ("..#..", "..#..", "..#..", "..#..", "..#..", ".....", "..#.."),
    ':': (".....", "..#..", "..#..", ".....", "..#..", "..#..", "....."),
    '(': ("...#.", "..#..", ".#...", ".#...", ".#...", "..#..", "...#."),
    ')': (".#...", "..#..", "...#.", "...#.", "...#.", "..#..", ".#..."),
}

def text_size(text, scale):
    return (len(text) * 6 - 1) * scale, 7 * scale

def draw_text(img, w, x, y, text, scale, rgba):
    """Draw text (uppercased; unknown characters become '?') into an RGBA bytearray of width w."""
    cx = x
    for ch in text.upper():
        glyph = FONT.get(ch, FONT['?'])
        for gy in range(7):
            for gx in range(5):
                if glyph[gy][gx] != '#':
                    continue
                for dy in range(scale):
                    for dx in range(scale):
                        o = ((y + gy * scale + dy) * w + cx + gx * scale + dx) * 4
                        img[o:o + 4] = bytes(rgba)
        cx += 6 * scale

def draw_text_centered(img, w, h, text, max_w, rgba, max_scale=8):
    scale = max(1, min(max_scale, max_w // max(1, len(text) * 6 - 1)))
    tw, th = text_size(text, scale)
    draw_text(img, w, (w - tw) // 2, (h - th) // 2, text, scale, rgba)

def rounded_rect(img, w, h, x0, y0, x1, y1, r, rgba):
    for y in range(y0, y1):
        for x in range(x0, x1):
            cx = min(max(x, x0 + r), x1 - r - 1)
            cy = min(max(y, y0 + r), y1 - r - 1)
            if (x - cx) ** 2 + (y - cy) ** 2 <= r * r:
                o = (y * w + x) * 4
                img[o:o + 4] = bytes(rgba)

def draw_arrow(img, w, h, direction, rgba):
    """A chunky arrow filling the middle of the canvas (for the Up / Down / Left / Right key caps)."""
    cx, cy = w // 2, h // 2
    s = min(w, h) // 4
    for y in range(h):
        for x in range(w):
            dx, dy = x - cx, y - cy
            if direction == 'Up':
                inside = -dy <= s and abs(dx) <= (s + dy) and dy <= s
            elif direction == 'Down':
                inside = dy <= s and abs(dx) <= (s - dy) and dy >= -s
            elif direction == 'Left':
                inside = -dx <= s and abs(dy) <= (s + dx) and dx <= s
            else:
                inside = dx <= s and abs(dy) <= (s - dx) and dx >= -s
            if inside:
                o = (y * w + x) * 4
                img[o:o + 4] = bytes(rgba)

def draw_ring(img, w, h, rgba, width_frac=0.09):
    cx, cy = (w - 1) / 2, (h - 1) / 2
    r_out = min(w, h) * 0.36
    r_in = r_out * (1 - width_frac / 0.36 * 0.36) - min(w, h) * width_frac
    for y in range(h):
        for x in range(w):
            d = math.hypot(x - cx, y - cy)
            if r_in <= d <= r_out:
                o = (y * w + x) * 4
                img[o:o + 4] = bytes(rgba)

def draw_cross(img, w, h, rgba):
    cx, cy = (w - 1) / 2, (h - 1) / 2
    r = min(w, h) * 0.30
    thick = min(w, h) * 0.07
    for y in range(h):
        for x in range(w):
            dx, dy = x - cx, y - cy
            if abs(abs(dx) - abs(dy)) < thick and abs(dx) <= r and abs(dy) <= r:
                o = (y * w + x) * 4
                img[o:o + 4] = bytes(rgba)

def draw_triangle(img, w, h, rgba):
    cx = (w - 1) / 2
    top, base = h * 0.22, h * 0.78
    thick = min(w, h) * 0.06
    for y in range(h):
        for x in range(w):
            if y < top or y > base:
                continue
            half = (y - top) / (base - top) * (w * 0.32)
            edge = abs(abs(x - cx) - half)
            if abs(x - cx) <= half and (edge < thick * 8 or y > base - thick * 8):
                o = (y * w + x) * 4
                img[o:o + 4] = bytes(rgba)

def draw_square_outline(img, w, h, rgba):
    m = int(min(w, h) * 0.24)
    t = max(2, int(min(w, h) * 0.06))
    for y in range(m, h - m):
        for x in range(m, w - m):
            if x - m < t or w - m - 1 - x < t or y - m < t or h - m - 1 - y < t:
                o = (y * w + x) * 4
                img[o:o + 4] = bytes(rgba)

# ------------------------------------------------------------------ the glyph strip (keyboard caps)
# Labels use the bind_key_label() spelling (SDL_GetScancodeName), so the runtime can look a binding's cap
# up by name. The art is a dark key cap with a light legend; the arrows are drawn, not lettered.

GLYPH_CELL = 64
CAP_BG = (34, 34, 40, 255)
CAP_EDGE = (190, 190, 200, 255)
CAP_FG = (235, 235, 240, 255)

def make_cap(label, arrow=None):
    img = bytearray(GLYPH_CELL * GLYPH_CELL * 4)
    rounded_rect(img, GLYPH_CELL, GLYPH_CELL, 3, 3, GLYPH_CELL - 3, GLYPH_CELL - 3, 10, CAP_EDGE)
    rounded_rect(img, GLYPH_CELL, GLYPH_CELL, 5, 5, GLYPH_CELL - 5, GLYPH_CELL - 5, 8, CAP_BG)
    if arrow:
        draw_arrow(img, GLYPH_CELL, GLYPH_CELL, arrow, CAP_FG)
    else:
        draw_text_centered(img, GLYPH_CELL, GLYPH_CELL, label, GLYPH_CELL - 14, CAP_FG)
    return bytes(img)

def glyph_labels():
    labels = [chr(c) for c in range(ord('A'), ord('Z') + 1)]
    labels += [str(d) for d in range(10)]
    labels += ['F%d' % i for i in range(1, 13)]
    labels += ['Space', 'Tab', 'Caps Lock', 'Return', 'Backspace', 'Escape', 'Insert', 'Delete',
               'Home', 'End', 'Page Up', 'Page Down', 'Print Screen', 'Scroll Lock', 'Pause',
               'Num Lock', 'Left Shift', 'Right Shift', 'Left Ctrl', 'Right Ctrl',
               'Left Alt', 'Right Alt', '-', '=', '[', ']', '\\', ';', "'", '`', ',', '.', '/', '?']
    return labels

# ------------------------------------------------------------------ pad family art
# A first approximation of each family's faces, drawn over the stock icon's own background: sample the
# corner (transparent for these icons), clear the middle, draw the symbol. Xbox gets lettered round buttons;
# PlayStation gets its shapes. Buttons without a symbol get a text label (LB / RB, View / Menu, ...).

XBOX_ART = {  # slot -> ('letter', ch) | ('text', s) | ('shape', name)
    0: ('letter', 'A'), 1: ('letter', 'B'), 2: ('letter', 'X'), 3: ('letter', 'Y'),
    4: ('text', 'LS'), 5: ('text', 'RS'), 6: ('text', 'LB'), 7: ('text', 'RB'),
    8: ('text', 'LT'), 9: ('text', 'RT'), 10: ('text', 'MENU'), 11: ('text', 'VIEW'),
    12: ('text', '<'), 13: ('text', '^'), 14: ('text', '>'), 15: ('text', 'v'),
}
PS_ART = {
    0: ('shape', 'cross'), 1: ('shape', 'ring'), 2: ('shape', 'square'), 3: ('shape', 'triangle'),
    4: ('text', 'L3'), 5: ('text', 'R3'), 6: ('text', 'L1'), 7: ('text', 'R1'),
    8: ('text', 'L2'), 9: ('text', 'R2'), 10: ('text', 'OPT'), 11: ('text', 'CREATE'),
    12: ('text', '<'), 13: ('text', '^'), 14: ('text', '>'), 15: ('text', 'v'),
}
SLOT_FIXED = 0xFE

def family_art_rgba(stock_rgba, w, h, art):
    """Redraw one icon for a pad family; returns the redrawn RGBA image (the caller encodes it in the
    texture's own format)."""
    img = bytearray(stock_rgba)
    bg = tuple(stock_rgba[0:4])  # a corner texel: the icon's own background (transparent here)
    kind, val = art
    # Clear the middle (where the stock symbol sits) back to the background.
    mx, my = int(w * 0.14), int(h * 0.14)
    for y in range(my, h - my):
        for x in range(mx, w - mx):
            o = (y * w + x) * 4
            img[o:o + 4] = bytes(bg)
    fg = (240, 240, 245, 255)
    if kind == 'letter':
        draw_ring(img, w, h, fg)
        draw_text_centered(img, w, h, val, int(w * 0.5), fg)
    elif kind == 'shape':
        if val == 'ring':
            draw_ring(img, w, h, fg)
        elif val == 'cross':
            draw_cross(img, w, h, fg)
        elif val == 'triangle':
            draw_triangle(img, w, h, fg)
        else:
            draw_square_outline(img, w, h, fg)
    else:
        draw_text_centered(img, w, h, val, int(w * 0.8), fg)
    return bytes(img)

# ------------------------------------------------------------------ mask-space art (BC5 / BC4 icons)
# The stock button icons are BC5 masks: G is the button body's silhouette, R the glyph on it (outside the
# body R is don't-care). Redrawing one keeps G untouched and redraws only R inside the body: erase the
# stock glyph (R = 0 where the body is), then draw the family's symbol as a mask. The runtime's keyboard
# stamper follows the same split, rewriting only the R half of each block from the bound key's cap.

def mask_draw_text(img, w, x, y, text, scale, val=255):
    cx = x
    for ch in text.upper():
        glyph = FONT.get(ch, FONT['?'])
        for gy in range(7):
            for gx in range(5):
                if glyph[gy][gx] != '#':
                    continue
                for dy in range(scale):
                    for dx in range(scale):
                        px, py = cx + gx * scale + dx, y + gy * scale + dy
                        if 0 <= px < w and 0 <= py < len(img) // w:
                            img[py * w + px] = val
        cx += 6 * scale

def mask_draw_text_centered(img, w, h, text, max_w, val=255):
    scale = max(1, min(8, max_w // max(1, len(text) * 6 - 1)))
    tw, th = (len(text) * 6 - 1) * scale, 7 * scale
    mask_draw_text(img, w, (w - tw) // 2, (h - th) // 2, text, scale, val)

def mask_ring(img, w, h, val=255):
    cx, cy = (w - 1) / 2, (h - 1) / 2
    r_out = min(w, h) * 0.36
    r_in = r_out - min(w, h) * 0.09
    for y in range(h):
        for x in range(w):
            if r_in <= math.hypot(x - cx, y - cy) <= r_out:
                img[y * w + x] = val

def mask_cross(img, w, h, val=255):
    cx, cy = (w - 1) / 2, (h - 1) / 2
    r = min(w, h) * 0.30
    thick = min(w, h) * 0.07
    for y in range(h):
        for x in range(w):
            dx, dy = x - cx, y - cy
            if abs(abs(dx) - abs(dy)) < thick and abs(dx) <= r and abs(dy) <= r:
                img[y * w + x] = val

def mask_triangle(img, w, h, val=255):
    cx = (w - 1) / 2
    top, base = h * 0.22, h * 0.78
    thick = min(w, h) * 0.06
    for y in range(h):
        for x in range(w):
            if y < top or y > base:
                continue
            half = (y - top) / (base - top) * (w * 0.32)
            if abs(x - cx) <= half and (abs(abs(x - cx) - half) < thick * 8 or y > base - thick * 8):
                img[y * w + x] = val

def mask_square(img, w, h, val=255):
    m = int(min(w, h) * 0.24)
    t = max(2, int(min(w, h) * 0.06))
    for y in range(m, h - m):
        for x in range(m, w - m):
            if x - m < t or w - m - 1 - x < t or y - m < t or h - m - 1 - y < t:
                img[y * w + x] = val

def mask_symbol(mask, w, h, art):
    """Draw one pad-family symbol into a 1-channel mask (the mask-space twin of family_art's drawing)."""
    kind, val = art
    if kind == 'letter':
        mask_ring(mask, w, h)
        mask_draw_text_centered(mask, w, h, val, int(w * 0.5))
    elif kind == 'shape':
        {'ring': mask_ring, 'cross': mask_cross, 'triangle': mask_triangle}.get(val, mask_square)(mask, w, h)
    else:
        mask_draw_text_centered(mask, w, h, val, int(w * 0.8))

def bc5_family_art(r_chan, g_chan, stock_lin, w, h, art):
    """Redraw a BC5 icon for a pad family: a fresh R glyph over the stock G body. The G blocks are
    copied from the stock linear data verbatim (re-encoding them would requantize the body's
    antialiasing); only the R blocks are new. Returns BC5 blocks."""
    mask = bytearray(w * h)
    mask_symbol(mask, w, h, art)
    new_r = bytearray(r_chan)
    for i in range(w * h):
        if g_chan[i] > 0:
            new_r[i] = mask[i]
    bw, bh = _blocks(w, h)
    out = bytearray()
    for by in range(bh):
        for bx in range(bw):
            vals = []
            for py in range(4):
                for px in range(4):
                    x = min(bx * 4 + px, w - 1)
                    y = min(by * 4 + py, h - 1)
                    vals.append(new_r[y * w + x])
            out += _bc4_block_encode(vals)
            out += stock_lin[(by * bw + bx) * 16 + 8:(by * bw + bx) * 16 + 16]
    return bytes(out)

def bc4_family_art(chan, w, h, art):
    """Redraw a BC4 (single-mask) icon for a pad family. Returns BC4 blocks."""
    mask = bytearray(w * h)
    mask_symbol(mask, w, h, art)
    return bc4_encode(bytes(mask), w, h)

# ------------------------------------------------------------------ which button an icon prompts for
# BIND_* indices (runtime/input_bind.h). The option bar's stick icon is the left stick (the DualSense mod
# draws an "L" on it). Capture / home have no binding slot: they are fixed icons (family art only).

NAME_SLOTS = {
    'a': 0, 'b': 1, 'x': 2, 'y': 3, 'lstick': 4, 'stick': 4, 'rstick': 5, 'l': 6, 'r': 7,
    'zl': 8, 'zr': 9, 'plus': 10, 'minus': 11, 'left': 12, 'up': 13, 'right': 14, 'down': 15,
    'cap': SLOT_FIXED, 'capture': SLOT_FIXED, 'home': SLOT_FIXED,
}

def slot_for(texture_name):
    n = texture_name.lower()
    if not n.startswith('button_icon_'):
        return None
    key = n[len('button_icon_'):]
    while key and (key[-1].isdigit() or key[-1] == '_'):
        key = key[:-1]
    return NAME_SLOTS.get(key)

# ------------------------------------------------------------------ main

def dump_names(romfs):
    """Diagnostic: per .arc, list each BNTX payload's parsed texture names and the raw count of
    'button_icon' strings in the payload - the raw count tells apart 'the icons are not in this arc'
    from 'the parser lost them', which decides where a romfs keeps its prompts."""
    arcs = []
    for root, _dirs, files in os.walk(romfs):
        for fn in files:
            if fn.lower().endswith('.arc'):
                arcs.append(os.path.join(root, fn))
    print('dump-names: %d .arc files' % len(arcs))
    for arc_path in sorted(arcs):
        with open(arc_path, 'rb') as f:
            arc = f.read()
        lines = []
        for name, payload in sarc_files(arc) or ():
            if not name.lower().endswith('.bntx'):
                continue
            raw = payload.count(b'button_icon')
            tex = [t['name'] for t in bntx_textures(payload) or ()]
            icons = [n for n in tex if n.startswith('button_icon')]
            lines.append('  %s: %d textures, %d button icons parsed, %d raw button_icon strings' %
                         (name, len(tex), len(icons), raw))
            if icons:
                lines.append('    icons: %s' % ', '.join(icons))
        if lines:
            print(os.path.basename(arc_path))
            for ln in lines:
                print(ln)
    return 0

def main():
    ap = argparse.ArgumentParser(description='Build prompts.bin from a dumped romfs.')
    ap.add_argument('romfs', help='the extracted romfs folder (the one with bin/appli/...)')
    ap.add_argument('-o', '--out', default='prompts.bin')
    ap.add_argument('--png-dir', help='also dump decoded / redrawn icons here (needs PIL)')
    ap.add_argument('--dump-names', action='store_true',
                    help='diagnostic only: list BNTX texture names per .arc and exit')
    args = ap.parse_args()
    if args.dump_names:
        return dump_names(args.romfs)

    entries = []
    seen = set()
    arcs = []
    for root, _dirs, files in os.walk(args.romfs):
        for fn in files:
            if fn.lower().endswith('.arc'):
                arcs.append(os.path.join(root, fn))
    print('scanning %d .arc files...' % len(arcs))
    for arc_path in sorted(arcs):
        with open(arc_path, 'rb') as f:
            arc = f.read()
        for name, payload in sarc_files(arc) or ():
            if not name.endswith('__Combined.bntx'):
                continue
            for t in bntx_textures(payload) or ():
                slot = slot_for(t['name'])
                if slot is None:
                    continue
                info = FORMATS.get(t['format'])
                if info is None:
                    print('  skip %s in %s: unknown format 0x%04x' % (t['name'], os.path.basename(arc_path), t['format']))
                    continue
                codec, bpb, kind = info
                if codec == 'bc7':
                    print('  skip %s in %s: format 0x%04x is BC7 - no BC7 codec yet' %
                          (t['name'], os.path.basename(arc_path), t['format']))
                    continue
                if len(t['data']) != t['size']:
                    print('  skip %s in %s: short texture data' % (t['name'], os.path.basename(arc_path)))
                    continue
                h = hash_full(t['data'])
                if h in seen:
                    continue
                seen.add(h)
                wb, hb = (t['w'] + 3) // 4, (t['h'] + 3) // 4
                lin = deswizzle(t['data'], wb, hb, bpb)
                e = {'hash': h, 'w': t['w'], 'h': t['h'], 'kind': kind, 'slot': slot,
                     'rx': 0, 'ry': 0, 'rw': t['w'], 'rh': t['h'], 'name': t['name']}
                if codec == 'bc5':
                    # Mask space: the family art redraws the R glyph over the stock G body.
                    r_chan, g_chan = bc5_decode(lin, t['w'], t['h'])
                    if slot != SLOT_FIXED:
                        e['xbox'] = bc5_family_art(r_chan, g_chan, lin, t['w'], t['h'], XBOX_ART.get(slot, ('text', '?')))
                        e['ps'] = bc5_family_art(r_chan, g_chan, lin, t['w'], t['h'], PS_ART.get(slot, ('text', '?')))
                    else:
                        e['xbox'] = e['ps'] = None
                    e['rgba'] = None
                elif codec == 'bc4':
                    chan = bc4_decode(lin, t['w'], t['h'])
                    if slot != SLOT_FIXED:
                        e['xbox'] = bc4_family_art(chan, t['w'], t['h'], XBOX_ART.get(slot, ('text', '?')))
                        e['ps'] = bc4_family_art(chan, t['w'], t['h'], PS_ART.get(slot, ('text', '?')))
                    else:
                        e['xbox'] = e['ps'] = None
                    e['rgba'] = None
                else:
                    decode, encode = CODECS[codec]
                    rgba = decode(lin, t['w'], t['h'])
                    if slot != SLOT_FIXED:
                        e['xbox'] = encode(family_art_rgba(rgba, t['w'], t['h'], XBOX_ART.get(slot, ('text', '?'))), t['w'], t['h'])
                        e['ps'] = encode(family_art_rgba(rgba, t['w'], t['h'], PS_ART.get(slot, ('text', '?'))), t['w'], t['h'])
                    else:
                        e['xbox'] = e['ps'] = None
                    e['rgba'] = rgba
                entries.append(e)
                print('  %s: %s (%dx%d, %s) slot %s hash %016x' %
                      (os.path.basename(arc_path), t['name'], t['w'], t['h'], codec,
                       'fixed' if slot == SLOT_FIXED else slot, h))
                if args.png_dir and e['rgba'] is not None:
                    try:
                        from PIL import Image
                        os.makedirs(args.png_dir, exist_ok=True)
                        Image.frombytes('RGBA', (t['w'], t['h']), e['rgba']).save(
                            os.path.join(args.png_dir, t['name'] + '.png'))
                    except ImportError:
                        pass
    if not entries:
        print('no button icons found - nothing written')
        return 1

    # Glyph strip: the curated label set, plus the four arrows (labeled with SDL's names).
    glyphs = [(label, make_cap(label)) for label in glyph_labels()]
    for name in ('Up', 'Down', 'Left', 'Right'):
        glyphs.append((name, make_cap(name, arrow=name)))

    # Serialize (the format is documented in runtime/nvn/texpatch.h).
    blob = bytearray()
    recs = bytearray()
    for e in entries:
        xo = ps = 0
        xs = ps_size = 0
        if e['xbox']:
            xo = len(blob)
            xs = len(e['xbox'])
            blob += e['xbox']
        if e['ps']:
            ps = len(blob)
            ps_size = len(e['ps'])
            blob += e['ps']
        recs += struct.pack('<QHHBBHHHHIIII', e['hash'], e['w'], e['h'], e['kind'], e['slot'],
                            e['rx'], e['ry'], e['rw'], e['rh'], xo, xs, ps, ps_size)
    grecs = bytearray()
    for label, art in glyphs:
        lb = label.encode('utf-8')
        grecs += struct.pack('<H', len(lb)) + lb + art
    out = struct.pack('<IHHIIII', 0x58544D50, 1, 0, len(entries), len(glyphs), GLYPH_CELL, len(blob))
    # 'PMTX' as a little-endian u32 is 0x58544D50; the header packs it as an integer, the loader memcmps it.
    out = b'PMTX' + out[4:] + recs + grecs + bytes(blob)
    with open(args.out, 'wb') as f:
        f.write(out)
    print('wrote %s: %d entries, %d glyphs, %d bytes' % (args.out, len(entries), len(glyphs), len(out)))
    return 0

if __name__ == '__main__':
    sys.exit(main())
