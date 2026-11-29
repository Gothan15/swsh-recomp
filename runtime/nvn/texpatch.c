// Button-prompt texture patching (see texpatch.h for the patch-file format).
//
// The game always ships Switch button icons: they live in the layout .arc files of the romfs, in each
// screen's timg/__Combined.bntx, one BRTI texture per icon (button_icon_A_00, button_icon_B_00, ...). The
// layout engine uploads each icon as its own texture, so upload_texture() (vulkan/textures.c) sees them one
// by one and hands their level-0 linear buffers to texpatch_apply() below, keyed by the hash it already
// computed over the guest bytes. When the hash matches an entry of prompts.bin - a file the player makes
// from their own romfs with tools/make_prompts.py - the icon is re-stamped for the device in use:
//
//   - keyboard (the complete variant): the entry's region is redrawn as a key cap carrying the glyph of the
//     key CURRENTLY bound to that button (g_bind_key + bind_key_label()), composed from the glyph strip in
//     the patch file and encoded here, so rebinding a key changes the prompts on the next upload. BC3 icons
//     take the cap as a picture; BC5 icons - the stock format, two masks: G the button body, R the glyph -
//     take it as a mask written into the R half of each block only, so the stock body survives untouched;
//   - Xbox / PlayStation pad: the region's blocks are copied from the pregenerated family art in the file
//     (the generator draws those faces offline, where the time and the pixels are cheap);
//   - Nintendo pad, a fixed icon on the keyboard, or missing family art: the stock icon stays.
//
// Which device counts as current follows the overlay's rule (ui/menu.mm): the last one that produced input.
// menu_handle_event() reports it through texpatch_note_device(); the pad family is input_pad_family()
// (runtime/hle/input.c). Any change - device, family, or a binding - moves texpatch_state(), and
// textures.c re-uploads the patched textures it holds, so the prompts follow the player without a restart.
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

#include "../input_bind.h"
#include "../rt.h"
#include "texpatch.h"

extern int input_pad_family(void);  // runtime/hle/input.c: 0 Nintendo / other, 1 Xbox, 2 PlayStation

// ------------------------------------------------------------------ patch file, loaded once
// Entry kinds (the texture's block format, see texpatch.h): BC3 and BC5 get keyboard composition here;
// every kind accepts the pregenerated pad blocks.
#define KIND_BC3 1
#define KIND_BC5 2
#define KIND_BC1 3
#define KIND_BC4 4
#define SLOT_FIXED 0xFE

// Bytes per 4x4 block for an entry kind (BC1/BC4 store 8, the rest 16).
static uint32_t kind_bpb(uint8_t kind) { return kind == KIND_BC1 || kind == KIND_BC4 ? 8 : 16; }

typedef struct {
    uint64_t hash;
    uint16_t w, h;
    uint8_t kind, slot;
    uint16_t rx, ry, rw, rh;
    const uint8_t *xbox;  // region blocks for an Xbox pad (NULL = keep the stock icon)
    uint32_t xbox_size;
    const uint8_t *ps;    // same, for a PlayStation pad
    uint32_t ps_size;
} Entry;

typedef struct {
    char label[32];        // bind_key_label() spelling, NUL-terminated (longer labels are truncated)
    const uint8_t *rgba;   // glyph_cell * glyph_cell RGBA8 texels
} Glyph;

static Entry *g_entries;
static uint32_t g_entry_count;
static Glyph *g_glyphs;
static uint32_t g_glyph_count, g_glyph_cell;
static uint8_t *g_file;    // the whole prompts.bin, kept mapped by hand (the tables point into it)
static bool g_tried;       // the load was attempted (a missing file is not retried every upload)

// Little-endian readers: the file format is LE whatever the host is.
static uint16_t rd16(const uint8_t *p) { return (uint16_t)(p[0] | p[1] << 8); }
static uint32_t rd32(const uint8_t *p) { return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24; }
static uint64_t rd64(const uint8_t *p) { return (uint64_t)rd32(p) | (uint64_t)rd32(p + 4) << 32; }

// Load and index prompts.bin (LARECOMP_PROMPTS=<path> overrides the name, like LARECOMP_SETTINGS does for
// larecomp.ini). Anything wrong with the file - absent, truncated, a bad magic - just means no patching:
// the stock prompts are a perfectly good fallback, so this never fails the game.
static void load(void) {
    if (g_tried) return;
    g_tried = true;
    const char *path = getenv("LARECOMP_PROMPTS");
    if (!path || !*path) path = "prompts.bin";
    FILE *f = fopen(path, "rb");
    if (!f) return;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (n < 24) { fclose(f); return; }
    uint8_t *buf = malloc((size_t)n);
    if (!buf || fread(buf, 1, (size_t)n, f) != (size_t)n) { free(buf); fclose(f); return; }
    fclose(f);
    if (memcmp(buf, "PMTX", 4) || rd16(buf + 4) != 1) { free(buf); return; }
    uint32_t entries = rd32(buf + 8), glyphs = rd32(buf + 12), cell = rd32(buf + 16), blob_size = rd32(buf + 20);
    const uint8_t *p = buf + 24;
    const uint8_t *end = buf + n;
    // Entries are 38 bytes each (see texpatch.h); glyph records are variable (label, then the cap art).
    if ((uint64_t)entries * 38 > (uint64_t)(end - p)) { free(buf); return; }
    g_entries = calloc(entries ? entries : 1, sizeof *g_entries);
    g_glyphs = calloc(glyphs ? glyphs : 1, sizeof *g_glyphs);
    if (!g_entries || !g_glyphs) { free(g_entries); free(g_glyphs); g_entries = NULL; g_glyphs = NULL; free(buf); return; }
    const uint8_t *blob = p + (size_t)entries * 38;
    // Glyph records sit between the entries and the blob; walk them first to find where the blob starts.
    const uint8_t *g = blob;
    for (uint32_t i = 0; i < glyphs; i++) {
        if (g + 2 > end) goto bad;
        uint16_t ll = rd16(g);
        if (g + 2 + ll + (size_t)cell * cell * 4 > end) goto bad;
        uint16_t keep = ll < sizeof g_glyphs[i].label - 1 ? ll : sizeof g_glyphs[i].label - 1;
        memcpy(g_glyphs[i].label, g + 2, keep);
        g_glyphs[i].label[keep] = 0;
        g_glyphs[i].rgba = g + 2 + ll;
        g += 2 + ll + (size_t)cell * cell * 4;
    }
    blob = g;
    if (blob + blob_size > end) goto bad;
    for (uint32_t i = 0; i < entries; i++) {
        const uint8_t *r = p + (size_t)i * 38;
        Entry *e = &g_entries[i];
        e->hash = rd64(r);
        e->w = rd16(r + 8); e->h = rd16(r + 10);
        e->kind = r[12]; e->slot = r[13];
        e->rx = rd16(r + 14); e->ry = rd16(r + 16); e->rw = rd16(r + 18); e->rh = rd16(r + 20);
        uint32_t xo = rd32(r + 22), xs = rd32(r + 26), po = rd32(r + 30), ps = rd32(r + 34);
        e->xbox = xs && xo + xs <= blob_size ? blob + xo : NULL;
        e->xbox_size = xs;
        e->ps = ps && po + ps <= blob_size ? blob + po : NULL;
        e->ps_size = ps;
    }
    g_entry_count = entries;
    g_glyph_count = glyphs;
    g_glyph_cell = cell;
    g_file = buf;
    LOG("[texpatch] %s: %u prompt textures, %u key glyphs\n", path, entries, glyphs);
    return;
bad:
    free(g_entries); free(g_glyphs);
    g_entries = NULL; g_glyphs = NULL;
    free(buf);
}

// ------------------------------------------------------------------ current prompt state
static _Atomic bool g_last_pad;  // the overlay's rule: the last device that produced input (menu.mm)

void texpatch_note_device(bool pad) { g_last_pad = pad; }

// Effective family: 0 Nintendo, 1 Xbox, 2 PlayStation, 3 keyboard.
static int family(void) { return g_last_pad ? input_pad_family() : 3; }

uint64_t texpatch_state(void) {
    // A fingerprint over everything that decides what a prompt shows: the last device, the pad family and
    // the two binding tables (a rebind must re-stamp the keyboard caps). FNV-1a over the values, folded
    // into a counter-shaped value that is never 0.
    uint64_t h = 1469598103934665603ull;
    h = (h ^ (uint64_t)(g_last_pad ? 1 : 0)) * 1099511628211ull;
    h = (h ^ (uint64_t)(input_pad_family() + 4)) * 1099511628211ull;
    h = (h ^ (uint64_t)(bind_layout() + 4)) * 1099511628211ull;
    for (int i = 0; i < BIND_KEY_COUNT; i++) h = (h ^ (uint16_t)g_bind_key[i]) * 1099511628211ull;
    for (int i = 0; i < BIND_PAD_COUNT; i++) h = (h ^ (uint16_t)g_bind_pad[i]) * 1099511628211ull;
    return (h ^ (h >> 31)) | 1;
}

static const Entry *find(uint64_t hash) {
    load();
    for (uint32_t i = 0; i < g_entry_count; i++)
        if (g_entries[i].hash == hash) return &g_entries[i];
    return NULL;
}

bool texpatch_knows(uint64_t guest_hash) { return find(guest_hash) != NULL; }

// ------------------------------------------------------------------ small block encoders
// The keyboard caps are composed at stamp time, so their blocks have to be encoded here. The art is
// flat (a cap, a border, a glyph), so the simple forms are plenty: per-channel min/max endpoints, the
// nearer palette entry per texel.
static uint16_t q565(uint8_t r, uint8_t g, uint8_t b) {
    return (uint16_t)((r >> 3) << 11 | (g >> 2) << 5 | (b >> 3));
}
static void un565(uint16_t v, uint8_t rgb[3]) {
    uint8_t r = (v >> 11) & 31, g = (v >> 5) & 63, b = v & 31;
    rgb[0] = (r << 3) | (r >> 2); rgb[1] = (g << 2) | (g >> 4); rgb[2] = (b << 3) | (b >> 2);
}

// One BC4 block (8 bytes) from 16 single-channel values in row-major order: endpoints are the extremes,
// indices pick the nearest of the interpolated palette (the a0 > a1 form, all 8 entries interpolated).
// This is also the alpha half of a BC3 block and each half of a BC5 block.
static void bc4_block(const uint8_t vals[16], uint8_t out[8]) {
    uint8_t vmin = 255, vmax = 0;
    for (int i = 0; i < 16; i++) {
        if (vals[i] < vmin) vmin = vals[i];
        if (vals[i] > vmax) vmax = vals[i];
    }
    out[0] = vmax; out[1] = vmin;
    uint64_t bits = 0;
    if (vmax > vmin) {
        uint8_t pal[8];
        for (int i = 0; i < 8; i++) pal[i] = (uint8_t)(((7 - i) * vmax + i * vmin) / 7);
        for (int i = 0; i < 16; i++) {
            int best = 0, bd = 1 << 30;
            for (int j = 0; j < 8; j++) { int d = abs((int)pal[j] - vals[i]); if (d < bd) { bd = d; best = j; } }
            bits |= (uint64_t)best << (3 * i);
        }
    }
    for (int i = 0; i < 6; i++) out[2 + i] = (uint8_t)(bits >> (8 * i));
}

static void bc3_block(const uint8_t *tex, uint32_t stride, uint8_t out[16]) {
    // Alpha: the BC4 encoding of the texels' alpha channel.
    uint8_t avals[16];
    for (int i = 0; i < 16; i++) avals[i] = tex[(i / 4) * stride + (i % 4) * 4 + 3];
    bc4_block(avals, out);
    // Color: endpoints from the per-channel extremes, quantized; the 4-color form needs c0 > c1 as integers.
    uint8_t mn[3] = {255, 255, 255}, mx[3] = {0, 0, 0};
    for (int i = 0; i < 16; i++) {
        const uint8_t *px = tex + (i / 4) * stride + (i % 4) * 4;
        for (int c = 0; c < 3; c++) { if (px[c] < mn[c]) mn[c] = px[c]; if (px[c] > mx[c]) mx[c] = px[c]; }
    }
    uint16_t c0 = q565(mx[0], mx[1], mx[2]), c1 = q565(mn[0], mn[1], mn[2]);
    if (c0 < c1) { uint16_t t = c0; c0 = c1; c1 = t; }
    if (c0 == c1 && c0 < 0xFFFF) c0++;
    out[8] = (uint8_t)c0; out[9] = (uint8_t)(c0 >> 8);
    out[10] = (uint8_t)c1; out[11] = (uint8_t)(c1 >> 8);
    uint8_t e0[3], e1[3], pal[4][3];
    un565(c0, e0); un565(c1, e1);
    memcpy(pal[0], e0, 3); memcpy(pal[1], e1, 3);
    for (int c = 0; c < 3; c++) { pal[2][c] = (uint8_t)((2 * e0[c] + e1[c]) / 3); pal[3][c] = (uint8_t)((e0[c] + 2 * e1[c]) / 3); }
    uint32_t cbits = 0;
    for (int i = 0; i < 16; i++) {
        const uint8_t *px = tex + (i / 4) * stride + (i % 4) * 4;
        int best = 0, bd = 1 << 30;
        for (int j = 0; j < 4; j++) {
            int d = 0;
            for (int c = 0; c < 3; c++) { int v = (int)pal[j][c] - px[c]; d += v * v; }
            if (d < bd) { bd = d; best = j; }
        }
        cbits |= (uint32_t)best << (2 * i);
    }
    out[12] = (uint8_t)cbits; out[13] = (uint8_t)(cbits >> 8); out[14] = (uint8_t)(cbits >> 16); out[15] = (uint8_t)(cbits >> 24);
}

// Encode an rw x rh RGBA canvas into the region's blocks of the linear buffer (block rows of `row`
// bytes) as BC3 - the keyboard path for picture-format (BC3) icons.
static void stamp_rgba(const Entry *e, const uint8_t *canvas, uint8_t *buf, uint32_t row) {
    uint32_t rbw = (e->rw + 3) / 4, rbh = (e->rh + 3) / 4;
    uint8_t tex[16 * 4];
    for (uint32_t by = 0; by < rbh; by++)
        for (uint32_t bx = 0; bx < rbw; bx++) {
            // Edge blocks sample the canvas clamped, so a region that is not a multiple of 4 still encodes.
            for (int y = 0; y < 4; y++)
                for (int x = 0; x < 4; x++) {
                    uint32_t sx = bx * 4 + x < e->rw ? bx * 4 + x : e->rw - 1;
                    uint32_t sy = by * 4 + y < e->rh ? by * 4 + y : e->rh - 1;
                    memcpy(tex + (y * 4 + x) * 4, canvas + ((size_t)sy * e->rw + sx) * 4, 4);
                }
            uint8_t *dst = buf + ((size_t)(e->ry / 4 + by) * row) + (size_t)(e->rx / 4 + bx) * 16;
            bc3_block(tex, 16, dst);
        }
}

// Copy pregenerated region blocks (stored as a tight rectangle of blocks, in the texture's own format)
// into the buffer.
static void stamp_blocks(const Entry *e, const uint8_t *blocks, uint8_t *buf, uint32_t row, uint32_t bpb) {
    uint32_t rbw = (e->rw + 3) / 4, rbh = (e->rh + 3) / 4;
    for (uint32_t by = 0; by < rbh; by++)
        memcpy(buf + (size_t)(e->ry / 4 + by) * row + (size_t)(e->rx / 4) * bpb,
               blocks + (size_t)by * rbw * bpb, (size_t)rbw * bpb);
}

// The keyboard path for BC5 icons: the glyph mask (one byte per texel of the region) is encoded into
// only the R half (the first 8 bytes) of each block. The G half - the button body - is the stock data
// already sitting in the buffer, and stays byte for byte what the game shipped.
static void stamp_mask_r(const Entry *e, const uint8_t *mask, uint8_t *buf, uint32_t row, uint32_t bpb) {
    uint32_t rbw = (e->rw + 3) / 4, rbh = (e->rh + 3) / 4;
    uint8_t vals[16];
    for (uint32_t by = 0; by < rbh; by++)
        for (uint32_t bx = 0; bx < rbw; bx++) {
            for (int y = 0; y < 4; y++)
                for (int x = 0; x < 4; x++) {
                    uint32_t sx = bx * 4 + x < e->rw ? bx * 4 + x : e->rw - 1;
                    uint32_t sy = by * 4 + y < e->rh ? by * 4 + y : e->rh - 1;
                    vals[y * 4 + x] = mask[(size_t)sy * e->rw + sx];
                }
            uint8_t *dst = buf + ((size_t)(e->ry / 4 + by) * row) + (size_t)(e->rx / 4 + bx) * bpb;
            bc4_block(vals, dst);
        }
}

// ------------------------------------------------------------------ glyph lookup
static bool ci_equal(const char *a, const char *b) {  // case-insensitive strcmp
    while (*a && *b) {
        char x = *a++, y = *b++;
        if (x >= 'A' && x <= 'Z') x += 32;
        if (y >= 'A' && y <= 'Z') y += 32;
        if (x != y) return false;
    }
    return *a == *b;
}

// Find the cap art for a bind_key_label() spelling. SDL's names are longer than a cap wants ("Left Shift",
// "Keypad 0"), so after the exact tries, fall back to the name without its side / device prefix, then to the
// strip's "?" glyph (the generator always ships one).
static const Glyph *glyph_for(const char *label) {
    const Glyph *mark = NULL;
    for (uint32_t i = 0; i < g_glyph_count; i++) {
        if (!strcmp(g_glyphs[i].label, label)) return &g_glyphs[i];
        if (!strcmp(g_glyphs[i].label, "?")) mark = &g_glyphs[i];
    }
    for (uint32_t i = 0; i < g_glyph_count; i++)
        if (ci_equal(g_glyphs[i].label, label)) return &g_glyphs[i];
    const char *short_label = label;
    if (!strncmp(label, "Left ", 5) || !strncmp(label, "Right ", 6)) short_label = strchr(label, ' ') + 1;
    else if (!strncmp(label, "Keypad ", 7)) short_label = label + 7;
    if (short_label != label)
        for (uint32_t i = 0; i < g_glyph_count; i++)
            if (!strcmp(g_glyphs[i].label, short_label) || ci_equal(g_glyphs[i].label, short_label)) return &g_glyphs[i];
    return mark;
}

// ------------------------------------------------------------------ the stamp itself
bool texpatch_apply(uint64_t guest_hash, uint32_t w, uint32_t h, uint32_t row, uint32_t bpb, uint32_t bw,
                    uint32_t bh, uint8_t *buf) {
    const Entry *e = find(guest_hash);
    if (!e) return false;
    if (bw != 4 || bh != 4 || bpb != kind_bpb(e->kind)) return true;  // known, but not its block layout
    if (e->w != w || e->h != h) return true;  // a hash collision or a changed game version: leave it stock
    int fam = family();
    if (fam == 0) return true;  // a Nintendo pad prompts with the stock icons
    if (fam == 1 || fam == 2) {  // a pad: the pregenerated family art, when the generator made some
        const uint8_t *blocks = fam == 1 ? e->xbox : e->ps;
        if (blocks) stamp_blocks(e, blocks, buf, row, bpb);
        return true;
    }
    // Keyboard: draw the cap of the key bound to this button right now.
    if (e->slot == SLOT_FIXED || e->slot >= BIND_PAD_COUNT) return true;  // capture & co. have no key
    int16_t sc = g_bind_key[e->slot];
    if (!sc) return true;  // unbound: no prompt to draw
    const Glyph *g = glyph_for(bind_key_label(sc));
    if (!g || !g_glyph_cell) return true;
    if (e->kind == KIND_BC5) {
        // A BC5 icon is two masks (G the body, R the glyph): the cap becomes a glyph mask - its bright
        // legend and border over its dark face - written into the R half of each block only.
        uint8_t *mask = malloc((size_t)e->rw * e->rh);
        if (!mask) return true;
        for (uint32_t y = 0; y < e->rh; y++)
            for (uint32_t x = 0; x < e->rw; x++) {
                uint32_t sx = x * g_glyph_cell / e->rw, sy = y * g_glyph_cell / e->rh;
                const uint8_t *px = g->rgba + ((size_t)sy * g_glyph_cell + sx) * 4;
                int lum = (px[0] * 3 + px[1] * 6 + px[2]) / 10;
                mask[(size_t)y * e->rw + x] = px[3] && lum >= 96 ? 255 : 0;
            }
        stamp_mask_r(e, mask, buf, row, bpb);
        free(mask);
        return true;
    }
    if (e->kind != KIND_BC3) return true;  // no keyboard composition for the other formats (yet)
    // Scale the square cap art into the region (nearest texel; the caps are flat art, so this stays crisp).
    uint8_t *canvas = malloc((size_t)e->rw * e->rh * 4);
    if (!canvas) return true;
    for (uint32_t y = 0; y < e->rh; y++)
        for (uint32_t x = 0; x < e->rw; x++) {
            uint32_t sx = x * g_glyph_cell / e->rw, sy = y * g_glyph_cell / e->rh;
            memcpy(canvas + ((size_t)y * e->rw + x) * 4, g->rgba + ((size_t)sy * g_glyph_cell + sx) * 4, 4);
        }
    stamp_rgba(e, canvas, buf, row);
    free(canvas);
    return true;
}
