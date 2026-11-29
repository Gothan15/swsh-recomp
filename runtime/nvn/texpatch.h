// Button-prompt texture patching: replace the game's Switch button icons with the prompts of the device the
// player is actually using (keyboard keys, an Xbox pad, a PlayStation pad). The patch data comes from a file the
// player generates from their own romfs with tools/make_prompts.py; see texpatch.c for the loader and stamper.
#pragma once
#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Called from menu_handle_event() (runtime/ui/menu.mm) for the events that already drive its own "last device"
// flag: true when a gamepad button was pressed, false when a key was pressed. Only the transitions matter.
void texpatch_note_device(bool pad);

// A generation counter for the effective prompt state: last device (keyboard vs pad), pad family
// (input_pad_family()) and every entry of the binding tables. It only ever grows, and it is never 0, so a
// texture backend whose stored generation differs (or is still 0) has to be uploaded again to pick up the
// current prompts. Cheap: a short fingerprint over the binding tables, recomputed on each call.
uint64_t texpatch_state(void);

// True when the patch file holds an entry for this guest-texture hash. textures.c asks before deciding that an
// unchanged texture can stay uploaded across a prompt-state change.
bool texpatch_knows(uint64_t guest_hash);

// Stamp the current device's prompts into a freshly deswizzled level-0 buffer, when the texture is a known
// prompt texture. Called from upload_texture() (runtime/nvn/vulkan/textures.c) with the hash it already
// computed and the guest format's block metrics. Pad prompts are pregenerated blocks, copied for any block
// format; keyboard prompts are composed here for BC3 (kind 1) and BC5 (kind 2) textures - anything else,
// an unknown hash, or a missing patch file leaves the buffer untouched. Returns true when the texture was
// a prompt texture (patched, or deliberately left stock for the current device).
bool texpatch_apply(uint64_t guest_hash, uint32_t w, uint32_t h, uint32_t row, uint32_t bpb, uint32_t bw,
                    uint32_t bh, uint8_t *buf);

// ------------------------------------------------------------------ patch file (prompts.bin)
// Written by tools/make_prompts.py from the player's own romfs (the button icons live in the layout .arc
// files, timg/__Combined.bntx, one BRTI texture per icon). All integers little-endian.
//
//   header:  u32 magic 'PMTX', u16 version (= 1), u16 flags (= 0),
//            u32 entry_count, u32 glyph_count, u32 glyph_cell (texels, square key-cap art),
//            u32 blob_size (bytes of the blob section after the tables)
//   entries: entry_count records of
//            u64 guest_hash   hash_full (textures.c) over the texture's guest bytes
//            u16 width, u16 height   texels of the texture the entry applies to
//            u8  kind         the texture's block format: 1 = BC3, 2 = BC5, 3 = BC1, 4 = BC4, 5 = BC2,
//                             6 = BC7. The blob's blocks are always in this format.
//            u8  slot         BIND_* index of the button this icon prompts for,
//                             0xFE = a fixed icon (capture, home: no per-device key exists,
//                             only the family art applies), 0xFF = unused
//            u16 rx, u16 ry, u16 rw, u16 rh   the icon's region (texels) inside the texture;
//                             the whole texture when the icon uploads on its own (the usual case)
//            u32 xbox_off, u32 xbox_size   the region's blocks for an Xbox pad,
//            u32 ps_off,  u32 ps_size     same for a PlayStation pad
//                             (offsets relative to the start of the blob section; size 0 = no art,
//                             the stock icon stays for that family). For BC5 entries the blocks carry
//                             the stock G channel (the button body) with a redrawn R glyph.
//   glyphs:  glyph_count records of
//            u16 label_len, label bytes (the bind_key_label() spelling: "A", "Space", "Left Shift", ...),
//            then glyph_cell * glyph_cell RGBA8 texels of that key's cap, drawn by the generator
//   blob:    the pregenerated region blocks the entry offsets point into. A region's blocks are stored
//            as a rectangle: ceil(rw / 4) blocks per row, ceil(rh / 4) rows, no padding between rows.
//
// Keyboard composition by kind: BC3 entries get the cap drawn as a picture (the glyph's RGBA, BC3-encoded
// here). BC5 entries are two masks - G is the button body, R the glyph on it - so only the R half of each
// block is rewritten, from a mask derived from the cap (its bright legend on the dark cap); the G half,
// and with it the stock body, is preserved byte for byte. Other kinds keep the stock icon on a keyboard.

#ifdef __cplusplus
}
#endif
