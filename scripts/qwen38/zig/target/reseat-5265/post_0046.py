import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from edit import Tree
t = Tree(sys.argv[1]); D = "zig/src/families/flashnext/"
G = D + "cuda_int4_gather.zig"
t.sub(G, "/// A gathered matrix's columns: whole n8 tiles, in bounds, groups of 64 or 128 inside the source's groups of 128.", "/// A gathered matrix's columns: whole n8 tiles, in bounds, groups of 128 (a group of 64 has no kernel upstream: refused by name).")
t.sub(G, "    if (gs != 64 and gs != 128) return error.BadSlice;", "    if (gs != int4.checkpoint_group) return error.UnsupportedGroup;")
t.sub(G, "/// Those columns' scales: fp16 bits [cols.len/8][k/gs][8] (a group of 64 repeats its group of 128's scale).", "/// Those columns' scales: fp16 bits [cols.len/8][k/gs][8].")
t.done()
