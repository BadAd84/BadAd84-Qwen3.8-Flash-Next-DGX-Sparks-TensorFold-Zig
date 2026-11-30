import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from edit import Tree
t = Tree(sys.argv[1]); D = "zig/src/families/flashnext/"
# groups of 64 have no kernel on upstream's fn_int4.cu (see post_0021.py): the dense head path takes groups of 128 only
t.sub(D + "cuda_batch.zig", "if (m4.gs == 64 or m4.gs == 128) {", "if (m4.gs != @import(\"cuda_int4.zig\").checkpoint_group) return error.UnsupportedGroup;\n                {")
t.done()
