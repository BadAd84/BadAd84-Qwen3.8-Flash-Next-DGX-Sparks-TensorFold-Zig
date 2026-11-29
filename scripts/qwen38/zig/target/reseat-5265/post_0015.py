import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import edit
t = edit.Tree(sys.argv[1])
edit.kv8_stubs(t, "zig/src/families/flashnext/cuda_mtp_prefill_test.zig", 15, 15, 11)  # the page table joins the Kv8 launches
t.done()
