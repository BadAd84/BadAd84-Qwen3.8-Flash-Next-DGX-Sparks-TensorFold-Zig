import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from edit import Tree
t = Tree(sys.argv[1]); D = "zig/src/families/flashnext/"
# RETIRED.md (OTS-211): 0008's part-sizing piece is absorbed by #4801 (cb440a08), so its test and the pieces' guards are not
# carried; the shared-direct write-back and TF_FLASHNEXT_HEAD_PIECE stay, with their own bound (cuda_scratch_sizes.zig).
t.delete(D + "cuda_part_rows_test.zig")
t.sub(D + "cuda_batch.zig", '    _ = @import("cuda_part_rows_test.zig");\n', "")
t.resub(D + "cuda_mtp_pieces.zig", r"            // [^\n]*\n            if \(2 \* streams \* m > sizes\.partRows\(ps\.cap\)\) return error\.UnexpectedTensor;\n", "")
t.resub(D + "cuda_mtp_pieces.zig", r"            // [^\n]*\n            if \(2 \* streams \* tot > sizes\.partRows\(ps\.cap\)\) return error\.UnexpectedTensor;\n", "")
t.done()
