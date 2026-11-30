"""resolve_0048.py TREE - 0048 (shared-gu fork) on the 0047 prefix tree: resolves ITS conflicts in place by rule, so every line the
earlier members put in the tree survives (no whole-file copies: a copy made before a later hook was added silently reverts it).
Review of OTS-106, 2nd re-review."""
import os, re, subprocess, sys
tree = sys.argv[1]
here = os.path.dirname(os.path.abspath(__file__))
pat = re.compile(r"<<<<<<< [^\n]*\n(.*?)=======\n(.*?)>>>>>>> [^\n]*\n", re.S)
D = "zig/src/families/flashnext/"

def sub(rel, fns):
    p = os.path.join(tree, rel); s = open(p).read(); it = iter(fns)
    s = pat.sub(lambda m: next(it)(m.group(1), m.group(2)), s)
    assert "<<<<<<<" not in s, rel
    open(p, "w").write(s)

# ours = the prefix tree (upstream + earlier members), theirs = 0048's text
sub(D + "cuda_batch.zig", [lambda o, t: o + "\n".join(t.split("\n")[1:])])          # pairs from the scratch, plus 0048's e and plan
sub(D + "cuda_batch_state.zig", [lambda o, t: """        // one buffer: a stitched weight's [gate; up] rows, or a split rank's gate and up halves end to end
        s.shared_gate = try s.add(gpa, d, cap * 2 * z.shared * 2);
        s.shared_up = s.shared_gate + cap * z.shared * 2;
        s.shared_act = try s.add(gpa, d, cap * z.shared * 2);
"""])
sub(D + "cuda_mixed_experts.zig", [lambda o, t: t])                                  # 0048 moves shared_width itself
sub(D + "cuda_moe_native.zig", [lambda o, t: t])                                     # the y clear moves into 0048's prefix()
sub("zig/src/platform/environment_flashnext_test.zig", [
    lambda o, t: 'test "Flash Next strict env: the table holds all 51 settings: 32 switches, 13 integers, 1 real, 5 structured" {\n',
    lambda o, t: "    try t.expectEqual([4]usize{ 32, 13, 1, 5 }, counts);\n"])
for script, arg in (("envtest.py", tree), ("tsv.py", tree)):
    r = subprocess.run([sys.executable, os.path.join(here, script), arg], capture_output=True, text=True)
    if r.returncode: raise SystemExit(r.stdout + r.stderr)
print("0048 resolved by rule")
