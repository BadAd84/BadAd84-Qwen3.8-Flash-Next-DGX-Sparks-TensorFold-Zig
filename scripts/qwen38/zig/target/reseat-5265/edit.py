"""Helpers for post_NNNN.py hooks: assertive text edits on a tree."""
import os, re, sys
class Tree:
    def __init__(self, root): self.root = root; self.n = 0
    def path(self, rel): return os.path.join(self.root, rel)
    def sub(self, rel, old, new, count=1):
        s = open(self.path(rel)).read()
        assert old in s, f"{rel}: {old[:70]!r} not found"
        open(self.path(rel), "w").write(s.replace(old, new, count)); self.n += 1
    def resub(self, rel, pat, new, count=0):
        s = open(self.path(rel)).read(); t, k = re.subn(pat, new, s, count=count)
        assert k, f"{rel}: {pat[:70]!r} not found"
        open(self.path(rel), "w").write(t); self.n += 1
    def delete(self, rel):
        os.remove(self.path(rel)); self.n += 1
    def done(self): print(f"{self.n} post edits")

def kv8_stubs(t, rel, prep, chunks, fused):
    """The fake tower serves no --kv-cache fp8: stubs for the Kv8 launches, with the argument counts of this seat."""
    import re
    s = open(t.path(rel)).read()
    s = re.sub(r"    pub fn attn(PrepKv8|ChunksKv8|FusedKv8)\(.*?\n    }\n\n?", "", s, flags=re.S)
    def stub(name, n):
        return f"    pub fn {name}(_: @This(), " + ", ".join(["_: anytype"] * n) + ") !void {\n        unreachable; // the fake tower serves no --kv-cache fp8\n    }\n\n"
    at = s.index("    pub fn attnPrep(_: @This(),")
    s = s[:at] + stub("attnPrepKv8", prep) + stub("attnChunksKv8", chunks) + stub("attnFusedKv8", fused) + s[at:]
    open(t.path(rel), "w").write(s); t.n += 1

def maybe_sub(t, rel, old, new):
    s = open(t.path(rel)).read()
    if old in s:
        open(t.path(rel), "w").write(s.replace(old, new, 1)); t.n += 1
        return True
    return False
Tree.maybe_sub = lambda self, rel, old, new: maybe_sub(self, rel, old, new)

def append(t, rel, text):
    s = open(t.path(rel)).read()
    if not s.endswith("\n"): s += "\n"
    open(t.path(rel), "w").write(s + text); t.n += 1
Tree.append = lambda self, rel, text: append(self, rel, text)

def create(t, rel, text):
    assert not os.path.exists(t.path(rel)), rel
    open(t.path(rel), "w").write(text); t.n += 1
Tree.create = lambda self, rel, text: create(self, rel, text)
