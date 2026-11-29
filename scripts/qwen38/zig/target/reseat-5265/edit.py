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
