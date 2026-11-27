"""Shared body of resolve_NNNN.py: copy the saved resolution files (NNNN/<repo path>) over the tree."""
import os, shutil, sys
def run(here, nnnn, tree):
    root = os.path.join(here, nnnn)
    n = 0
    for d, _, fs in os.walk(root):
        for f in fs:
            src = os.path.join(d, f)
            dst = os.path.join(tree, os.path.relpath(src, root))
            shutil.copyfile(src, dst); n += 1
    print(f"copied {n} resolved files")
