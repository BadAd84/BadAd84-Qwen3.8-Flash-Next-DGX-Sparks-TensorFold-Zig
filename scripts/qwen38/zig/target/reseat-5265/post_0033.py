import os, subprocess, sys
# a serving-pin patch: the pins of every file the series has changed so far are recomputed for this seat (pins.py)
here = os.path.dirname(os.path.abspath(__file__))
r = subprocess.run([sys.executable, os.path.join(here, "pins.py"), sys.argv[1]], capture_output=True, text=True)
print(r.stdout.strip() or r.stderr.strip())
