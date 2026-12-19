# Retired from main-57554ff216-r5-dev

None. A line is added only with the upstream SHA and the evidence that the base behaves the same without the patch.

## Consolidated, not absorbed (OTS-1929)
0020, 0022, 0028, 0040, 0045, 0047 and 0061 (serving pins) and the tsv rows of 0064 are one recompute, `0065-serving-pins.patch`. Each of the old files changed only hashes, so a single recompute after the last code patch gives the same fixture. No upstream commit is involved.
