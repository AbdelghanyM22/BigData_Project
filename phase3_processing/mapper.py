#!/usr/bin/env python3
"""
Hadoop Streaming Mapper: US Accidents per State & Severity Sum.

Reads CSV rows from stdin and emits:
    <State>\t<Severity>,1

Column indices default to the exported 2-column benchmark CSV (State=0, Severity=1),
or can be overridden via environment variables STATE_IDX and SEV_IDX
(e.g., STATE_IDX=14 SEV_IDX=2 for the raw 46-column US_Accidents CSV).
"""

import csv
import os
import sys

STATE_IDX = int(os.environ.get("STATE_IDX", "0"))
SEV_IDX = int(os.environ.get("SEV_IDX", "1"))


def main():
    reader = csv.reader(sys.stdin)
    for row in reader:
        if len(row) <= max(STATE_IDX, SEV_IDX):
            continue
        state = row[STATE_IDX].strip()
        sev_raw = row[SEV_IDX].strip()
        if not state or state == "State" or sev_raw == "Severity":
            continue
        try:
            sev = int(float(sev_raw))
        except ValueError:
            continue
        if 1 <= sev <= 4:
            sys.stdout.write(f"{state}\t{sev},1\n")


if __name__ == "__main__":
    main()
