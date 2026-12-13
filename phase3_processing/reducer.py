#!/usr/bin/env python3
"""
Hadoop Streaming Reducer: Final accident count and average severity per State.

Input (sorted by State):
    <State>\t<sev_sum>,<count>

Output:
    <State>\t<total_count>\t<avg_severity>
"""

import sys


def main():
    current_state = None
    sev_sum = 0
    count = 0

    for line in sys.stdin:
        line = line.strip()
        if not line or "\t" not in line:
            continue
        state, val = line.split("\t", 1)
        try:
            s_str, c_str = val.split(",", 1)
            s_val, c_val = int(s_str), int(c_str)
        except ValueError:
            continue

        if state == current_state:
            sev_sum += s_val
            count += c_val
        else:
            if current_state is not None and count > 0:
                avg_sev = sev_sum / count
                sys.stdout.write(f"{current_state}\t{count}\t{avg_sev:.4f}\n")
            current_state = state
            sev_sum = s_val
            count = c_val

    if current_state is not None and count > 0:
        avg_sev = sev_sum / count
        sys.stdout.write(f"{current_state}\t{count}\t{avg_sev:.4f}\n")


if __name__ == "__main__":
    main()
