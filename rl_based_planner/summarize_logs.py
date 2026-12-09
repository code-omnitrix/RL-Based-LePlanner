"""Tabulate the last [val] line (and last train line) of training logs.

    py rl_based_planner/summarize_logs.py data/runs/probe/*.log
"""

import re
import sys
from pathlib import Path


def parse(line):
    return {k: float(v) for k, v in re.findall(r'([A-Za-z_0-9]+) (-?[\d.]+(?:e-?\d+)?|nan)', line)}


def main():
    cols_val = ['d1', 'dH', 'arr_q1', 'arr_q5', 'arr_qmax_pad', 'viol1', 'viol', 'viol1_pad']
    cols_tr = ['r_dist', 'pen', 'viol', 'grad']
    print(f'{"run":24s}' + ''.join(f'{c:>13s}' for c in cols_val)
          + ''.join(f'{"tr_" + c:>10s}' for c in cols_tr))
    for path in sys.argv[1:]:
        lines = Path(path).read_text(errors='replace').splitlines()
        vals = [parse(x) for x in lines if '[val]' in x]
        trs = [parse(x) for x in lines if x.startswith(('step', 'iter'))]
        if not vals:
            print(f'{Path(path).stem:24s} (no validation yet)')
            continue
        v, t = vals[-1], trs[-1] if trs else {}
        print(f'{Path(path).stem:24s}'
              + ''.join(f'{v.get(c, float("nan")):13.4f}' for c in cols_val)
              + ''.join(f'{t.get(c, float("nan")):10.4f}' for c in cols_tr))


if __name__ == '__main__':
    main()
