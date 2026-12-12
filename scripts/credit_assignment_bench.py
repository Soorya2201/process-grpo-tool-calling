"""Blame-localisation benchmark for turn-level credit assignment (CPU, ~1 min).

    python scripts/credit_assignment_bench.py [--quick] [--json results/credit_assignment_bench.json]
"""

from tau_rlvr.credit_bench import main

if __name__ == "__main__":
    main()
