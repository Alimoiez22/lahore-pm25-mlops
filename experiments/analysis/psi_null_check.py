"""Post hoc diagnostic, added AFTER the replay had been run and read (2026-12-02).

Question: how large is the PSI between two samples of the SAME distribution when the
samples are as small as the monitoring windows of this project? If it is often above the
alarm level, a PSI alarm on such windows says little.

The script draws both samples from one standard normal distribution, with the sample
sizes seen in `replay_windows.csv`, and writes the result to
`experiments/results/psi_null_simulation.csv`. It changes no threshold and no policy.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from common import RESULTS, config

from pm25.meta import run_metadata, write_json
from pm25.monitor.drift import psi

N_REPEATS = 2000
SIZES = [(300, 50), (550, 50), (150, 55), (300, 500), (3000, 500), (3000, 5000)]


def main() -> None:
    cfg = config()
    mon = cfg.monitoring
    rng = np.random.default_rng(cfg.train.seed)
    records = []
    for n_ref, n_cur in SIZES:
        values = np.array(
            [
                psi(rng.normal(size=n_ref), rng.normal(size=n_cur), mon.psi_bins)
                for _ in range(N_REPEATS)
            ]
        )
        records.append(
            {
                "n_reference": n_ref,
                "n_window": n_cur,
                "bins": mon.psi_bins,
                "repeats": N_REPEATS,
                "mean_psi_no_shift": float(values.mean()),
                "median_psi_no_shift": float(np.median(values)),
                "p95_psi_no_shift": float(np.quantile(values, 0.95)),
                "share_at_or_above_alarm": float(np.mean(values >= mon.psi_alarm)),
                "alarm_level": mon.psi_alarm,
            }
        )
    out = RESULTS / "psi_null_simulation.csv"
    pd.DataFrame(records).to_csv(out, index=False, lineterminator="\n", float_format="%.4g")
    write_json(
        RESULTS / "metadata_psi_null.json",
        run_metadata(seed=cfg.train.seed, stage="psi_null", config_hash=cfg.hash()),
    )
    print(pd.DataFrame(records).to_string(index=False))


if __name__ == "__main__":
    main()
