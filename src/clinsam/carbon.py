"""CodeCarbon wrapper: measure the energy and CO2 of an experiment run.

    with track("clinsam_sam2_kvasir", output_dir="results"):
        ...run the experiment...

Each run appends one row to ``results/emissions.csv`` (duration, energy in kWh, emissions in
kg CO2-eq, hardware, region). That file is the Review 1 sustainability evidence.

On Colab, CodeCarbon detects the cloud provider and region by itself (online mode). Pass
``country_iso_code`` (e.g. "IND") to use offline mode with a fixed country instead. If CodeCarbon
is not installed, the run still works and a warning says nothing was logged.
"""

from __future__ import annotations

import warnings
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def track(project: str, output_dir: str | Path = "results", output_file: str = "emissions.csv",
          enabled: bool = True, country_iso_code: str | None = None):
    if not enabled:
        yield None
        return
    try:
        import codecarbon
    except ImportError:
        warnings.warn("codecarbon is not installed: emissions were NOT logged (pip install codecarbon)")
        yield None
        return
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    # CSV output is CodeCarbon's default; save_to_file is deprecated in CodeCarbon 3.x.
    common = dict(project_name=project, output_dir=str(output_dir), output_file=output_file, log_level="error")
    if country_iso_code:
        tracker = codecarbon.OfflineEmissionsTracker(country_iso_code=country_iso_code, **common)
    else:
        tracker = codecarbon.EmissionsTracker(**common)
    tracker.start()
    try:
        yield tracker
    finally:
        kg = tracker.stop()
        if kg is not None:
            print(f"[carbon] {project}: {kg:.6f} kg CO2-eq -> {Path(output_dir) / output_file}")
