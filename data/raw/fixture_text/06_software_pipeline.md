---
title: Data processing pipeline
date: 2024-07-14
---

# Data processing pipeline

The pipeline has four jobs: `ingest`, `calibrate`, `quality_check`, and
`publish`. The `ingest` job copies raw observation files into the archive and
writes their checksums. The `calibrate` job applies the correction table and
produces the calibrated files used by the weather report and by the catalogue.

The `quality_check` job compares each calibrated file with the previous night's
reference. If the difference is above the threshold, the job marks the file for
manual review and does not run `publish`. The `publish` job writes the released
catalogue for public users.

In March 2025 the `quality_check` job was paused for four days after a failed
mast power supply produced a gap in the dome temperature series. The pipeline
resumed after the weather station logger file was restored.

The pipeline is orchestrated by a small scheduler. Every job emits a JSON line
with its name, duration, input count, and output count.
