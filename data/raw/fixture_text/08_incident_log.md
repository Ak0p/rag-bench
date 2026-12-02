---
title: Incident log
date: 2024-09-12
---

# Incident log

The March 2025 outage began when the north mast power supply failed. The weather
station's backup battery kept the dome temperature channel alive, but the wind
channel stopped for two nights. The `quality_check` pipeline job was paused
because the dome temperature series had a gap.

The 2024 November incident was different: a calibration frame was written with
the wrong reference lamp. The error was found during the next calibration and
the affected files were recalibrated. No released catalogue file was affected.

The 2025 February outage was caused by a failed mast power supply as well. It
lasted eighteen hours, which is the full backup battery life. The observatory
replaced the supply and added a second battery in April 2025.

Every incident is reviewed by the director and by the instrument engineer. The
review records the cause, the affected collections, and the corrective action.
