---
title: Weather station maintenance
date: 2024-05-09
---

# Weather station maintenance

The weather station on the north mast is shared with the lake authority. It
reports wind speed, wind direction, humidity, and dome temperature every minute.
The dome temperature sensor is the same model used inside the telescope dome,
so the two readings can be compared directly.

Marek Dolny services the station every quarter. The service replaces the
humidity filter, checks the wind vane bearing, and downloads the raw logger
file. The logger file is attached to the night log and to the weekly weather
report.

The station has a backup battery that lasts eighteen hours. If the mast power
fails, the battery keeps the dome temperature channel alive but the wind channel
stops. The 2025 February outage was caused by a failed mast power supply, and
the wind channel was missing for two nights.

The weekly weather report is produced by the pipeline job `weather_report`,
which reads the logger file and the calibrated dome temperature series.
