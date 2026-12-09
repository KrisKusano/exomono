# Pilot B Engineering & Calibration Report

- **Selection Bias:** Mode B target selection enforces logg >= 3.5 (excluding RGB and red-clump giants to suppress granulation/asteroseismic false single events), T <= 11.0 mag (RV follow-up feasibility bias toward bright hosts), n_sectors >= 3 (favoring ecliptic poles / CVZ), and exclusion of previously vetted ExoFOP TOIs/CTOIs.
- **Expected Real Giant Yield:** Calibration pilot expectation at N = 2,000 dwarfs/subgiants: ~0.1 expected real transiting long-period giant planets (P > 50 d; geometric P_tr ~ 0.5-1%, cold-giant occurrence ~1-2%, multi-sector duty-cycle ~50%). This sweep primarily measures completeness across 4-48 h and empirical FAR < 1e-3/star.
- **Pipeline Config:** `DetrendConfig(max_duration_hours=48.0, W=6.0 d)`, max bank ratio `r=1.250`
- **Empirical FAR (Inverted / Scrambled):** `1.0000e+00` / `0.0000e+00` per star (`calibrated_min_snr=11.09`)

| Duration (h) | Depth (ppm) | Recovered / Trials | Completeness | Median SNR_red |
| ---: | ---: | :---: | ---: | ---: |
| 4 | 500 | 0/2 | 0.0% | 8.62 |
| 4 | 1500 | 1/2 | 50.0% | 10.40 |
| 4 | 4000 | 2/2 | 100.0% | 20.71 |
| 4 | 10000 | 1/2 | 50.0% | 33.00 |
| 4 | 15000 | 2/2 | 100.0% | 68.93 |
| 8 | 500 | 1/2 | 50.0% | 9.35 |
| 8 | 1500 | 2/2 | 100.0% | 8.81 |
| 8 | 4000 | 2/2 | 100.0% | 21.25 |
| 8 | 10000 | 2/2 | 100.0% | 49.12 |
| 8 | 15000 | 2/2 | 100.0% | 78.40 |
| 16 | 500 | 0/2 | 0.0% | 8.47 |
| 16 | 1500 | 1/2 | 50.0% | 8.21 |
| 16 | 4000 | 2/2 | 100.0% | 26.44 |
| 16 | 10000 | 2/2 | 100.0% | 61.37 |
| 16 | 15000 | 2/2 | 100.0% | 94.44 |
| 24 | 500 | 0/2 | 0.0% | 8.45 |
| 24 | 1500 | 2/2 | 100.0% | 14.23 |
| 24 | 4000 | 2/2 | 100.0% | 21.99 |
| 24 | 10000 | 2/2 | 100.0% | 52.22 |
| 24 | 15000 | 2/2 | 100.0% | 98.20 |
| 36 | 500 | 0/2 | 0.0% | 4.68 |
| 36 | 1500 | 1/2 | 50.0% | 4.34 |
| 36 | 4000 | 2/2 | 100.0% | 18.68 |
| 36 | 10000 | 2/2 | 100.0% | 58.79 |
| 36 | 15000 | 2/2 | 100.0% | 94.83 |
| 48 | 500 | 0/2 | 0.0% | 4.84 |
| 48 | 1500 | 1/2 | 50.0% | 5.16 |
| 48 | 4000 | 2/2 | 100.0% | 14.99 |
| 48 | 10000 | 2/2 | 100.0% | 37.49 |
| 48 | 15000 | 2/2 | 100.0% | 49.18 |
