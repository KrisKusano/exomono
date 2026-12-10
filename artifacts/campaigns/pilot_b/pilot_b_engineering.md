# Pilot B Engineering & Calibration Report

- **Selection Bias:** Mode B target selection enforces logg >= 3.5 (excluding RGB and red-clump giants to suppress granulation/asteroseismic false single events), T <= 11.0 mag (RV follow-up feasibility bias toward bright hosts), n_sectors >= 3 (favoring ecliptic poles / CVZ), and exclusion of previously vetted ExoFOP TOIs/CTOIs.
- **Expected Real Giant Yield:** Calibration pilot expectation at N = 2,000 dwarfs/subgiants: ~0.1 expected real transiting long-period giant planets (P > 50 d; geometric P_tr ~ 0.5-1%, cold-giant occurrence ~1-2%, multi-sector duty-cycle ~50%). This sweep primarily measures completeness across 4-48 h and empirical FAR < 1e-3/star.
- **Pipeline Config:** `DetrendConfig(max_duration_hours=48.0, W=6.0 d)`, max bank ratio `r=1.250`
- **Empirical FAR (Baseline min_snr=7.0):** Inverted=`1.8750e-01`/star, Scrambled=`0.0000e+00`/star
- **Calibrated Threshold:** `calibrated_min_snr=7.69` (Empirical FAR above threshold: Inverted=`6.2500e-02`, Scrambled=`0.0000e+00`/star)

| Duration (h) | Depth (ppm) | Recovered / Trials | Completeness | Median SNR_red |
| ---: | ---: | :---: | ---: | ---: |
| 4 | 500 | 0/5 | 0.0% | 7.14 |
| 4 | 1500 | 5/5 | 100.0% | 10.67 |
| 4 | 4000 | 5/5 | 100.0% | 26.48 |
| 4 | 10000 | 5/5 | 100.0% | 60.98 |
| 4 | 15000 | 5/5 | 100.0% | 93.61 |
| 8 | 500 | 3/5 | 60.0% | 7.55 |
| 8 | 1500 | 5/5 | 100.0% | 13.82 |
| 8 | 4000 | 5/5 | 100.0% | 31.54 |
| 8 | 10000 | 5/5 | 100.0% | 76.98 |
| 8 | 15000 | 5/5 | 100.0% | 122.80 |
| 16 | 500 | 1/5 | 20.0% | 0.00 |
| 16 | 1500 | 4/5 | 80.0% | 12.17 |
| 16 | 4000 | 5/5 | 100.0% | 31.82 |
| 16 | 10000 | 5/5 | 100.0% | 74.00 |
| 16 | 15000 | 5/5 | 100.0% | 99.36 |
| 24 | 500 | 3/5 | 60.0% | 8.07 |
| 24 | 1500 | 4/5 | 80.0% | 11.81 |
| 24 | 4000 | 5/5 | 100.0% | 22.35 |
| 24 | 10000 | 5/5 | 100.0% | 58.05 |
| 24 | 15000 | 5/5 | 100.0% | 99.05 |
| 36 | 500 | 2/5 | 40.0% | 7.41 |
| 36 | 1500 | 4/5 | 80.0% | 14.23 |
| 36 | 4000 | 5/5 | 100.0% | 24.14 |
| 36 | 10000 | 5/5 | 100.0% | 53.51 |
| 36 | 15000 | 5/5 | 100.0% | 60.39 |
| 48 | 500 | 2/5 | 40.0% | 0.00 |
| 48 | 1500 | 4/5 | 80.0% | 8.17 |
| 48 | 4000 | 5/5 | 100.0% | 23.98 |
| 48 | 10000 | 5/5 | 100.0% | 22.37 |
| 48 | 15000 | 5/5 | 100.0% | 37.78 |
