# Chapter 2: action-potential analysis of LLSM recordings

Analysis of FluoVolt voltage-dye recordings of atrial cardioids (cTnT-GFP) imaged by lattice
light-sheet microscopy at about 149 frames/s, at baseline and after epinephrine.

## Files

| File | Purpose |
|---|---|
| `llsm_apd.py` | Core analysis of one trace: beat detection, upstroke, PCHIP baseline, ΔF/F, APD50/80/90, contraction dip |
| `llsm_figs.py` | Figure style (large bold fonts) and colour definitions |
| `run_llsm.py` | Whole pipeline: loads all recordings, analyses whole frame and 10 ROIs, applies the quality rules, writes tables and figures |

## Method

1. **Beat clock.** Beats are detected on the cleanest trace of each recording (whole frame or
   ROI 1) and used for all traces of that recording, since the cardioid beats synchronously.
2. **Upstroke.** Steepest rise in the 150 ms before each peak.
3. **Baseline.** For every beat the diastolic fluorescence is the median of F from 100 to 20 ms
   before the upstroke. These anchors are joined by a monotone piecewise-cubic (PCHIP) curve
   B(t), which follows photobleaching and slow drift without overshooting between beats.
4. **ΔF/F** = (F − B) / B.
5. **APD_X** (X = 50, 80, 90): time from the upstroke until ΔF/F falls below (1 − X/100) of the
   AP amplitude, on a 5-point Savitzky–Golay smoothed trace, linear interpolation between samples.
6. **Beating rate** = 60 / median inter-beat interval.
7. **Quality rules** (a trace is excluded if any holds): AP missing in more than 20 % of the
   beats; SNR < 20; contraction dip more than twice the AP; AP smaller than 3 × the fluctuation
   between beats; APD50 > 400 ms (motion).

## Data

Fiji exports, one folder per cardioid and condition:

```
Videos CSV/
  AT1/CSV/Baseline/Baseline_WholeFrame.csv      time (s) in column 1, 'Mean'
  AT1/CSV/Baseline/Baseline_ROI.csv             'Mean1' ... 'Mean10'
  AT2/CSV/{Baseline,EP15min,EP25min}/...
  AT3/CSV/{Baseline,EP5min}/...
```

The exact file names are listed in `RECORDINGS` at the top of `run_llsm.py`.

## Run

```bash
python run_llsm.py --data "path/to/Videos CSV" --out out
python run_llsm.py --data "path/to/Videos CSV" --out out --no-figures   # tables only
```

## Outputs

- `llsm_beats.csv`: one row per beat and trace (upstroke time, amplitude, SNR, APD50/80/90, dip)
- `llsm_trace_summary.csv`: one row per trace with medians, accepted flag and exclusion reason
- `llsm_apd_per_recording.csv`: median and mean APDs of the accepted ROIs and beating rate
- `fig_llsm_method.png`, `fig_llsm_WF_*.png`, `fig_llsm_ROI_*.png`,
  `fig_llsm_apd_summary.png`, `fig_llsm_rate_apd.png`
