# Thesis-Ready Dataset Bundle

This folder contains a clean dataset layer aligned to the thesis sample:

- Start date: `2023-01-03`
- End date: `2024-12-30`
- Observations: `501`

## Layout

- `sample_calendar.csv`: master 501-day calendar used across the bundle
- `equities/`: 32 equity price series aligned to the master calendar
- `fx/USDSEK.csv`: USD/SEK spot series
- `rates/`: bond and interest-rate factor series
- `options/`: synthetic OTC option datasets for Apple and Volvo
- `swaptions/`: synthetic SEK payer swaption dataset
- `dataset_manifest.csv`: exact/proxy status and source notes for each dataset

## Rebuild

This standalone repository contains the thesis-ready dataset bundle directly.
If the bundle is replaced or regenerated in future work, the rebuild process
should be documented inside this repository rather than through paths pointing
to an older workspace.

## Exact vs Proxy

Exact in this bundle:

- 32 equities
- USD/SEK FX
- 10Y US Treasury yield proxy used in the thesis
- USD 1Y IRS from the local repo file
- Apple OTC option synthetic series from the existing local processing
- SEK 1Yx5Y payer swaption synthetic series

Proxy-based in this bundle:

- `SEK5Y_rate_proxy.csv`: public 5Y Swedish government bond yield used as a proxy for the thesis SEK 5Y IRS factor
- `EUR5Y_rate_proxy.csv`: public 5Y EUR government bond yield used as a proxy for the thesis EUR 5Y OIS factor
- `VOLV_330C_OTC_European_synthetic.csv`: synthetic Volvo OTC call built from `VOLV-B.ST` and a 60-day realized-volatility proxy

## 
