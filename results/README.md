# Paper results

## Survey

| Measurement | Paper result | Reference |
| --- | --- | --- |
| Stars searched | 49,276: 45,072 field stars and 4,204 TOI hosts | [Search counts](search_stars.csv) |
| Known signals recovered | 87.0% of 3,770 | [Recovery by signal](search_recovery.csv) |
| Injected transits recovered | 37.4% of 57,684 | [Injection summary](search_injections.csv), [detection table](../data/search_signals.csv.gz) |
| Ranking training set | 3,725 known, 21,586 recovered injections, 44,747 inverted detections | [Ranking metrics](search_metrics.csv) |
| Ranking threshold | 0.980 (rounded); 87.2% of known signals and 0.1% of inverted detections pass | [Ranking metrics](search_metrics.csv) |
| Uncatalogued / inverted detections above threshold | 43 (9 host + 34 field) / 45 (5 host + 40 field) | [Candidates](search_candidates.csv), [ranking metrics](search_metrics.csv) |
| Held-out observations | 24 of 43 had unseen sectors; 6 persisted | [Held-out tests](search_checks.csv), [checks on the other five](../analysis/persisting/) |
| TOI-266 search detection | 5.83924 d, SNR 9.55, seventh of 43 | [Candidates](search_candidates.csv) |

## TOI-266: physical properties and checks

| Quantity | Paper result |
| --- | --- |
| Star | HIP 8152 = TOI-266 = TIC 164767175 |
| Transits in fit | 22 |
| Period | 5.839278 ± 0.000025 days |
| Reference mid-transit | 2458387.2577 BJD (TDB), −0.0081/+0.0074 days |
| Depth | 196 ± 25 ppm |
| Duration | 3.09 hours, −0.20/+0.17 hours |
| Radius if the dip is a transit on HIP 8152 | 1.34 ± 0.11 Earth radii |
| Adopted stellar radius | 0.95 ± 0.04 solar radii |
| Odd/even depths | 194 ± 31 / 249 ± 32 ppm, difference of 1.2σ |
| Secondary depth at phase 0.5 | −33 ± 24 ppm |
| Difference-image offset | 8.7 ± 8 arcsec (1.1σ) |
| RV semi-amplitude (signed fit) | 0.68 ± 0.35 m/s; not a detection |
| RV 95% upper limit | 1.25 m/s; 3.31 Earth masses on minimum mass |
| RV injection–recovery at that limit | About 27% |
| Period ratios with b and c | 1.841 (near 11:6) and 3.358 (near 10:3); resonance not demonstrated |

The underlying [numerical outputs](../analysis/toi266/) are included. The signal remains
an **unconfirmed transit candidate**.

## Figures

1. [TESS light curves and predicted transits](figures/figure-1-light-curves.png)
2. [BLS power near 5.839 days](figures/figure-2-bls-periodogram.png)
3. [Folded light curve and fitted transit profile](figures/figure-3-folded-transit.png)
4. [Folded radial velocities and upper limit](figures/figure-4-rv-phase.png)
5. [Radial-velocity injection–recovery](figures/figure-5-rv-recovery.png)
