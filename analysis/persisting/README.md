# The six signals that persist in unseen sectors

*2026-11-22; TIC 451134562 added 2026-11-23, when the ranking moved to three boosting
libraries blended. Not peer reviewed. Every signal here is a candidate or less; nothing is confirmed.*

`python vet.py check` re-tests each uncatalogued signal in sectors the search never used.
Six of the 24 with such a sector are still there at the predicted times (p < 0.05). This
folder examines the five other than the TOI-266 signal on every two-minute sector TESS has
of each star, with the tests run on that signal in [`../toi266`](../toi266/README.md).

**Result: none of the five holds up.** The TOI-266 signal stays the only one of the six
worth an astronomer's time, and it stays a marginal, unconfirmed candidate.

| Star | Period | Depth | In the list before | Most likely | Worth follow-up |
|---|---:|---:|---|---|---|
| TIC 164767175 (TOI-266) | 5.839 d | about 200 ppm | no (dropped earlier, now back) | unconfirmed transit candidate | yes: see [`../toi266`](../toi266/README.md) |
| TIC 403191781 | 25.285 d | 2010 ppm | yes | eclipses of a fainter star 31 arcseconds away | no |
| TIC 116880230 | 25.681 d | 5.2% | no | eclipsing binary: the companion is a small star | no |
| TIC 446403723 | 0.7055 d | 132 ppm | no | faint eclipsing binary nearby, or the star's own variability | no |
| TIC 261693614 | 0.6929 d | 139 ppm | yes | the same; it leans off the star and dips again half an orbit later | no |
| TIC 451134562 | 24.118 d | 2473 ppm | no (added by the blend) | grazing eclipse, or an eclipse of a fainter star in the aperture | no |

Three are new to the list made with the network's score: the TOI-266 signal, TIC 116880230
and TIC 446403723. The search reported TIC 403191781, TIC 116880230 and TIC 451134562 at
half their period because it stops at 15 days: only every other event it predicted is a dip.

## What was measured

`examine.py` downloads every two-minute sector, refits the ephemeris on all of them, and
writes `output/<TIC>.json`. It takes about 5 minutes.

| | TIC 403191781 | TIC 116880230 | TIC 446403723 | TIC 261693614 | TIC 451134562 |
|---|---:|---:|---:|---:|---:|
| Sectors | 68, 95, 103-105 | 69, 96, 103-106 | 11, 99, 101 | 99-102 | 99-101 |
| Transits that are dips | 5 of 5 | 6 of 6 | 72 of 87 | 95 of 126 | 4 of 4 |
| Depth (ppm) | 2010 +- 78 | 51,644 +- 362 | 132 +- 13 | 139 +- 16 | 2473 +- 96 |
| Same test at 41 other phases (sigma) | 10.3 | 141 | 4.4 | 3.6 | 19.7 |
| Simple aperture photometry (ppm) | 1798 +- 72 | 43,531 +- 285 | 100 +- 13 | 109 +- 16 | 2377 +- 95 |
| Odd against even transits (sigma) | 0.6 | 4.5 | 0.4 | 0.5 | 0.6 |
| Dip half an orbit later (ppm, sigma) | 167 (0.9) | 145 (0.4) | 41 (1.4) | 89 (2.3) | -127 (-1.0) |
| First to last contact; share at full depth | 5.1 h; 0.15 | 6.5 h; 0.50 | too weak | too weak | 2.0 h; 0.25 |
| Background in transit (sigma) | 0.0 | 0.8 | 2.0 | -1.2 | 4.8 |
| Source offset from the centroid | 21" (8.2 sigma) | 1.8" (12.9 sigma) | 23" (2.8 sigma) | 24" (3.2 sigma) | 32" (17.9 sigma), one sector only |
| Sources excluded beyond | 30" | 2" | 53" | 47" | 38" |
| Stars within 63" able to make the dip | 4 | 1 | 66 | 139 | 11 |
| Blind search on all sectors (SNR) | 23.2 | 435 | 11.4 | 10.0 | 32.4 |
| Strongest peak of the flipped light curve (SNR) | 14.2 | 248 | 8.9 | none detected | 8.8 |
| Gaia DR3 | binary, 297 d orbit | single | accelerating: unseen companion | single | single |
| SPOC pipeline detection | same dips, period 733 d | same eclipses | none | none | none |
| Planet probability (model) | 0.43 | 0.015 | 0.013 | 0.008 | 0.017 |

- **Other phases.** The depth over the scatter of the same measurement with the box moved
  to 41 other phases of the same period, as for the TOI-266 signal (6.8 there).
- **Source offset.** Where the dimming source is, from how far the star's measured position
  moves in transit, over the depth in the uncorrected light the centroid is measured on;
  each sector is turned to the sky with its own orientation and weighted by its scatter at
  the other phases. The centroid sits on the brightest star, so a large
  offset means the dip is not on that star. `centroid_by_sector_arcsec` in each output
  file holds the sectors one by one (east, north and the scatter of each), all over the
  depth in every sector together: where a sector's own depth differs, its direction holds
  and its distance scales with that depth.
- **Able to make the dip.** Bright enough to do so when eclipsed completely.
- **Flipped light curve.** Detrending overshoots around a deep eclipse, so a star with
  eclipses has strong flipped peaks too; the row means little for the first two.

## TIC 403191781: real dips, but not on this star

- **What is seen.** A V-shaped dip of 2010 ppm every 25.2848 days, in all five events TESS
  covered (1638 to 2494 ppm each). The events the search placed in between, at 12.64 days,
  are empty (167 against 2010 ppm, 17 sigma apart).
- **Where it comes from.** In every one of the five sectors the star's position moves the
  same way in transit, putting the source 21 arcseconds away, to the west-north-west
  (8.2 sigma). TIC 220389092, magnitude 13.0, lies 31 arcseconds away in that direction
  (28 west, 14 north). A star at the edge of the aperture pulls the centroid less than its
  full distance, so 21 measured for 31 is what that star would give.
- **What that means.** To make a 2010 ppm dip in the summed light that star must dim by at
  least 1.8%: an eclipsing binary, or a giant planet of that fainter star. Either way it is
  not a planet of TIC 403191781.
- **NASA's pipeline has the same dips** (1993 ppm, same epoch) as a two-transit detection
  with a period of 733 days; 733.26 / 29 = 25.285, so the three newer sectors fix the
  period. ExoFOP lists no TOI and no community candidate on the star.
- **Also.** Gaia DR3 lists TIC 403191781 itself as a binary with a 297-day orbit; that is
  a separate fact about the target and does not explain a 25-day dip.
- **Not checked.** The pixel files (difference imaging), which would show the dip on TIC
  220389092 directly, and that star's own TESS photometry.

## TIC 116880230: an eclipsing binary

Eclipses of 5.2% every 25.68 days, six of six, 141 sigma, on the target: the source is 1.8
arcseconds from the centroid, on the side away from the one bright neighbour (26
arcseconds off), which is where the target is. A 5.2% eclipse of a 2.3 solar-radius star
needs a companion of about 0.53 solar radii: a small star, not a planet. SPOC detects the
same eclipses (5.3 to 5.7% in sectors 104 to 106). It entered the list because the
multi-sector SPOC period (12.50 days) is not close enough to the search's 12.84 to count
as a match, and the eclipsing-binary catalogue the search checks ends at sector 26, before
TESS observed this star.

## TIC 446403723 and TIC 261693614: periodic, but not planet-like

Both are 130 to 140 ppm dips every 0.7 days on hot A stars (7800 and 8700 K), which would
be planets of 2.0 and 2.7 Earth radii if they were on the target.

- **Weak.** 4.4 and 3.6 sigma against other phases of the same period; the TOI-266 signal
  scores 6.8 on that scale and is itself marginal.
- **Crowded.** 66 and 139 stars within 63 arcseconds are bright enough to make the dip.
- **Leaning off the star.** The source comes out 23 and 24 arcseconds from the centroid
  (2.8 and 3.2 sigma). For TIC 261693614 all four sectors put it to the east.
- **TIC 261693614 dips again half an orbit later** (89 ppm, 2.3 sigma), which is what an
  eclipsing binary at twice the period, or a pulsation, looks like.
- **TIC 446403723 has an unseen companion** according to Gaia (acceleration solution).
- **Reading.** Stable periodic signals, as the re-test says, most likely a faint eclipsing
  binary inside the aperture or the star's own variability. The model gives both a planet
  probability near 0.01. Not worth telescope time as they stand.

## TIC 451134562: too short for a planet crossing this star

- **What is seen.** A V-shaped dip of 2473 ppm every 24.118 days, in all four events TESS
  covered (2326 to 2564 ppm each, alike within their errors). The events the search placed
  in between, at 12.06 days, are empty (-127 ppm). No dip half an orbit later either.
- **Too short.** The star is a hot A star of 2.3 solar radii (8039 K, 1.95 solar masses in
  the TESS Input Catalog). A companion crossing the middle of it every 24.1 days would take
  about 9.6 hours (circular orbit, from those numbers); this dip takes 2.0 from first to last
  contact and is at full depth for a quarter of that. So either the companion only grazes
  the star, in which case the depth says nothing about its size and it can as well be a
  star as a planet, or the dip is on a smaller star.
- **Where it comes from: not settled.** In sector 99 the star's position moves in transit
  as if the source were 71 arcseconds away to the north-north-west (23 +- 1 west, 68 +- 3
  north). In sectors 100 and 101 it does not move: the source is within about 7 arcseconds
  of the centroid there (0 and 2 east, -1 and 7 north, each within 2.3 sigma of zero). The
  dip is as deep in all three, so one source 71 arcseconds off cannot explain it; the
  sector 99 shift is more likely something else in that one event. The background rises
  in transit (4.8 sigma), which points the same way. Eleven stars within 63 arcseconds are
  bright enough to make the dip, the nearest 19 arcseconds away.
- **Reading.** A grazing eclipse by a companion of unknown size, or an eclipse of a
  fainter star in the aperture. The model gives it a planet probability of 0.017. NASA's
  pipeline has no detection on the star and Gaia DR3 lists it as single. Not a planet
  candidate as it stands.
- **Not checked.** The pixel files (difference imaging) and radial velocities, either of
  which would tell a grazing stellar companion from a blend.

## What this says about the list

Five of the six signals that pass the unseen-sector re-test are not planets of their
star, and the model's planet probability already ranked four of them near zero. The one
it rated 0.43 falls to a test the ranking does not have: the direction of the centroid
shift across sectors, combined on the sky. The ranking's own centroid input scored it 2.5
sigma, not enough to reject it.

## Limits

- The stellar sizes are the TESS Input Catalog's; a planet size scales with them.
- The centroid is the pipeline's flux-weighted one, not a fit to the pixels, so an offset
  is a direction and a lower limit on distance for a star at the edge of the aperture.
- SIMBAD and VizieR could not be reached from the machine that ran this, so variable-star
  catalogues were not checked; Gaia DR3 has no variability class for any of the five.
- No transit model was fitted; depths are box depths.
