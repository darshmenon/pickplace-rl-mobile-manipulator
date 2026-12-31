# Base offset sweep

Policy: whole-body controller, 10 seeds per row.

**Read the forward rows with care.** A forward offset starts the chassis inside the cube platform (see the end of this file), so those rows do not measure how far off the base can stop. Sideways and yaw rows are not affected.

| Axis | Offset | Success |
|---|---|---|
| nominal | +0.00 | 1.00 |
| forward (m) | +0.02 | 0.80 |
| forward (m) | -0.02 | 1.00 |
| forward (m) | +0.05 | 0.00 |
| forward (m) | -0.05 | 1.00 |
| forward (m) | +0.10 | 0.00 |
| forward (m) | -0.10 | 1.00 |
| forward (m) | +0.20 | 0.30 |
| forward (m) | -0.20 | 1.00 |
| sideways (m) | +0.02 | 1.00 |
| sideways (m) | -0.02 | 1.00 |
| sideways (m) | +0.05 | 1.00 |
| sideways (m) | -0.05 | 1.00 |
| sideways (m) | +0.10 | 1.00 |
| sideways (m) | -0.10 | 1.00 |
| sideways (m) | +0.20 | 0.00 |
| sideways (m) | -0.20 | 0.70 |
| yaw (deg) | +2.00 | 1.00 |
| yaw (deg) | -2.00 | 1.00 |
| yaw (deg) | +5.00 | 1.00 |
| yaw (deg) | -5.00 | 1.00 |
| yaw (deg) | +10.00 | 1.00 |
| yaw (deg) | -10.00 | 0.30 |
| yaw (deg) | +20.00 | 0.60 |
| yaw (deg) | -20.00 | 0.20 |

## Why forward offsets fail and backward ones do not

The base starts with its front edge 0.5 cm from the cube platform (chassis front at x = 0.345 m, platform edge at 0.35 m). A forward offset is applied by moving the base directly, so it starts inside the platform. Measured at the start of seed 5000:

| Forward offset (m) | Chassis inside the platform |
|---|---|
| +0.00 | 0.0 cm |
| +0.01 | 0.5 cm |
| +0.02 | 1.5 cm |
| +0.03 | 2.5 cm |
| +0.05 | 4.5 cm |
| +0.10 | 9.5 cm |
| -0.10 | none |

So the forward rows measure recovery from a start that overlaps the platform, not how far off the base can stop. The cliff between +2 cm and +3 cm (27/30 then 2/30, seeds 5000-5029, see [base_offset_fine_fwd_seeds5000-5029.md](base_offset_fine_fwd_seeds5000-5029.md)) is where the overlap gets too deep to push out. Backward offsets have clearance and stay at 100%. A fair forward test needs the platform moved back by the same amount.

## Fine forward sweep (30 seeds, 5000–5029)

Cube-judged WBC. Full table: [base_offset_fine_forward.md](base_offset_fine_forward.md), per-seed CSV: [base_offset_fine_forward.csv](base_offset_fine_forward.csv), chart: [base_offset_fine_forward_chart.png](base_offset_fine_forward_chart.png).

| Forward offset (m) | Success |
|---|---|
| +0.00 | 1.00 (30/30) |
| +0.01 | 1.00 (30/30) |
| +0.02 | 0.90 (27/30) |
| +0.03 | 0.07 (2/30) |
| +0.04 | 0.00 (0/30) |
| +0.05 | 0.00 (0/30) |
| +0.10 | 0.00 (0/30) |
| −0.10 | 1.00 (30/30) |
| +0.20 | 0.50 (15/30) |
| −0.20 | 1.00 (30/30) |

The +20 cm row is seed-dependent (0.50), not the same phase-2 stall as the +3 cm cliff: seed 5000 fails in phase 3; seed 5002 completes all five phases. The coarse 10-seed table above listed +20 cm as 0.30; the 30-seed fine sweep is the number to quote.
