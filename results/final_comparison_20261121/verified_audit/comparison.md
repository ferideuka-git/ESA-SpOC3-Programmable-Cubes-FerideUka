# Verified matched-budget comparison

Each chromosome was independently replayed from the original ESA initial configuration. Every move returned 1; final positions matched JSON and the official UDP; `udp.fitness()` was independently reevaluated.

Each pair uses the same seed, exact realized proposal count, and 60-second search time limit.

| Scenario | Algorithm | Seed | Correct | Match | Incorrect | ESA fitness | Accepted commands | Proposals | Rejected | Seconds | Replay |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ISS | beam_destroy_repair | 52123 | 113/148 | 76.35% | 35 | -0.708627278072 | 625 | 5000 | 4527 | 5.79 | PASS |
| ISS | beam_destroy_repair | 12345 | 111/148 | 75.00% | 37 | -0.692580246914 | 633 | 5000 | 4502 | 13.03 | PASS |
| ISS | beam_destroy_repair | 2026 | 112/148 | 75.68% | 36 | -0.700407995297 | 638 | 5000 | 4507 | 6.19 | PASS |
| ISS | beam_destroy_repair | 77777 | 112/148 | 75.68% | 36 | -0.700582010582 | 630 | 5000 | 4511 | 4.88 | PASS |
| ISS | beam_destroy_repair | 99999 | 111/148 | 75.00% | 37 | -0.692776014109 | 624 | 5000 | 4508 | 8.08 | PASS |
| ISS | target_optimizer | 52123 | 110/148 | 74.32% | 38 | -0.684600235156 | 635 | 5000 | 3008 | 3.09 | PASS |
| ISS | target_optimizer | 12345 | 110/148 | 74.32% | 38 | -0.684600235156 | 635 | 5000 | 3070 | 2.64 | PASS |
| ISS | target_optimizer | 2026 | 110/148 | 74.32% | 38 | -0.684600235156 | 635 | 5000 | 3095 | 2.31 | PASS |
| ISS | target_optimizer | 77777 | 110/148 | 74.32% | 38 | -0.684600235156 | 635 | 5000 | 3095 | 3.16 | PASS |
| ISS | target_optimizer | 99999 | 110/148 | 74.32% | 38 | -0.684600235156 | 635 | 5000 | 3047 | 2.59 | PASS |
| JWST | beam_destroy_repair | 52123 | 373/643 | 58.01% | 270 | -0.452636459259 | 1546 | 5000 | 4492 | 36.21 | PASS |
| JWST | beam_destroy_repair | 12345 | 372/643 | 57.85% | 271 | -0.450579303704 | 1558 | 5000 | 4519 | 38.65 | PASS |
| JWST | beam_destroy_repair | 2026 | 372/643 | 57.85% | 271 | -0.450703140741 | 1532 | 5000 | 4555 | 31.49 | PASS |
| JWST | beam_destroy_repair | 77777 | 374/643 | 58.16% | 269 | -0.454469755556 | 1581 | 5000 | 4500 | 21.21 | PASS |
| JWST | beam_destroy_repair | 99999 | 373/643 | 58.01% | 270 | -0.452503096296 | 1574 | 5000 | 4353 | 25.76 | PASS |
| JWST | target_optimizer | 52123 | 371/643 | 57.70% | 272 | -0.448750770370 | 1522 | 5000 | 3717 | 3.93 | PASS |
| JWST | target_optimizer | 12345 | 371/643 | 57.70% | 272 | -0.448746007407 | 1523 | 5000 | 3792 | 5.38 | PASS |
| JWST | target_optimizer | 2026 | 371/643 | 57.70% | 272 | -0.448750770370 | 1522 | 5000 | 3772 | 4.33 | PASS |
| JWST | target_optimizer | 77777 | 372/643 | 57.85% | 271 | -0.450707903704 | 1531 | 5000 | 3632 | 5.62 | PASS |
| JWST | target_optimizer | 99999 | 371/643 | 57.70% | 272 | -0.448750770370 | 1522 | 5000 | 3712 | 4.43 | PASS |
| Enterprise | beam_destroy_repair | 52123 | 776/1472 | 52.72% | 696 | -0.384473239437 | 1980 | 3110 | 2880 | 63.18 | PASS |
| Enterprise | beam_destroy_repair | 12345 | 777/1472 | 52.79% | 695 | -0.385339123631 | 1990 | 2607 | 2365 | 63.76 | PASS |
| Enterprise | beam_destroy_repair | 2026 | 777/1472 | 52.79% | 695 | -0.385331924883 | 1995 | 5000 | 4560 | 57.75 | PASS |
| Enterprise | beam_destroy_repair | 77777 | 776/1472 | 52.72% | 696 | -0.384463161189 | 1987 | 3598 | 3395 | 63.93 | PASS |
| Enterprise | beam_destroy_repair | 99999 | 777/1472 | 52.79% | 695 | -0.385311768388 | 2009 | 2906 | 2656 | 64.48 | PASS |
| Enterprise | target_optimizer | 52123 | 775/1472 | 52.65% | 697 | -0.383591517997 | 1981 | 3110 | 2334 | 7.75 | PASS |
| Enterprise | target_optimizer | 12345 | 775/1472 | 52.65% | 697 | -0.383580000000 | 1989 | 2607 | 1935 | 6.58 | PASS |
| Enterprise | target_optimizer | 2026 | 775/1472 | 52.65% | 697 | -0.383591517997 | 1981 | 5000 | 3740 | 9.56 | PASS |
| Enterprise | target_optimizer | 77777 | 775/1472 | 52.65% | 697 | -0.383591517997 | 1981 | 3598 | 2742 | 8.17 | PASS |
| Enterprise | target_optimizer | 99999 | 775/1472 | 52.65% | 697 | -0.383591517997 | 1981 | 2906 | 2181 | 5.86 | PASS |

## Best verified results

- **ISS:** beam_destroy_repair seed 52123, 113/148 (76.35%), fitness -0.708627278072; complete target: False.
- **JWST:** beam_destroy_repair seed 77777, 374/643 (58.16%), fitness -0.454469755556; complete target: False.
- **Enterprise:** beam_destroy_repair seed 12345, 777/1472 (52.79%), fitness -0.385339123631; complete target: False.

## Checks

- Every replay passed: **True**.
- Independent official fitness calls: **30**.
- Legal proposal count for the baseline includes `legal_move_probes` plus accepted random-perturbation proposals; adding rejections gives total proposals.
- A full solution requires the position sets for each cube type to equal the target sets exactly.
