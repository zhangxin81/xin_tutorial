

## Event Timing

| shape | input | kernel | avg_ms | speedup_vs_block2 | nominal_GBps | max_abs | rms | nonfinite |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 4096x1024 | offset=0 | block2 | 0.019677 | 1.000x | 2557.9 | 7.52e-07 | 5.68e-08 | 0 |
| 4096x1024 | offset=0 | warp | 0.010628 | 1.851x | 4735.9 | 7.42e-07 | 5.66e-08 | 0 |
| 4096x1024 | offset=0 | joint | 0.016745 | 1.175x | 2003.8 | 7.28e-07 | 5.8e-08 | 0 |
| 65536x128 | offset=0 | block2 | 0.163278 | 1.000x | 616.5 | 7.6e-07 | 5.64e-08 | 0 |
| 65536x128 | offset=0 | warp | 0.030320 | 5.385x | 3320.0 | 7.6e-07 | 5.65e-08 | 0 |
| 65536x128 | offset=0 | joint | 0.138834 | 1.176x | 483.4 | 7.73e-07 | 5.81e-08 | 0 |
| 4096x1024 | offset=10000 | block2 | 0.019683 | 1.000x | 2557.1 | 0.00137 | 0.00044 | 0 |
| 4096x1024 | offset=10000 | warp | 0.010719 | 1.836x | 4695.7 | 0.00157 | 0.000468 | 0 |
| 4096x1024 | offset=10000 | joint | 0.016757 | 1.175x | 2002.4 | 1.71e+03 | 214 | 0 |

## NCU Raw Snapshot

| kernel | ncu_duration_us | DRAM read MB | DRAM write MB | memory throughput % | SM throughput % | BAR.SYNC SASS | SHFL SASS |
|---|---:|---:|---:|---:|---:|---:|---:|
| block2 | 26.272 | 16.786 | 0.288 | 33.215104 | 44.586364 | 4 | 30 |
| warp | 13.568 | 16.788 | 0.466 | 38.279438 | 29.254979 | 0 | 12 |
| joint | 23.552 | 16.785 | 0.328 | 29.713170 | 40.472550 | 2 | 30 |

## Interpretation Checklist

- `warp` removes block-wide barriers from the kernel body; NCU/SASS should show fewer barrier instructions than `block2`.
- `joint` keeps block synchronization but combines x and x^2 reduction, so it should reduce the number of global input passes versus `block2`.
- The `offset=10000` run is the numerical stress case; larger `joint` error is expected because E[x^2] - E[x]^2 loses significant bits.
