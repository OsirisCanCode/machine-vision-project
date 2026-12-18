# Ablation — au_pro_03 (mean ± std over seeds)

Regular = regular lighting test images, changed = all other lighting conditions. Drop = regular − changed (smaller is more robust).

## k = 1

| Method | Regular | Changed | Drop |
| --- | --- | --- | --- |
| (1) DINO-only | 0.985 ± 0.009 | 0.969 ± 0.020 | +0.016 |
| (2) DINO on R | 0.973 ± 0.011 | 0.933 ± 0.041 | +0.040 |
| (3) Texture-only | 0.975 ± 0.015 | 0.930 ± 0.003 | +0.045 |
| (4) DINO + texture, w = 0.5 | 0.975 ± 0.015 | 0.941 ± 0.004 | +0.034 |
| (5) + relit memory bank | 0.976 ± 0.012 | 0.959 ± 0.015 | +0.017 |
| (6) + rule gate | 0.974 ± 0.014 | 0.943 ± 0.036 | +0.031 |
| (7) LumiGuard (learned gate) | 0.976 ± 0.012 | 0.958 ± 0.016 | +0.018 |
| (8) full − GLCM | 0.975 ± 0.013 | 0.961 ± 0.011 | +0.014 |
| (9) full − wavelets | 0.991 ± 0.002 | 0.941 ± 0.064 | +0.050 |

## k = 4

| Method | Regular | Changed | Drop |
| --- | --- | --- | --- |
| (1) DINO-only | 0.984 ± 0.010 | 0.954 ± 0.043 | +0.031 |
| (2) DINO on R | 0.970 ± 0.009 | 0.919 ± 0.023 | +0.051 |
| (3) Texture-only | 0.975 ± 0.015 | 0.927 ± 0.006 | +0.048 |
| (4) DINO + texture, w = 0.5 | 0.976 ± 0.014 | 0.939 ± 0.003 | +0.037 |
| (5) + relit memory bank | 0.975 ± 0.013 | 0.970 ± 0.001 | +0.005 |
| (6) + rule gate | 0.974 ± 0.014 | 0.968 ± 0.002 | +0.007 |
| (7) LumiGuard (learned gate) | 0.975 ± 0.013 | 0.970 ± 0.001 | +0.005 |
| (8) full − GLCM | 0.975 ± 0.013 | 0.970 ± 0.001 | +0.005 |
| (9) full − wavelets | 0.990 ± 0.003 | 0.979 ± 0.009 | +0.011 |


# Ablation — au_pro_005 (mean ± std over seeds)

Regular = regular lighting test images, changed = all other lighting conditions. Drop = regular − changed (smaller is more robust).

## k = 1

| Method | Regular | Changed | Drop |
| --- | --- | --- | --- |
| (1) DINO-only | 0.909 ± 0.052 | 0.816 ± 0.113 | +0.093 |
| (2) DINO on R | 0.840 ± 0.064 | 0.676 ± 0.138 | +0.164 |
| (3) Texture-only | 0.848 ± 0.091 | 0.731 ± 0.012 | +0.117 |
| (4) DINO + texture, w = 0.5 | 0.851 ± 0.087 | 0.748 ± 0.011 | +0.104 |
| (5) + relit memory bank | 0.856 ± 0.074 | 0.781 ± 0.051 | +0.075 |
| (6) + rule gate | 0.846 ± 0.085 | 0.768 ± 0.063 | +0.078 |
| (7) LumiGuard (learned gate) | 0.856 ± 0.074 | 0.779 ± 0.051 | +0.076 |
| (8) full − GLCM | 0.851 ± 0.080 | 0.784 ± 0.043 | +0.067 |
| (9) full − wavelets | 0.946 ± 0.015 | 0.715 ± 0.284 | +0.231 |

## k = 4

| Method | Regular | Changed | Drop |
| --- | --- | --- | --- |
| (1) DINO-only | 0.905 ± 0.063 | 0.778 ± 0.180 | +0.127 |
| (2) DINO on R | 0.822 ± 0.051 | 0.615 ± 0.118 | +0.207 |
| (3) Texture-only | 0.849 ± 0.087 | 0.724 ± 0.019 | +0.125 |
| (4) DINO + texture, w = 0.5 | 0.853 ± 0.082 | 0.740 ± 0.015 | +0.113 |
| (5) + relit memory bank | 0.850 ± 0.080 | 0.822 ± 0.006 | +0.028 |
| (6) + rule gate | 0.847 ± 0.083 | 0.811 ± 0.003 | +0.036 |
| (7) LumiGuard (learned gate) | 0.852 ± 0.078 | 0.820 ± 0.006 | +0.032 |
| (8) full − GLCM | 0.851 ± 0.079 | 0.819 ± 0.005 | +0.033 |
| (9) full − wavelets | 0.938 ± 0.016 | 0.875 ± 0.052 | +0.064 |
