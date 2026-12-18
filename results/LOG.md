# Evaluation log

One line per evaluation run, appended by `lumiguard/eval/run_eval.py`. Never edited by hand.

date | config | git commit | category | lighting | image_auroc | pixel_auroc | au_pro_005 | au_pro_03 | f1_max | ms_per_image
--- | --- | --- | --- | --- | --- | --- | --- | --- | --- | ---
2026-12-18 15:33 | dev.yaml+base.yaml --dev [patchcore] k=4 seed=0 | 1c62322 | synthetic_a | all | 1.0000 | 0.9973 | 0.9346 | 0.9891 | 1.0000 | 38.5
2026-12-18 15:33 | dev.yaml+base.yaml --dev [patchcore] k=4 seed=0 | 1c62322 | synthetic_a | regular | 1.0000 | 0.9971 | 0.9509 | 0.9918 | 1.0000 | 38.5
2026-12-18 15:33 | dev.yaml+base.yaml --dev [patchcore] k=4 seed=0 | 1c62322 | synthetic_a | changed | 1.0000 | 0.9980 | 0.9437 | 0.9906 | 1.0000 | 38.5
2026-12-18 15:33 | dev.yaml+base.yaml --dev [patchcore] k=4 seed=0 | 1c62322 | synthetic_a | tag:changed | 1.0000 | 0.9980 | 0.9437 | 0.9906 | 1.0000 | 38.5
2026-12-18 15:33 | dev.yaml+base.yaml --dev [patchcore] k=4 seed=0 | 1c62322 | synthetic_b | all | 0.9333 | 0.9931 | 0.7855 | 0.9603 | 0.9091 | 37.0
2026-12-18 15:33 | dev.yaml+base.yaml --dev [patchcore] k=4 seed=0 | 1c62322 | synthetic_b | regular | 1.0000 | 0.9977 | 0.9484 | 0.9914 | 1.0000 | 37.0
2026-12-18 15:33 | dev.yaml+base.yaml --dev [patchcore] k=4 seed=0 | 1c62322 | synthetic_b | changed | 0.6667 | 0.9828 | 0.6603 | 0.9106 | 0.8571 | 37.0
2026-12-18 15:33 | dev.yaml+base.yaml --dev [patchcore] k=4 seed=0 | 1c62322 | synthetic_b | tag:changed | 0.6667 | 0.9828 | 0.6603 | 0.9106 | 0.8571 | 37.0
2026-12-18 15:33 | dev.yaml+01_dino_only.yaml --dev [dino_only] k=4 seed=0 | 1c62322 | synthetic_a | all | 1.0000 | 0.9889 | 0.7657 | 0.9609 | 1.0000 | 21.5
2026-12-18 15:33 | dev.yaml+01_dino_only.yaml --dev [dino_only] k=4 seed=0 | 1c62322 | synthetic_a | regular | 1.0000 | 0.9934 | 0.9055 | 0.9843 | 1.0000 | 21.5
2026-12-18 15:33 | dev.yaml+01_dino_only.yaml --dev [dino_only] k=4 seed=0 | 1c62322 | synthetic_a | changed | 1.0000 | 0.9846 | 0.6468 | 0.9399 | 1.0000 | 21.5
2026-12-18 15:33 | dev.yaml+01_dino_only.yaml --dev [dino_only] k=4 seed=0 | 1c62322 | synthetic_a | tag:changed | 1.0000 | 0.9846 | 0.6468 | 0.9399 | 1.0000 | 21.5
2026-12-18 15:33 | dev.yaml+01_dino_only.yaml --dev [dino_only] k=4 seed=0 | 1c62322 | synthetic_b | all | 0.9333 | 0.9868 | 0.6822 | 0.9356 | 0.9091 | 21.1
2026-12-18 15:33 | dev.yaml+01_dino_only.yaml --dev [dino_only] k=4 seed=0 | 1c62322 | synthetic_b | regular | 1.0000 | 0.9920 | 0.8161 | 0.9694 | 1.0000 | 21.1
2026-12-18 15:33 | dev.yaml+01_dino_only.yaml --dev [dino_only] k=4 seed=0 | 1c62322 | synthetic_b | changed | 0.6667 | 0.9804 | 0.6539 | 0.9059 | 0.8571 | 21.1
2026-12-18 15:33 | dev.yaml+01_dino_only.yaml --dev [dino_only] k=4 seed=0 | 1c62322 | synthetic_b | tag:changed | 0.6667 | 0.9804 | 0.6539 | 0.9059 | 0.8571 | 21.1
