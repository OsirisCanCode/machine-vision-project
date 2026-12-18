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
2026-12-18 15:36 | dev.yaml+03_texture_only.yaml --dev [texture_only] k=4 seed=0 | af1a2b9 | synthetic_a | all | 1.0000 | 0.9925 | 0.8388 | 0.9731 | 1.0000 | 15.0
2026-12-18 15:36 | dev.yaml+03_texture_only.yaml --dev [texture_only] k=4 seed=0 | af1a2b9 | synthetic_a | regular | 1.0000 | 0.9900 | 0.7946 | 0.9658 | 1.0000 | 15.0
2026-12-18 15:36 | dev.yaml+03_texture_only.yaml --dev [texture_only] k=4 seed=0 | af1a2b9 | synthetic_a | changed | 1.0000 | 0.9963 | 0.9102 | 0.9850 | 1.0000 | 15.0
2026-12-18 15:36 | dev.yaml+03_texture_only.yaml --dev [texture_only] k=4 seed=0 | af1a2b9 | synthetic_b | all | 1.0000 | 0.9843 | 0.6620 | 0.9370 | 1.0000 | 15.1
2026-12-18 15:36 | dev.yaml+03_texture_only.yaml --dev [texture_only] k=4 seed=0 | af1a2b9 | synthetic_b | regular | 1.0000 | 0.9901 | 0.8047 | 0.9674 | 1.0000 | 15.1
2026-12-18 15:36 | dev.yaml+03_texture_only.yaml --dev [texture_only] k=4 seed=0 | af1a2b9 | synthetic_b | changed | 1.0000 | 0.9733 | 0.5648 | 0.8969 | 1.0000 | 15.1
2026-12-18 15:36 | dev.yaml+02_dino_on_R.yaml --dev [dino_on_R] k=4 seed=0 | af1a2b9 | synthetic_a | all | 1.0000 | 0.9826 | 0.6312 | 0.9385 | 1.0000 | 21.5
2026-12-18 15:36 | dev.yaml+02_dino_on_R.yaml --dev [dino_on_R] k=4 seed=0 | af1a2b9 | synthetic_a | regular | 1.0000 | 0.9918 | 0.8758 | 0.9793 | 1.0000 | 21.5
2026-12-18 15:36 | dev.yaml+02_dino_on_R.yaml --dev [dino_on_R] k=4 seed=0 | af1a2b9 | synthetic_a | changed | 1.0000 | 0.9756 | 0.4697 | 0.9116 | 1.0000 | 21.5
2026-12-18 15:36 | dev.yaml+02_dino_on_R.yaml --dev [dino_on_R] k=4 seed=0 | af1a2b9 | synthetic_b | all | 0.9333 | 0.9788 | 0.5547 | 0.9058 | 0.9091 | 21.2
2026-12-18 15:36 | dev.yaml+02_dino_on_R.yaml --dev [dino_on_R] k=4 seed=0 | af1a2b9 | synthetic_b | regular | 1.0000 | 0.9830 | 0.6437 | 0.9406 | 1.0000 | 21.2
2026-12-18 15:36 | dev.yaml+02_dino_on_R.yaml --dev [dino_on_R] k=4 seed=0 | af1a2b9 | synthetic_b | changed | 0.6667 | 0.9714 | 0.5103 | 0.8717 | 0.8571 | 21.2
2026-12-18 15:38 | dev.yaml+07_full.yaml --dev [lumiguard_full] k=4 seed=0 | 47b3556 | synthetic_a | all | 1.0000 | 0.9924 | 0.8401 | 0.9733 | 1.0000 | 33.3
2026-12-18 15:38 | dev.yaml+07_full.yaml --dev [lumiguard_full] k=4 seed=0 | 47b3556 | synthetic_a | regular | 1.0000 | 0.9902 | 0.7975 | 0.9662 | 1.0000 | 33.3
2026-12-18 15:38 | dev.yaml+07_full.yaml --dev [lumiguard_full] k=4 seed=0 | 47b3556 | synthetic_a | changed | 1.0000 | 0.9959 | 0.9070 | 0.9845 | 1.0000 | 33.3
2026-12-18 15:38 | dev.yaml+07_full.yaml --dev [lumiguard_full] k=4 seed=0 | 47b3556 | synthetic_b | all | 1.0000 | 0.9871 | 0.7180 | 0.9530 | 1.0000 | 32.9
2026-12-18 15:38 | dev.yaml+07_full.yaml --dev [lumiguard_full] k=4 seed=0 | 47b3556 | synthetic_b | regular | 1.0000 | 0.9898 | 0.8000 | 0.9667 | 1.0000 | 32.9
2026-12-18 15:38 | dev.yaml+07_full.yaml --dev [lumiguard_full] k=4 seed=0 | 47b3556 | synthetic_b | changed | 1.0000 | 0.9892 | 0.7755 | 0.9626 | 1.0000 | 32.9
