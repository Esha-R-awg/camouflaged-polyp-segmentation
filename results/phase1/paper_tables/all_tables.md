## Main table

| model       |   seeds |   Kvasir mDice |   Kvasir mIoU |   CVC-ClinicDB mDice |   CVC-ClinicDB mIoU |   CVC-ColonDB mDice |   CVC-ColonDB mIoU |   ETIS-LaribPolypDB mDice |   ETIS-LaribPolypDB mIoU |   CVC-300 mDice |   CVC-300 mIoU |   Unseen (ColonDB+ETIS+CVC-300) mDice |   Unseen (ColonDB+ETIS+CVC-300) mIoU |   Params (M) |   GMACs |   FPS (bs 1) | GPU      |
|:------------|--------:|---------------:|--------------:|---------------------:|--------------------:|--------------------:|-------------------:|--------------------------:|-------------------------:|----------------:|---------------:|--------------------------------------:|-------------------------------------:|-------------:|--------:|-------------:|:---------|
| hybrid      |       1 |          0.902 |         0.849 |                0.877 |               0.825 |               0.717 |              0.647 |                     0.719 |                    0.641 |           0.872 |          0.799 |                                 0.732 |                                0.66  |        55.46 |   12.35 |         49.5 | Tesla T4 |
| yolo26s-seg |       1 |          0.889 |         0.844 |                0.909 |               0.859 |               0.711 |              0.651 |                     0.596 |                    0.542 |           0.879 |          0.811 |                                 0.692 |                                0.632 |        11.43 |    0    |         82.6 | Tesla T4 |
| camo_base   |       1 |          0.91  |         0.859 |                0.914 |               0.858 |               0.76  |              0.676 |                     0.735 |                    0.649 |           0.878 |          0.805 |                                 0.763 |                                0.68  |        31.17 |    5.27 |         48.4 | Tesla T4 |
| camo_se     |       1 |          0.905 |         0.852 |                0.891 |               0.836 |               0.763 |              0.68  |                     0.721 |                    0.633 |           0.875 |          0.802 |                                 0.76  |                                0.677 |        31.18 |    5.27 |         46.2 | Tesla T4 |
| camo_mcca   |       1 |          0.904 |         0.853 |                0.896 |               0.838 |               0.756 |              0.678 |                     0.73  |                    0.642 |           0.877 |          0.804 |                                 0.759 |                                0.679 |        31.18 |    5.27 |         49   | Tesla T4 |
| camo_hgf    |       1 |          0.902 |         0.848 |                0.894 |               0.835 |               0.76  |              0.677 |                     0.706 |                    0.611 |           0.852 |          0.776 |                                 0.752 |                                0.666 |        31.17 |    5.27 |         47.8 | Tesla T4 |
| camo_full   |       1 |          0.906 |         0.857 |                0.899 |               0.846 |               0.757 |              0.674 |                     0.726 |                    0.642 |           0.871 |          0.796 |                                 0.758 |                                0.676 |        31.18 |    5.27 |         44   | Tesla T4 |

## Ablation

| model     |   Seen mDice |   Unseen mDice |   low_contrast mDice |   highlight mDice |   small mDice |   low_contrast n |   highlight n |   small n |
|:----------|-------------:|---------------:|---------------------:|------------------:|--------------:|-----------------:|--------------:|----------:|
| hybrid    |        0.893 |          0.732 |                0.685 |             0.86  |         0.587 |              266 |           330 |       225 |
| camo_base |        0.912 |          0.763 |                0.721 |             0.868 |         0.643 |              266 |           330 |       225 |
| camo_se   |        0.9   |          0.76  |                0.714 |             0.86  |         0.643 |              266 |           330 |       225 |
| camo_mcca |        0.901 |          0.759 |                0.707 |             0.868 |         0.624 |              266 |           330 |       225 |
| camo_hgf  |        0.899 |          0.752 |                0.705 |             0.861 |         0.605 |              266 |           330 |       225 |
| camo_full |        0.903 |          0.758 |                0.712 |             0.867 |         0.627 |              266 |           330 |       225 |

## Significance

| A         | B           | images       |   n |   mDice A |   mDice B |   difference |   wilcoxon p |
|:----------|:------------|:-------------|----:|----------:|----------:|-------------:|-------------:|
| camo_full | hybrid      | all          | 798 |    0.7874 |    0.7647 |       0.0226 |      0.974   |
| camo_full | hybrid      | unseen       | 636 |    0.7578 |    0.7321 |       0.0257 |      0.639   |
| camo_full | hybrid      | low_contrast | 266 |    0.7119 |    0.6854 |       0.0265 |      0.161   |
| camo_full | hybrid      | highlight    | 330 |    0.8665 |    0.86   |       0.0065 |      0.191   |
| camo_full | hybrid      | small        | 225 |    0.627  |    0.5871 |       0.0399 |      0.41    |
| camo_full | camo_base   | all          | 798 |    0.7874 |    0.7935 |      -0.0061 |      0.956   |
| camo_full | camo_base   | unseen       | 636 |    0.7578 |    0.7634 |      -0.0056 |      0.577   |
| camo_full | camo_base   | low_contrast | 266 |    0.7119 |    0.7208 |      -0.0089 |      0.0526  |
| camo_full | camo_base   | highlight    | 330 |    0.8665 |    0.8676 |      -0.0011 |      0.123   |
| camo_full | camo_base   | small        | 225 |    0.627  |    0.6432 |      -0.0161 |      0.203   |
| camo_mcca | camo_se     | all          | 798 |    0.7881 |    0.7888 |      -0.0007 |      0.82    |
| camo_mcca | camo_se     | unseen       | 636 |    0.7594 |    0.7604 |      -0.0011 |      0.469   |
| camo_mcca | camo_se     | low_contrast | 266 |    0.7069 |    0.7142 |      -0.0073 |      0.673   |
| camo_mcca | camo_se     | highlight    | 330 |    0.8676 |    0.8604 |       0.0072 |      0.164   |
| camo_mcca | camo_se     | small        | 225 |    0.6238 |    0.6431 |      -0.0193 |      0.76    |
| camo_mcca | camo_base   | all          | 798 |    0.7881 |    0.7935 |      -0.0054 |      0.38    |
| camo_mcca | camo_base   | unseen       | 636 |    0.7594 |    0.7634 |      -0.0041 |      0.863   |
| camo_mcca | camo_base   | low_contrast | 266 |    0.7069 |    0.7208 |      -0.0139 |      0.182   |
| camo_mcca | camo_base   | highlight    | 330 |    0.8676 |    0.8676 |      -0      |      0.839   |
| camo_mcca | camo_base   | small        | 225 |    0.6238 |    0.6432 |      -0.0193 |      0.743   |
| camo_hgf  | camo_base   | all          | 798 |    0.7818 |    0.7935 |      -0.0117 |      0.00761 |
| camo_hgf  | camo_base   | unseen       | 636 |    0.752  |    0.7634 |      -0.0114 |      0.0857  |
| camo_hgf  | camo_base   | low_contrast | 266 |    0.7052 |    0.7208 |      -0.0156 |      0.026   |
| camo_hgf  | camo_base   | highlight    | 330 |    0.8614 |    0.8676 |      -0.0062 |      0.0972  |
| camo_hgf  | camo_base   | small        | 225 |    0.6047 |    0.6432 |      -0.0384 |      0.00113 |
| camo_full | yolo26s-seg | all          | 798 |    0.7874 |    0.7332 |       0.0542 |      0.0974  |
| camo_full | yolo26s-seg | unseen       | 636 |    0.7578 |    0.6916 |       0.0662 |      0.0234  |
| camo_full | yolo26s-seg | low_contrast | 266 |    0.7119 |    0.6397 |       0.0722 |      0.294   |
| camo_full | yolo26s-seg | highlight    | 330 |    0.8665 |    0.8333 |       0.0332 |      0.943   |
| camo_full | yolo26s-seg | small        | 225 |    0.627  |    0.5134 |       0.1136 |      0.0154  |

## Full metrics

| model       | group                         |   mDice |   mIoU |    Sa |    Em |   wFb |   MAE |
|:------------|:------------------------------|--------:|-------:|------:|------:|------:|------:|
| hybrid      | Kvasir                        |   0.902 |  0.849 | 0.916 | 0.944 | 0.882 | 0.029 |
| hybrid      | CVC-ClinicDB                  |   0.877 |  0.825 | 0.914 | 0.947 | 0.859 | 0.018 |
| hybrid      | CVC-ColonDB                   |   0.717 |  0.647 | 0.828 | 0.848 | 0.698 | 0.039 |
| hybrid      | ETIS-LaribPolypDB             |   0.719 |  0.641 | 0.841 | 0.859 | 0.662 | 0.016 |
| hybrid      | CVC-300                       |   0.872 |  0.799 | 0.925 | 0.942 | 0.831 | 0.009 |
| hybrid      | Seen (Kvasir+ClinicDB)        |   0.893 |  0.84  | 0.915 | 0.945 | 0.873 | 0.025 |
| hybrid      | Unseen (ColonDB+ETIS+CVC-300) |   0.732 |  0.66  | 0.841 | 0.86  | 0.699 | 0.029 |
| hybrid      | All test images               |   0.765 |  0.696 | 0.856 | 0.877 | 0.735 | 0.028 |
| yolo26s-seg | Kvasir                        |   0.889 |  0.844 | 0.911 | 0.944 | 0.88  | 0.028 |
| yolo26s-seg | CVC-ClinicDB                  |   0.909 |  0.859 | 0.938 | 0.97  | 0.905 | 0.01  |
| yolo26s-seg | CVC-ColonDB                   |   0.711 |  0.651 | 0.842 | 0.887 | 0.746 | 0.038 |
| yolo26s-seg | ETIS-LaribPolypDB             |   0.596 |  0.542 | 0.82  | 0.845 | 0.66  | 0.023 |
| yolo26s-seg | CVC-300                       |   0.879 |  0.811 | 0.917 | 0.944 | 0.834 | 0.012 |
| yolo26s-seg | Seen (Kvasir+ClinicDB)        |   0.897 |  0.85  | 0.921 | 0.954 | 0.889 | 0.021 |
| yolo26s-seg | Unseen (ColonDB+ETIS+CVC-300) |   0.692 |  0.632 | 0.842 | 0.879 | 0.728 | 0.031 |
| yolo26s-seg | All test images               |   0.733 |  0.676 | 0.858 | 0.895 | 0.761 | 0.029 |
| camo_base   | Kvasir                        |   0.91  |  0.859 | 0.925 | 0.951 | 0.89  | 0.027 |
| camo_base   | CVC-ClinicDB                  |   0.914 |  0.858 | 0.937 | 0.961 | 0.887 | 0.013 |
| camo_base   | CVC-ColonDB                   |   0.76  |  0.676 | 0.842 | 0.871 | 0.722 | 0.037 |
| camo_base   | ETIS-LaribPolypDB             |   0.735 |  0.649 | 0.837 | 0.869 | 0.67  | 0.018 |
| camo_base   | CVC-300                       |   0.878 |  0.805 | 0.928 | 0.95  | 0.839 | 0.008 |
| camo_base   | Seen (Kvasir+ClinicDB)        |   0.912 |  0.858 | 0.929 | 0.955 | 0.888 | 0.022 |
| camo_base   | Unseen (ColonDB+ETIS+CVC-300) |   0.763 |  0.68  | 0.848 | 0.878 | 0.717 | 0.029 |
| camo_base   | All test images               |   0.793 |  0.716 | 0.865 | 0.894 | 0.752 | 0.027 |
| camo_se     | Kvasir                        |   0.905 |  0.852 | 0.919 | 0.948 | 0.887 | 0.027 |
| camo_se     | CVC-ClinicDB                  |   0.891 |  0.836 | 0.927 | 0.946 | 0.873 | 0.018 |
| camo_se     | CVC-ColonDB                   |   0.763 |  0.68  | 0.845 | 0.882 | 0.732 | 0.037 |
| camo_se     | ETIS-LaribPolypDB             |   0.721 |  0.633 | 0.835 | 0.873 | 0.655 | 0.016 |
| camo_se     | CVC-300                       |   0.875 |  0.802 | 0.926 | 0.947 | 0.835 | 0.009 |
| camo_se     | Seen (Kvasir+ClinicDB)        |   0.9   |  0.846 | 0.922 | 0.947 | 0.882 | 0.024 |
| camo_se     | Unseen (ColonDB+ETIS+CVC-300) |   0.76  |  0.677 | 0.85  | 0.885 | 0.718 | 0.028 |
| camo_se     | All test images               |   0.789 |  0.711 | 0.864 | 0.898 | 0.751 | 0.027 |
| camo_mcca   | Kvasir                        |   0.904 |  0.853 | 0.916 | 0.947 | 0.883 | 0.029 |
| camo_mcca   | CVC-ClinicDB                  |   0.896 |  0.838 | 0.928 | 0.949 | 0.872 | 0.017 |
| camo_mcca   | CVC-ColonDB                   |   0.756 |  0.678 | 0.844 | 0.881 | 0.726 | 0.036 |
| camo_mcca   | ETIS-LaribPolypDB             |   0.73  |  0.642 | 0.845 | 0.875 | 0.663 | 0.016 |
| camo_mcca   | CVC-300                       |   0.877 |  0.804 | 0.928 | 0.949 | 0.839 | 0.008 |
| camo_mcca   | Seen (Kvasir+ClinicDB)        |   0.901 |  0.847 | 0.921 | 0.948 | 0.879 | 0.025 |
| camo_mcca   | Unseen (ColonDB+ETIS+CVC-300) |   0.759 |  0.679 | 0.852 | 0.885 | 0.717 | 0.027 |
| camo_mcca   | All test images               |   0.788 |  0.713 | 0.866 | 0.898 | 0.75  | 0.027 |
| camo_hgf    | Kvasir                        |   0.902 |  0.848 | 0.916 | 0.945 | 0.874 | 0.031 |
| camo_hgf    | CVC-ClinicDB                  |   0.894 |  0.835 | 0.925 | 0.946 | 0.864 | 0.018 |
| camo_hgf    | CVC-ColonDB                   |   0.76  |  0.677 | 0.846 | 0.869 | 0.713 | 0.039 |
| camo_hgf    | ETIS-LaribPolypDB             |   0.706 |  0.611 | 0.824 | 0.833 | 0.618 | 0.026 |
| camo_hgf    | CVC-300                       |   0.852 |  0.776 | 0.914 | 0.928 | 0.803 | 0.013 |
| camo_hgf    | Seen (Kvasir+ClinicDB)        |   0.899 |  0.843 | 0.92  | 0.945 | 0.87  | 0.026 |
| camo_hgf    | Unseen (ColonDB+ETIS+CVC-300) |   0.752 |  0.666 | 0.845 | 0.863 | 0.692 | 0.033 |
| camo_hgf    | All test images               |   0.782 |  0.702 | 0.861 | 0.88  | 0.728 | 0.031 |
| camo_full   | Kvasir                        |   0.906 |  0.857 | 0.923 | 0.951 | 0.89  | 0.025 |
| camo_full   | CVC-ClinicDB                  |   0.899 |  0.846 | 0.928 | 0.952 | 0.883 | 0.017 |
| camo_full   | CVC-ColonDB                   |   0.757 |  0.674 | 0.842 | 0.875 | 0.727 | 0.038 |
| camo_full   | ETIS-LaribPolypDB             |   0.726 |  0.642 | 0.84  | 0.879 | 0.67  | 0.015 |
| camo_full   | CVC-300                       |   0.871 |  0.796 | 0.922 | 0.947 | 0.832 | 0.009 |
| camo_full   | Seen (Kvasir+ClinicDB)        |   0.903 |  0.853 | 0.925 | 0.951 | 0.888 | 0.022 |
| camo_full   | Unseen (ColonDB+ETIS+CVC-300) |   0.758 |  0.676 | 0.849 | 0.883 | 0.719 | 0.029 |
| camo_full   | All test images               |   0.787 |  0.712 | 0.864 | 0.897 | 0.753 | 0.027 |

