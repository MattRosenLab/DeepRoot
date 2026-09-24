# nnU-Net inference runtime

Source: [MIC-DKFZ/skeleton-recall](https://github.com/MIC-DKFZ/skeleton-recall),
commit `bbd958f86ef29985c157998a63ebd91493b11419`.

This directory contains the nnU-Net modules needed by DeepRoot inference:
image readers, preprocessing, network construction, prediction, and export.
Training, dataset conversion, planning tools, and unrelated command-line entry
points are omitted. Retained Python modules preserve their upstream implementation.
Packaging metadata is specific to DeepRoot. The Apache-2.0 license is in `LICENSE`.

DeepRoot constructs the pretrained network from its supplied plans and initializes
`nnUNetPredictor` directly. Use this package through the DeepRoot CLI in an isolated
environment, without another installed nnunetv2 distribution.

Upstream citation:

```bibtex
@article{kirchhoff2024skeleton,
  title={Skeleton Recall Loss for Connectivity Conserving and Resource Efficient Segmentation of Thin Tubular Structures},
  author={Kirchhoff, Yannick and Rokuss, Maximilian and Roy, Saikat and others},
  journal={European Conference on Computer Vision},
  year={2024}
}
```

nnU-Net is developed by the Applied Computer Vision Lab of Helmholtz Imaging and
the Division of Medical Image Computing at the German Cancer Research Center.
