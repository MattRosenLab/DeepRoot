# Third-party source and attribution

- `vendor/skeleton-recall/nnunetv2`: MIC-DKFZ Skeleton Recall / nnU-Net, copied from
  commit `bbd958f86ef29985c157998a63ebd91493b11419` of
  https://github.com/MIC-DKFZ/skeleton-recall. Apache License 2.0 is preserved in
  `vendor/skeleton-recall/LICENSE`; upstream provenance and citation information are
  preserved in `vendor/skeleton-recall/PROVENANCE.md`.
- `deeproot/sr_network.py`: the supplied pretrained SR architecture, relocated
  without changing the network. `deeproot/spatial.py` contains only the inference
  utilities from the supplied implementation, which credits Benjamin's lab2im
  package. The original attribution is retained.
- PyTorch, dynamic-network-architectures, acvl-utils, batchgenerators, and other
  dependencies retain their respective upstream licenses in the installed packages.
- `deeproot/traits.py` is adapted from the authors' supplied
  `root_thickness_flush_angle_v3.1.py`; method refinements and source checksum are
  documented in `docs/TRAITS.md`.

No license has been chosen here for the authors' original code, pretrained weights,
manuscript, or example data. That decision is left to the authors. This notice does
not relicense any source or asset.
