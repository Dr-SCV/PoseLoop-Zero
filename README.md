# PoseLoop-Zero: Unseen-Object 6D Pose Estimation with Pose in the Loop

**PoseLoop-Zero** finds objects it has never been trained on, from their CAD models alone, and estimates their 6D poses in RGB-D images. **We train nothing**: the method connects four published networks (SAM 3, DINOv3, WAPR, Metric6D) with a decision process of its own. The main idea is that the class of an object is decided *after* pose estimation, not before it: many (proposal, class, start pose) hypotheses race against each other, and the pose that explains the image best also decides what the object is and where its 2D box lies.

**PoseLoop-Zero-MV** adds the joint use of all test images of a scene. The objects themselves calibrate the cameras; no given camera pose is used.

---

## Leaderboard Results (BOP-Classic-Core)

Best ranks on the official [BOP leaderboards](https://bop.felk.cvut.cz/leaderboards/) with the date and time they were recorded. The boards are live and ranks change as new methods are submitted, so follow the links for current standings.

| Task | Method | Best rank (as of) | Mean | LM-O | T-LESS | TUD-L | IC-BIN | ITODD | HB | YCB-V | s/img |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| [Track 1: 6D localization](https://bop.felk.cvut.cz/leaderboards/pose-estimation-unseen-bop23/bop-classic-core/) (AR) | `PoseLoop-Zero-MV` | **#1** (2026-12-24 20:04 UTC) | **0.883** | 0.798 | 0.938 | 0.952 | 0.786 | 0.795 | 0.977 | 0.934 | 34.05 |
| [Track 2: 6D detection](https://bop.felk.cvut.cz/leaderboards/pose-detection-unseen-bop24/bop-classic-core/) (AP) | `PoseLoop-Zero-MV` | **#1** (2026-12-24 20:04 UTC) | **0.910** | 0.841 | 0.962 | 0.982 | 0.848 | 0.802 | 0.983 | 0.950 | 37.34 |
| [Track 3: 2D detection](https://bop.felk.cvut.cz/leaderboards/detection-unseen-bop23/bop-classic-core/) (AP) | `PoseLoop-Zero-MV` | **#1** (2026-12-24 20:04 UTC) | **0.843** | 0.712 | 0.905 | 0.938 | 0.761 | 0.702 | 0.967 | 0.915 | 37.34 |
| Track 3: 2D detection (AP) | `PoseLoop-Zero` (single view) | **#1** (2026-12-24 18:37 UTC) | **0.812** | 0.703 | 0.824 | 0.938 | 0.747 | 0.686 | 0.897 | 0.888 | 36.83 |
| Track 2: 6D detection (AP) | `PoseLoop-Zero` (single view) | #4 (2026-12-24 18:37 UTC) | 0.855 | 0.801 | 0.853 | 0.982 | 0.753 | 0.801 | 0.897 | 0.901 | 36.83 |
| Track 1: 6D localization (AR) | `PoseLoop-Zero` (single view) | #6 (2026-12-24 18:01 UTC) | 0.845 | 0.766 | 0.814 | 0.952 | 0.745 | 0.799 | 0.940 | 0.901 | 22.59 |

The best other method at that time: Track 1 Auto-6DPose 0.869, Track 2 Auto-6DPose 0.873, Track 3 Metric6D (RGB-D) 0.802.

![Track 2 on 2026-12-24](assets/leaderboard/2026-12-24_track2_6d_detection.png)

<details><summary>Screenshots of Track 1 and Track 3</summary>

![Track 1 on 2026-12-24](assets/leaderboard/2026-12-24_track1_6d_localization.png)
![Track 3 on 2026-12-24](assets/leaderboard/2026-12-24_track3_2d_detection.png)
![Track 3 on 2026-12-24, before the multi-view entry](assets/leaderboard/2026-12-24_track3_2d_detection_single_view.png)

</details>

### How to read these numbers

- **PoseLoop-Zero-MV is an offline multi-view method.** It uses all test images of a scene together (T-LESS 50, YCB-V 75, HB 100, IC-BIN 50 images per scene), while most entries on these boards look at one image at a time. Compare it with multi-view methods; the single-view rows are the ones to compare with single-view methods. TUD-L and most of ITODD offer nothing to chain, so those columns are nearly the single-view result.
- **Constants were partly chosen on test sets with public ground truth.** One set of constants is used for all datasets, but it was chosen with the public ground truth of LM-O, T-LESS, IC-BIN and YCB-V, so these four columns are slightly optimistic. The test ground truth of HB and ITODD is not public; only their public validation images were used, and only for the single-view part.
- The full account, with every choice that touched ground truth, is in [docs/method.md](docs/method.md).

---

## Method

```text
Onboarding (CAD only, a few seconds per object)
  162 rendered views ─► DINOv3 templates      CAD surface ─► geometric twins, filled voxel grid

Single view
  1  SAM 3 proposals from generic words ("object", "item", "toy", "part")
  2  DINOv3 class scores for all objects: no class is fixed here
  3  Hypothesis racing: (proposal, class, start pose) ─► many cheap WAPR runs ─► few full refinements
  4  Self-registration: all poses of the image vote for one shift between depth and colour
  5  Two judges: WAPR sees RGB-D, the Metric6D network sees only colour;
     where they disagree, one proposes new poses to the other (cross-model jumps)
  6  Decision: contrastive render test, twin search, physical exclusion, explaining away
  ─► Track 2: 6D detections   Track 3: boxes of the posed CAD models   Track 1: 0/1 programme over the listed objects

Multi-view (-MV)
  7  Self-calibration: sure objects shared by two images give the camera motion
  8  Static check and change test on the depth maps: images or objects that moved do not vote
  9  Visibility-weighted voting of every hypothesis of every image, exclusion in the world, projection into all images
```

What is new here, as far as we know:

- **Hypothesis racing** over proposals, classes and start poses with a fixed budget per image, instead of one class per detection.
- **Contrastive render test**: two objects claim the same place with nearly equal scores, so the photo is compared with both renders *only where the renders differ*.
- **Physical exclusion with explaining away**: hypotheses compete when their solids would share volume, so true neighbours in clutter do not suppress each other.
- **Fit first, then ask**: a colour-only judge rates a pose after a small fit to its own correspondences, because depth and colour images rarely line up exactly.
- **Cross-model jumps** between a network that sees depth and one that does not.
- **Multi-view voting with a change test**: each image decides from the depth maps whether another image still shows the same state of the scene.

The self-calibration from objects follows the idea of [CosyPose](https://arxiv.org/abs/2008.08465) (Labbé et al., ECCV 2020), with our own implementation.

---

## Installation

Tested with Python 3.11, PyTorch 2.7 (CUDA 12.6) and one RTX A6000 (48 GB). The jump stage needs about 20 GB of GPU memory, the others about 14 GB.

```bash
git clone https://github.com/Dr-SCV/PoseLoop-Zero.git && cd PoseLoop-Zero
pip install -r requirements.txt          # torch for your CUDA version first; nvdiffrast from its repository
bash scripts/setup_third_party.sh        # WAPR, Metric6D (+ weights), bop_toolkit at the versions we used
hf auth login                            # SAM 3, DINOv3 and WAPR weights need an accepted licence on Hugging Face
```

Datasets in the usual [BOP format](https://bop.felk.cvut.cz/datasets/) go to `bop_data/<dataset>/` (`models`, `models_eval`, `test...`, `test_targets_bop19.json`).

| Variable | Default | Meaning |
| :--- | :--- | :--- |
| `BOP_PATH` | `./bop_data` | BOP datasets |
| `POSELOOP_WORK` | `./outputs` | caches, hypothesis files, submissions |
| `WAPR_DIR`, `METRIC6D_DIR` | `./third_party/...` | clones of the two projects |
| `WAPR_BACKEND` | `torch` | `trt` runs WAPR with TensorRT, as in our reported times |

## Usage

```bash
bash scripts/run_single_view.sh tless          # Tracks 2, 3 and 1; T1=0 skips Track 1. Finished steps are kept.
bash scripts/run_multi_view.sh tless           # PoseLoop-Zero-MV from the files of the first command, CPU only
bash scripts/evaluate.sh det outputs/submissions/PoseLoop-Zero-MV-det_tless-test.csv   # det | loc | 2d, sets with public ground truth
```

Dataset names: `lmo tless tudl icbin itodd hb ycbv`. The submission files are written to `outputs/submissions/` in the format of the BOP server.

## Repository Structure

```text
poseloop_zero/
├── onboard_templates.py  find_twins.py                 CAD onboarding
├── propose_sam3.py  classify_proposals.py              proposals and 2D class scores
├── race_poses.py                                       hypothesis racing (WAPR)
├── contrastive_test.py  twin_search.py                 render test between rivals, geometric twins
├── self_registration.py  realign.py                    shift between depth and colour
├── rgb_judge_fit.py  rgb_judge_score.py                colour-only judge (Metric6D network)
├── cross_model_jump.py  twin_rows.py  merge_judges.py  jumps, twins decided by colour, final poses
├── decide.py                                           decision stage, Track 2
├── classify_2d.py export_2d.py rank_2d_tail.py boxes_from_poses.py    Track 3
├── residual_search.py merge_residual.py assign_listed.py              Track 1
├── multiview_fuse.py multiview_output.py multiview_listed.py          PoseLoop-Zero-MV
└── solid.py verify.py dino_features.py fast_ap.py check_submission.py paths.py
scripts/   run_single_view.sh  run_multi_view.sh  evaluate.sh  setup_third_party.sh
docs/      method.md (full description and disclosures)
```

## License and Credits

Our code is released under the **MIT License** (see [LICENSE](LICENSE)). The networks it calls are the work of others and keep their own licenses: [WAPR](https://github.com/WangYuLin-SEU/WAPR) (Wang et al., ECCV 2026), [Metric6D](https://github.com/gaoxiang12/Metric6D), [SAM 3](https://huggingface.co/facebook/sam3) and [DINOv3](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m) (Meta). Nothing of them is redistributed here, and the WAPR weights may only be used for non-commercial purposes. Please cite them as well when you use this code.

## Citation

```bibtex
@misc{poseloopzero_2026,
  title        = {PoseLoop-Zero: Unseen-Object 6D Pose Estimation with Pose in the Loop},
  author       = {Dr-SCV},
  year         = {2026},
  howpublished = {\url{https://github.com/Dr-SCV/PoseLoop-Zero}}
}
```
