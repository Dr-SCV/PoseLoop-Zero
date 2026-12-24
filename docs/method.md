# PoseLoop-Zero: full method description

This is the description that belongs to the public entries on the BOP leaderboards, with every choice that touched ground truth.

## Single view: PoseLoop-Zero

PoseLoop-Zero: model-based 2D/6D detection and 6D localization of unseen objects without any training of our own. It uses four published models (SAM 3, DINOv3, WAPR, Metric6D). Our own steps: hypothesis racing, self-registration of depth to colour, two independent judges with cross-model jumps (WAPR sees colour + depth, the Metric6D network sees only colour; where they disagree, one model proposes new poses for the other), a decision stage (contrastive render test, twin search, physical exclusion, explaining away), and image-level assignment with residual search for Track 1.

Onboarding (CAD only, ~3 s per object): 162 rendered views per object with DINOv3 ViT-L/16 (Simeoni et al., 2025) CLS and patch tokens; a filled 32-voxel grid of the model; the geometric twins of the model, i.e. rigid motions that map its surface almost onto itself (mean distance < 2.5 % of the diameter) and are not declared symmetries.


1. Proposals: SAM 3 (Carion et al., 2025) with four generic noun phrases ("object", "item", "toy", "part"), no object names.

2. 2D class scores: DINOv3 matching of every proposal against the templates of all objects (semantic score, appearance score, size check from the masked depth) times the SAM 3 confidence. No class is fixed here.

3. Hypothesis racing (ours) over (proposal, class, start pose). Round 0: up to 60 proposals; the 40 best with their 40 best classes, the others with 10; 6 start poses, 2 WAPR iterations (Wang et al., ECCV 2026) on a simplified mesh, WBPS scoring. Selection: at most 5 classes per proposal, one candidate per object and place (0.25 x diameter), 80 candidates per image. Round 1: 24 start poses + the round 0 pose, 1 WAPR iteration, WBPS keeps 6, then 2 WAPR + 2 SAPR iterations, WBPS picks the pose.

   Self-registration (ours): when the depth map of a sensor is not exactly registered to its colour image, all poses of the image carry the same 2D shift. Contours of the confident poses of the image (silhouette, depth steps, creases) are rendered and moved over the oriented colour gradient, and all of them vote for one shift of the image (at least 5 voting poses, else no shift; at most 5 px; no labels, no other images). The depth map and the poses are moved by it, SAPR polishes the poses, WBPS scores them again, and the final score is the mean of both scores.

4. Two judges and cross-model jumps (ours). Every pose is rendered and scored a second time by the pose network of Metric6D (public code and weights, December 2026, trained by its authors on synthetic RGB only), which never sees the depth map. Fit first, then ask (ours): depth maps and colour images often disagree a little in place and scale, and a render that is not lined up with the photo gets a low logit even for a right pose; so every pose is first fitted to the dense RGB correspondences in image position and size (2 fits, no rotation), only for the rating, and the best logit counts. Places where both judges are sure are settled. For up to 24 other (proposal, class) hypotheses per image, the pose is turned into the 24 rotations of the cube group, the RGB network ranks the renders, its dense correspondences for the best 5 are lifted to 3D with the depth map, and a batched RANSAC gives the pose that they ask for; SAPR polishes it on RGB-D, and it replaces the old pose when WBPS rates it higher by more than 0.02. Geometric twins of a pose (see step 5) are compared once more by the RGB judge (the twin wins with a margin of 0.3 in logit and an own logit above -1). Finally every pose is moved parallel to the image by half of the median displacement of its dense RGB correspondences: half way between what the depth map and what the colour image ask for. The Metric6D detection and pose pipeline itself is not used.

5. Decision (ours). Contrastive render test: when two hypotheses of different objects claim the same place with nearly equal WBPS scores (difference < 0.06, both > 0.75), e.g. objects of the same shape with different texture, both are rendered and the photo is compared with each of them only where the two renders differ: evidence = weighted mean difference of the DINOv3 patch similarities (weight = visible share x (1 - similarity of the two renders)) + the same for pixel chromaticity. The WBPS score is corrected by 0.2 x the mean evidence against the rivals. Twin search: cups, cans and boxes look the same in depth after a turn, and a few start poses miss the right one; every accepted pose of an object with geometric twins gets its twin poses, SAPR refines them (2 iterations) and WBPS chooses among the pose and its twins. Physical exclusion: two solid objects cannot fill the same space, so hypotheses of different objects compete when their posed CAD volumes overlap (IoU > 0.1) or when they come from the same proposal. Explaining away: hypotheses are accepted in the order of their corrected score, and only accepted hypotheses suppress others, by the factor 1 / (1 + exp((s_accepted - s) / 0.03)). Similar parts are thus told apart after pose estimation, not before it, and true neighbours in clutter do not suppress each other.

6. Track 2: score = percentile of (WBPS + 0.2 x RGB logit) x (percentile of the 2D score)^0.25 x decision factor (the decision between rivals uses WBPS + 0.01 x RGB logit); poses of one object closer than 0.1 x diameter are merged.

   Track 3: boxes of the CAD models projected at our Track 2 poses (they cover occluded parts, as the amodal ground truth does), same scores; other screened hypotheses and unscreened 2D detections follow with 0.1 x their score.

   Track 1: racing only among the objects listed for the image, then a 0/1 programme assigns poses to the listed objects (no two poses may share volume, IoU > 0.1; every object at most its listed number) with maximal total evidence, which includes the contrastive render test (ours); a pose that shares volume with a better pose of another object is weighted down as in step 5. Residual search (ours): the confident poses are rendered and explain part of the depth image; listed objects that are still missing are searched in the rest, near the known objects first, by the same racing. The target lists are not used for Tracks 2 and 3.

Time per image: SAM 3 + DINOv3 + all racing rounds + contrastive render test + twin search + self-registration + RGB judge + cross-model jumps (Track 1: + residual search; Track 1 reuses the Track 2 hypotheses of the image and counts their full time); WAPR networks run as TensorRT 10.16 FP16 engines on one RTX A6000. The remaining decision steps run afterwards on the CPU and are not included.

### Which version is behind which number

- Tracks 2 and 3 (0.855 / 0.812): the full single-view method as described above, `scripts/run_single_view.sh`.
- Track 1 (0.845): the same without step 4 (second judge and cross-model jumps). This is also what the script runs for Track 1.
- Each track uses one fixed version with the same constants on all seven datasets.

### Constants and ground truth

No training by us. Global constants were chosen on LM-O, on a 100-image subset of T-LESS (test images with public ground truth) and checked on the public validation images of HB and ITODD, so results on LM-O and T-LESS are slightly optimistic; the public ground truth of IC-BIN was used once to find out why cups got wrong turns, which led to the twin search (it has no tuned constant, and it was checked on the other four sets); the public ground truth of T-LESS and LM-O was also used to discover that poses are shifted against the colour image, but the shift itself is always estimated without ground truth; a drop of the official TUD-L score of an earlier version (v10) led to the rule of 5 voting poses, whose value was set without labels; large drops of the official IC-BIN and YCB-V scores of version v12 were traced with the public ground truth of these two sets, and the fit before the rating and the constants of the RGB judge were chosen afterwards, with IC-BIN and a fifth of YCB-V among the development sets, so these results are slightly optimistic as well. Several versions were evaluated privately on the server before this one. The same constants are used for all datasets.

## Multi-view: PoseLoop-Zero-MV

MULTI-VIEW, OFFLINE: all test images of a scene are used jointly (T-LESS 50, YCB-V 75, HB 100, IC-BIN 50 images per scene, LM-O 200 images that fall into several static parts; ITODD has only about 3 images per arrangement, and 143 of its 721 images could be chained; TUD-L shows one object per image, so nothing can be chained there and its rows are those of the single-view method). Its scores should therefore not be compared one to one with single-view methods.

Input: the Track 2 rows of PoseLoop-Zero of every single image (SAM 3, DINOv3, WAPR and Metric6D networks + our hypothesis racing, two judges and decision stage), the depth maps and the camera intrinsics. The camera poses that come with T-LESS and YCB-V are NOT used (only read to report the error of our own cameras), and no ground truth is used at test time. The object lists of Track 1 are not used for Tracks 2 and 3.


1. Self-calibration: the objects are the calibration target (idea of CosyPose, Labbe et al., ECCV 2020; own implementation). Sure poses of the image with most objects start a world; an image joins when one of its sure poses, laid on the same object of the world (all symmetries tried), makes at least 3 (else 2) objects and at least 60 % of the sure objects known to both agree within 0.15 diameters. Camera and object poses are then refined in turns. Images that do not fit start the next world. Only images at most 50 places away in the image order are tried.

2. Static check on the depth maps (ours): an image leaves a world when its depth map does not show the strong objects of the world where they should be. A scene that is rearranged halfway (LM-O) is cut into its static parts in this way.

3. Voting (ours): every hypothesis of every image, also the weak ones, is moved into the world and clustered per object (0.15 diameters, symmetry-aware). The score of a world object is the mean of the single-view scores over the images, weighted by the share of its surface that each depth map leaves visible, times the square root of its depth agreement in these images. An image that sees the place but not the object votes against it.

4. Change test (ours): one object may have been moved while the rest stood still. The surface that image i sees at the object is looked up in the depth maps of the others; an image that looks through it shows another state of the scene and does not vote for image i. When the depth map of an image itself refutes a world object, its score there is multiplied by 0.1.

5. Exclusion in the world: solid objects cannot share space (IoU of the posed CAD volumes > 0.1), handled as explaining away with the scores that hold for the image.

6. Output: the world objects are projected into every image where at least 5 % of their front is visible, score x (0.7 + 0.3 x own score of the image); single-view rows without a world object at their place follow with 0.1 x their score. Images that belong to no world keep their single-view rows.

   Track 1: the best poses of the listed objects among these rows; images that belong to no world (TUD-L, most of ITODD) keep the rows of the single-view Track 1 method (PoseLoop-Zero, without step 4), which also fill listed objects without a pose. Track 3: boxes of the CAD models projected at these poses (amodal), same scores.

Time per image: full time of the single-view method for the image + the fusion time of the scene divided by its number of images (fusion on CPU). All images of the scene have to be processed first.

### Constants and ground truth

Global constants, the same for all datasets, were chosen with the public ground truth of the T-LESS, YCB-V, LM-O and IC-BIN test sets, so these four results are optimistic; HB and ITODD have no public ground truth for the test images and were not used for the multi-view part.
