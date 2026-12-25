# Training and evaluation

## Released model v2

We trained all ResNet-18 layers for 20 epochs on a Tesla T4. See [history](history.json) and [Kaggle validation](candidate.json). The best validation mAP occurred at epoch 19 (55.16%, Rank-1 69%). The last epoch reached 55.02% mAP and 70% Rank-1. We followed the preselected mAP rule. Local CPU validation gave 55.17% mAP and 69% Rank-1 on the same 100 queries. The architecture, preprocessing and identity partitions match v1. Augmentation, batch construction, optimizer and trainable layers changed, so we cannot attribute gains to more epochs alone.

Each step uses 16 identities and four images per identity. Sampling repeats photos only when fewer than four are available. The loss combines label-smoothed cross-entropy and the batch-hard cosine triplet loss described below. AdamW starts at 0.00003 for the body, 0.00015 for the last block and 0.001 for the classifier. Cosine decay, random horizontal flips, padded crops and random erasing regularize training.

The notebook tracked a conservative 10% false acceptance budget in a separate paired diagnostic. Its 0.22 limit rejected 45 of 75 known queries under the original fixed split. That violates our pre-existing 50% coverage floor. We therefore applied the original validation cost rule to the CPU checkpoint before scoring v2 on the official queries. At distance 0.26, 2/25 strangers passed and 33/75 known queries were rejected. The paired diagnostic at this limit gave 20/100 and 47/100. These denominators describe different galleries. The app and official evaluation both use 0.26. See [validation curves](validation.json). We had already seen v1 benchmark results, so this is a follow-up comparison on the same benchmark. No official images were used for fitting, checkpoint choice or calibration.

## Historical v1 experiment


## Split and training

Seed 42 shuffles the 751 training identities. [train_ids.txt](train_ids.txt) lists 651 identities (11,332 images) and [val_ids.txt](val_ids.txt) lists 100 (1,604 images). The first sorted image of each validation identity becomes a query. The rest form the validation gallery. The official test folders were reserved for final scoring.

Both runs resize images to 128 × 64 and apply ImageNet normalization. The baseline uses unchanged torchvision ResNet-18 features after global average pooling. Caching outputs through the first block of layer 4 saved repeated CPU computation. We fine-tuned the last residual block and a temporary classification head for four epochs. The optimizer is Adam at 0.0001 for the block and 0.001 for the head. There is no image augmentation.

Each step samples eight distinct people and four photos per person with replacement. The classifier rewards the correct training ID. For each normalized embedding, the triplet term adds max(0, farthest positive distance − nearest negative distance + 0.3). Hard examples drive learning until a positive sits at least 0.3 closer than the negative. Inference discards the classifier. Sampling with replacement can duplicate views.

## Decision rule

The gallery omits every fourth sorted query ID for the open-set experiment. We compare the best remaining cosine distance with a fixed limit. Stranger acceptance is the fraction of removed-ID queries with a distance at or below the limit. Known rejection is the fraction of retained-ID queries above it. This measures refusal separately from incorrect names.

Assume an operator can manually review rejects and that a false link costs twice as much as a missed link, weighting the two populations equally. On validation the unconstrained baseline minimized twice the acceptance rate plus the rejection rate by rejecting everything. Before opening the test set, we added a requirement that at least half the known validation queries pass. We then minimized the same cost for both models over limits from 0 to 1 in 0.01 steps. The original baseline entry in training.log records the preliminary rule. [v1 validation](experiments/v1/validation.json) records the frozen choices and full curves.

| Validation | Limit | Strangers accepted (25) | Known rejected (75) |
|---|---:|---:|---:|
| Baseline | 0.19 | 40% | 46.67% |
| Trained, stricter | 0.30 | 16% | 57.33% |
| Trained, selected | 0.32 | 24% | 37.33% |
| Trained, looser | 0.34 | 52% | 16% |

The selected limit corresponds to a minimum similarity of 0.68. Only 25 validation strangers were available, so one error changes the rate by four percentage points. The much larger official gallery is a harder case. Never adjust the threshold after seeing test results.

## Retrieval and limitations

Rank-1 counts queries whose first eligible result is correct. AP averages precision at each correct rank. mAP averages AP over queries with eligible positives. Junk (-1) and same-ID same-camera entries are excluded, while unrelated same-camera candidates stay. We rank individual images for benchmark retrieval. The app groups them by target after scoring.

The UI is a local research demo with no authentication. SQLite scans every stored embedding. The gallery must be rebuilt when weights change. The model is sensitive to viewpoint, scale and clothing. For vessels, first gather authorized cross-camera examples including night conditions and repainting. Split by vessel, retrain and recalibrate using site-specific operating costs.

## Reproducing the GPU run

Import Kaggle_ReID.ipynb in a private Kaggle notebook. Enable GPU and Internet and run all cells. The notebook is self-contained. It downloads and checks the two public archives, extracts only training images in temporary storage and recreates the same identity lists. Download reid_candidate.zip at completion. No account keys or GitHub access are needed. Regenerate the notebook with python make_notebook.py after editing the sources.

The GPU trial starts with ImageNet weights. It trains all layers with separate learning rates, mixed precision, random crops, flips and erasing. Every batch draws 16 identities with four views each. It saves the highest validation mAP across up to 20 epochs and stops after five epochs without improvement or at the first epoch boundary past 110 minutes. The time check excludes downloads. The final epoch need not win.

For a second validation diagnostic, each of the 100 identities is queried once against the other identities alone, then with its own cross-camera views restored. The stricter rule minimizes known rejections subject to at most 10% stranger acceptance. On the original CPU model, the v1 0.32 limit gives 51 stranger accepts and 38 known rejections out of 100 each. The strict 0.26 limit gives 7 accepts and 82 rejections. This is too costly for the original coverage requirement. The archived v1 model used 0.32. See calibration_v1.json and run python calibrate.py after local training.

Compare the candidate with v1 on validation Rank-1 (42%), mAP (27.68%) and both error curves under this same paired protocol. The history combines paired decision rates with standard retrieval scores. The nested retrieval section in candidate.json uses the original fixed subset of 25 strangers. Keep the protocols separate. The GPU experiment does not access official query or gallery images. Keep weights and threshold together and regenerate the gallery if changing models. The original test results describe v1 only.
