# Training and evaluation

## Split and training

Seed 42 shuffles the 751 training identities. [train_ids.txt](train_ids.txt) lists 651 identities (11,332 images) and [val_ids.txt](val_ids.txt) lists 100 (1,604 images). The first sorted image of each validation identity becomes a query. The rest form the validation gallery. The official test folders were reserved for final scoring.

Both runs resize images to 128 × 64 and apply ImageNet normalization. The baseline uses unchanged torchvision ResNet-18 features after global average pooling. Caching outputs through the first block of layer 4 saved repeated CPU computation. We fine-tuned the last residual block and a temporary classification head for four epochs. The optimizer is Adam at 0.0001 for the block and 0.001 for the head. There is no image augmentation.

Each step samples eight distinct people and four photos per person with replacement. The classifier rewards the correct training ID. For each normalized embedding, the triplet term adds max(0, farthest positive distance − nearest negative distance + 0.3). Hard examples drive learning until a positive sits at least 0.3 closer than the negative. Inference discards the classifier. Sampling with replacement can duplicate views.

## Decision rule

The gallery omits every fourth sorted query ID for the open-set experiment. We compare the best remaining cosine distance with a fixed limit. Stranger acceptance is the fraction of removed-ID queries with a distance at or below the limit. Known rejection is the fraction of retained-ID queries above it. This measures refusal separately from incorrect names.

Assume an operator can manually review rejects and that a false link costs twice as much as a missed link, weighting the two populations equally. On validation the unconstrained baseline minimized twice the acceptance rate plus the rejection rate by rejecting everything. Before opening the test set, we added a requirement that at least half the known validation queries pass. We then minimized the same cost for both models over limits from 0 to 1 in 0.01 steps. The original baseline entry in training.log records the preliminary rule. [validation.json](validation.json) records the frozen choices and full curves.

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
