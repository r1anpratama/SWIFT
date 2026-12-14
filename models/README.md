# models

Put the trained models here. They are attached to the [release v1.0.0](https://github.com/r1anpratama/SWIFT/releases/tag/v1.0.0)
(43 files, 10 GB). Download single files there, or all of them with the [GitHub CLI](https://cli.github.com):

```bash
gh release download v1.0.0 --dir models
```

`training/train_all.sh` writes its checkpoints to this folder, too.

| File | Model | Runs |
|---|---|---|
| `transfer_s{0..4}.pt` | **SWIFT Transfer** | 5 |
| `indonesia_only_s{0..4}.pt` | **SWIFT Indonesia-Only** | 5 |
| `pretrain_100sta.pt` | pretrained on TSMIP, the start of SWIFT Transfer | 1 |
| `adapted_ttsam.pt` | Adapted TT-SAM | 1 |

The figures of the paper show the runs `transfer_s3` and `indonesia_only_s0`.

<details>
<summary><b>Models of the ablations (Section 3.4)</b></summary>

<br>

| File | Difference | Runs |
|---|---|---|
| `pretrain_20sta.pt` | pretrained on TSMIP with at most 20 instead of 100 stations per event | 1 |
| `transfer20_s{0..4}.pt` | SWIFT Transfer from `pretrain_20sta.pt` | 5 |
| `transfer_uniform_s{0..4}.pt`, `indonesia_only_uniform_s{0..4}.pt`, `transfer20_uniform_s{0..4}.pt` | observation time drawn uniformly from 3 to 15 s during training | 15 |
| `transfer20_no_l2sp_s{0..4}.pt` | `transfer20` without the L2-SP penalty | 5 |
| `transfer20_no_hinge_s{0..4}.pt` | `transfer20` without the hinge penalty | 5 |

</details>

Each fine-tuned model comes with its training history, `<name>_history.csv`: loss, validation error, and learning rate per
epoch.
