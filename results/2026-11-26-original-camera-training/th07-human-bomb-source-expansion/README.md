# TH07 human Bomb use in Stage 1

Four new human authors contributed 8 Stage 1 X-button onsets. The original counted 6 Bomb uses. Exactly 6 uses also have a causally aligned 96×112 image and a verified before/after stock transition.

| Replay author | Start spares / Bomb | Stage 1 end spares / Bomb | Misses | X onsets | Bomb uses | Image-aligned uses |
|---|---:|---:|---:|---:|---:|---:|
| [RainingDonuts](https://github.com/Moonbow1969/touhou-training/releases/download/camera-training-2026-11-26/th07-retail-stage1-human-bomb-requests-36.zip) | 4 / 3 | 4 / 3 | 0 | 1 | 0 | 0 |
| [XephyrEnigma](https://github.com/Moonbow1969/touhou-training/releases/download/camera-training-2026-11-26/th07-retail-stage1-human-bomb-requests-60.zip) | 2 / 3 | 1 / 1 | 1 | 4 | 3 | 3 |
| [TORI](https://github.com/Moonbow1969/touhou-training/releases/download/camera-training-2026-11-26/th07-retail-stage1-human-bomb-requests-61.zip) | 2 / 3 | 2 / 2 | 0 | 1 | 1 | 1 |
| [Henry.T](https://github.com/Moonbow1969/touhou-training/releases/download/camera-training-2026-11-26/th07-retail-stage1-human-bomb-requests-62.zip) | 2 / 3 | 2 / 1 | 0 | 2 | 2 | 2 |

![Original pre-action crops and physical Bomb outcomes](original-examples.png)

The two private Gamer playback lanes recorded 10,626 original cameras, 10,270 four-tick imitation windows and 43,627 time- and key-matched original stock measurements. 10,173 windows have an independently verified spend label. A recorded X edge requires a previous unpressed sample. A confirmed spend requires the original use counter to increment by one while inventory drops by one and misses stay constant, in a bracket no wider than two game ticks. Windows whose actuator/stock alignment is unknown have label `-1`. The receiver uses the original pre-action image. The original counter and later HUD frames supply labels only.

RainingDonuts selected four starting spare lives. Its X edge at tick 9371 left inventory and the original use counter unchanged. Resource strata remain in the manifest. Credits were selected from genuine six-stage replay files for Stage 1 X onsets. Selection enriches this small training supplement for rare events. Public submission clear provenance is stored separately from the Stage 1 playback evidence. Author names, source links and replay SHA-256 are in each enrollment. No prior held authors were enrolled.

The 16 previously screened authors yielded one eligible author. Eight additional archive files were examined in the [frozen source order](expanded-candidate-order.json), yielding three more. Both source bytes and six-stage native input fingerprints were deduplicated. The four checksummed source ZIPs above total 133.4 MB. Measured workspace-plus-rolling-archive high water was 173.1 MB under the 0.45 GiB cap.

[Training manifest](qualified-train.json) · [Native resource and capture accounting](physical-bomb-source-summary.json) · [Replay sources screened](expanded-source-intake.json) · [Reproduce native spend labels](../../../tools/rollout-worker-probe/th07-retail100b/human-bomb-audit/README.md)
