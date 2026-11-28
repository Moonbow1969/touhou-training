# 261128 TH07 phase-aware direction-risk design

The follow-up will test whether a direction prior transfers across independent TH07 originals and whether the verified phase improves that prior. The target is 20 exact original TRAIN groups with complete 160-update direction outcomes and representation across the Stage 1 route and Letty sequence. The phase comparison is a new offline diagnostic. The previously published image-history and direction-only results remain bound to their existing cohorts.

## Original phase and timing

Label the **intervention** state. A practice menu selection describes the opening scene, and the eventual intervention may be in a later phase. Exact-tick evidence comes from the signed original phase observer and camera identity. The original label is `unknown` whenever the witness is absent or the phase is ambiguous at a transition. Late route requires an independently witnessed pre-Letty Stage 1 route state.

Use a coherent nearby native witness with the same phase. This gives the adapter a way to reject ambiguous nested callbacks. For example, original 21749701 was configured for the second nonspell, and its actual tick 32 still witnessed Sub38. The native witness determines the label at each intervention.

| Phase | Original witness at the intervention |
| --- | --- |
| Late route precursor | Playable Stage 1 route, before verified Letty entrance or active phase |
| First nonspell | Letty Sub38, passive spell state and verified callback conditions |
| Lingering Cold | Active Normal spell ID3 |
| Second nonspell | Letty Sub39, passive spell state and verified callback conditions |
| Final spell | Active Normal spell ID7 |

Report acquisition timing independently of phase. Legacy cases are keyed to the original miss counter. Contact-timed cases require an authenticated original first-contact transition, a predeclared lookback from **24 to 48 native updates**, and a game-side witness that the player was still controllable at intervention. Record contact, later commit, first miss, the actual camera lead, and the applicable signed protocol. Confirm contact with the existing native latch and commit evidence where the source protocol specifies them. Include every enrolled original disposition. Contact already underway or a locked player at the chosen tick invalidates the contact-timed intervention. [Original phase audit code](../../../scripts/score_th07_letty_full_horizon.py) · [Existing contact pilot](../th07-direction-contact-pilot/README.md).

## Fixed comparison

Leave all directions, anchors and duplicates from an original in one fold. Weight original groups equally, splitting each original's contribution across its verified anchors. The nine eight-update interventions retain their physical 64- and 160-update outcome definitions. Keep duplicate neutral as technical evidence. Record acquisition regime and phase in the per-original table and report the observed mixture for every fold.

Fit a direction prior over the existing eight-update survival bins. For each direction and bin, use weighted first-miss events `E` and exposures entering that bin `R`. The global rate is `(E + 0.5) / (R + 1)`. The phase-aware prior adds four exposure-equivalents at that global rate to the phase-specific counts. With no eligible training exposure for a phase, its estimate equals the global rate. Use this globally pooled formulation as the matched baseline for the new phase adjustment. Compare against the already specified direction-only model separately. All rates use that fold's training originals. The authenticated phase is available to this offline comparator, and the visual conditions use rendered pixels and HUD images.

Report source-average safe–miss rank on mixed originals, Brier and log loss on all qualified originals, phase-specific coverage and the number of held-fold phases with training support. Preserve H64→H160 changes and technical exclusions. Report within-original paired uncertainty after at least eight rank-evaluable sources. At 20 exact H160 sources, evaluate expected restricted survival for the frozen parent direction distribution and the prespecified KL-constrained distribution using observed direction branches. This expectation covers the fixed eight-update intervention with its verified continuation.

## Integration

The future `scripts/diagnose_th07_direction_phases.py` will read a frozen direction cohort and a SHA-bound `phase-source-index.json`. Each index row will bind the original source ID, intervention tick and camera digest, phase proof and timing proof digests, acquisition regime, and optional first-contact evidence. The sidecar layout below keeps outcome verification and the existing analysis reports intact. [Machine-readable design](analysis-design.json) · [Original cohort and history comparison](../th07-direction-image-history/README.md).
