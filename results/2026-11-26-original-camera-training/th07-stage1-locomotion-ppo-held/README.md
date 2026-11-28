# Same-SFT and locomotion PPO on original TH07 Normal

Both arms started from the same learned persistence checkpoint. Updating direction and its timing used 6,990 decisions from six fresh original TRAIN starts. The learner applied 219 accepted optimizer updates, and the final movement KL on recorded behavior states was 0.000229. The policy kept original Focus, Shoot and Bomb logits fixed.

All eight assigned original runs and every native input window verified. In four paired Game Starts, both arms reached **0/4 Stage 2** and **0/4 endings**. PPO's average Stage 1 exposure was 371 native ticks longer, with a paired 95% interval from −686 to +1,428. Both arms lost 12 lives and used 28 Bombs. The death-rate ratio per native tick was 0.926 with interval [0.751, 1.160]. These data leave the survival effect unresolved.

During the opening common to all credits, PPO increased actual moving time from 29.2% to 43.1% against a 60.2% human reference. Median neutral dwell declined from 56 to 32 ticks against 12.5 in that reference. These behavior measurements describe what changed after the small update.

[Independent physical outcome and progression figure](independent/) · [Full first original pair video](https://github.com/Moonbow1969/touhou-training/releases/download/camera-training-2026-11-26/th07-normal-locomotion-ppo-first-original-pair.mp4) · [Accelerator originals](https://github.com/Moonbow1969/touhou-training/releases/download/camera-training-2026-11-26/th07-normal-original-locomotion-ppo-accelerator.zip) · [Endeavor originals](https://github.com/Moonbow1969/touhou-training/releases/download/camera-training-2026-11-26/th07-normal-original-locomotion-ppo-endeavor.zip)
