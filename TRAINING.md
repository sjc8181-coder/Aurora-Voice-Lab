# Training

This release trains Seed-VC voice/singing conversion parameters, not Qwen TTS. Create a profile with separate model-training permission, prepare a clean single-speaker dataset, select the matching mode and start in the training panel. ASR text is for inspection; Seed-VC training itself does not consume transcript labels.

Segments are at most eight seconds, quality-gated using a signal heuristic, with exact-byte duplicates removed. At least three segments and twenty accepted seconds are enforced, but several minutes of varied clean speech are preferable. One segment is held out; a held-out loss and automatic best-model selection are not implemented. No fake validation curve is shown.

Default learning rate is 1e-5, batch size one, seed 42. Actual upstream parameters are optimized. `checkpoint.pth` includes model, optimizer, scheduler, RNG, data order/position, step and configuration. `voice-model.pth` is the smaller inference checkpoint. Save writes a temporary file and then replaces the final file. Resume requires the original dataset/mode and a larger target step, restores the saved optimizer/RNG, and retains original seed/rate metadata.

Use `저장 후 중지` for graceful checkpointing. Generic queue cancellation, shutdown, power loss, disk exhaustion or GPU OOM can discard steps since the last save. Interrupted runs may be resumed if a complete checkpoint exists. Voice permission is rechecked before inference and after training. Revocation blocks subsequent use; it does not securely erase existing files.

The acceptance run used exactly ten minutes of locally generated synthetic speech, two training steps, a resumed third step and held-out checkpoint inference. This demonstrates state transitions and parameter execution only. No convergence, MOS gain, overfitting resistance or human-voice similarity improvement was established. Full singing-model training, long-run stability and CPU training were not validated.
