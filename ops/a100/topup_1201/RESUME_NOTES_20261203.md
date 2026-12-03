# Resume notes (12/3 17:3x KST, after the reboot and the GPU 6/7 conflict)
- train_q.sh + baselines/train_queue.txt (84 jobs): restart as is; it resumes every run from its newest checkpoint (training_state.pt), skips runs with a test result, order: interrupted runs, MinInter BC-RNN, DemInf BC-RNN, DP.
- Demo-SCORE coffee base DP: ds_base_resume.sh (resumes from 70k); rollouts 30k done (100), 60k and 100k to do: demoscore_rollouts.sh failed at 60k because port 17013 was in use -> use another port block.
- square MinInter 224: dataset_check failed on no_scene_model_estimate (code question, not fixed).
- hammer MinInter 224: make rerender failed with "nvidia-container-cli: driver rpc error: timed out" (before the reboot); rerun.
- publish lane: start publish_lane_v2.sh (GPU 6/7 only). CP-Gen top-up: TPA done, mug 32/33 chunks, hammer 0/50, then coffee, threading.
