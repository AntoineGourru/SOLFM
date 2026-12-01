# One-pass Qwen3 + SOL on Jean Zay

Converted from `OnePassInitial_SOL_clean(3).ipynb`. Single H100 GPU, no Jupyter or Colab required. The original notebook is included as a reference.

## 1. Upload and install (login node)

From your local computer, using your existing SSH alias:

```bash
scp onepass_jeanzay_h100_v3.zip jeanzay:~/
ssh jeanzay
cd "$WORK"
unzip ~/onepass_jeanzay_h100_v3.zip
cd onepass_jeanzay
bash setup.sh
```

Setup loads the Jean Zay H100 PyTorch module, creates a virtual environment using the site's PyTorch, installs Python dependencies and downloads the Qwen3 model and WikiText dataset into `assets/`. It does not train on the login node. The GPU job uses those local assets with Hugging Face offline mode. Allow substantial disk space for model, datasets, environment and checkpoints (at least 25 GB recommended). Keep the directory on `$WORK`, not `$HOME`.

The default module is `pytorch-gpu/py3/2.11.0`. If unavailable, check `module avail pytorch-gpu` after `module load arch/h100`, then set `export JZ_TORCH_MODULE=pytorch-gpu/py3/VERSION` before setup and submission. Recreate `.venv` if changing the underlying module/Python. Module availability and package compatibility have not been tested on the cluster.

## 2. H100 configuration

The SLURM script follows the supplied `test.sh`: `-C h100`, one node, one task per node, one GPU, eight CPUs, `--hint=nomultithread`, and the modules `arch/h100` and `pytorch-gpu/py3/2.11.0`. No account, partition, or QoS is hard-coded, so the cluster defaults are used. Email notifications are not enabled automatically.

If your default allocation does not support a requested job, check your permitted accounts and QoS:

```bash
sacctmgr -n show assoc where user=$USER format=Account%40,Partition,QOS%80
```

You can explicitly select an account, partition or QoS by setting `JZ_ACCOUNT`, `JZ_PARTITION` or `JZ_QOS` before submission. The optional `JZ_TIME` variable overrides the requested walltime. Use values permitted by your allocation.

## 3. Smoke test (recommended)

```bash
bash submit.sh --smoke
squeue -u "$USER"
```

Runs both stages on 64 train passages, 16 validation chunks, one Stage 1 epoch and two SOL updates. Output is isolated under `runs/smoke/frozen/`. This verifies the actual model/data loading and GPU execution before spending a large allocation. Requests 20 minutes, matching the supplied example script.

## 4. Full experiment

```bash
bash submit.sh
```

Or submit stages separately, waiting for successful completion of Stage 1 before submitting Stage 2:

```bash
bash submit.sh --stage stage1
# After Stage 1 finishes successfully:
bash submit.sh --stage stage2
```

The default job requests one H100 GPU for up to 20 hours. This is a requested walltime, not a runtime estimate. If the time limit is reached, resubmit the same command: Stage 1 resumes from the most recent completed epoch (optimizer, scaler, model and RNG state). An interrupted epoch is repeated. Stage 2 currently restarts from the Stage 1 best model when rerun; it saves its final checkpoint after all SOL steps. Do not run two jobs targeting the same output directory simultaneously.

The full job requests 20 hours, which may require an explicit QoS or shorter walltime depending on your allocation. For a different walltime, for example `JZ_TIME=10:00:00 bash submit.sh --stage stage1`. You can also set `JZ_QOS` to a permitted QoS. Run from the project directory.

Monitor:

```bash
squeue -u "$USER"
tail -f logs/onepass-sol-JOBID.out
cat logs/onepass-sol-JOBID.err
sacct -j JOBID --format=JobID,State,Elapsed,ExitCode
```

## 5. Settings and outputs

Full defaults match the executable notebook: Qwen3-0.6B-Base, WikiText-103 raw, 50,000 training passages, 128 validation chunks, 100-token horizon, six noise epochs (0.5, 0.6, 0.7, 0.8, 0.8, 0.8), Stage 1 LR 1e-5, SOL 500 steps, batch 16 and LR 1e-6. EPS_STD=1. The SOL projections, objective and real encoder are preserved.

The original batch size of 256 is preserved as the **effective** training batch, split into 64-example microbatches (four microbatches per optimizer update). Gradients are token-weighted over the entire effective batch and clipped once per optimizer update. Validation also uses microbatches. RNG consumption and floating point order can differ from the notebook; results are not promised to be bit-identical. If CUDA OOM occurs, use a smaller microbatch and a new output directory:

```bash
bash submit.sh --microbatch 32 --output-dir "$WORK/SOLFM_runs_mb32"
```

The notebook's executable code freezes **both** embeddings and LM head, but its markdown and restore assertion say the head is trainable. This port preserves executable behavior and fixes the inconsistent assertion. To use the notebook's unfrozen mode:

```bash
bash submit.sh --unfreeze-embeddings
```

Use `python train.py --help` from the activated environment for all flags. `--force-retrain-stage1` deletes existing Stage 1 checkpoints in the selected run and starts over. Changing Stage 1 settings requires a new output directory. Original notebook checkpoints are not directly compatible with the new checkpoint config (microbatch/effective-batch metadata and validation batching changed); no existing weights are bundled.

Results under `runs/full/frozen/` (or `unfrozen/`):

- `stage1_best_10token_frozen_emb.pt`: best Stage 1 model (legacy filename retained although chunk size is 100)
- `stage1_latest.pt`: resumable Stage 1 epoch checkpoint
- `stage1_history.csv`, `stage1_loss.png`: Stage 1 metrics and plot
- `stage2_SOL_priming_frozen_emb.pt`: final SOL model, separate from Stage 1
- `stage2_history.csv`, `stage2_loss.png`: SOL metrics and plot
- `logs/*.out`: validation, reconstruction and generation examples, training progress

Copy results locally, for example:

```bash
# Run on your local computer; replace the remote path with the actual $WORK value.
scp -r jeanzay:/path/to/WORK/onepass_jeanzay/runs/full/frozen ./results
```

## Verification and references

Python syntax and shell syntax checked locally; no Jean Zay GPU execution was available. Run the smoke test before the full experiment. The module name is taken directly from the supplied test script. Package compatibility, GPU execution, default allocation and permitted walltime have not been tested on the cluster. If upgrading an earlier installation built with a different PyTorch module, remove or rename only its `.venv` and rerun setup; keep your assets and runs.

- IDRIS H100 example: https://github.com/idriscnrs/tutorials_jean-zay_picotron
- Jean Zay Slurm documentation: https://jean-zay-doc.readthedocs.io/en/latest/tips/slurm/
- Hugging Face offline setup: https://huggingface.co/docs/transformers/main/installation

## 7. H100 batch sizing and live metrics (v2)

Full Stage 1 defaults to microbatch 64 and effective batch 256. The original smoke test uses microbatch 2 and does not measure full-training VRAM. To test the full batch on a small dataset (at least 256 passages, one epoch), use:

```bash
bash submit.sh --smoke --smoke-full-batch --microbatch 64 --log-every 1 --output-dir "$WORK/SOLFM_runs_mb64"
```

This test uses the full Stage 1 batch settings but only two SOL updates with SOL batch 4. It does not establish full Stage 2 memory consumption. If it succeeds, run full training:

```bash
bash submit.sh --microbatch 64 --output-dir "$WORK/SOLFM_runs_mb64"
```

If it runs out of GPU memory, test microbatch 32 with a separate output directory. Changing microbatch size changes checkpoint configuration, so do not reuse an old output directory with incompatible settings. For old Stage 1 checkpoints created with microbatch 16, explicitly pass `--microbatch 16` and use the original output directory. Use `$WORK` for checkpoints to avoid HOME quota failures. Checkpoint writes report their destination, size and duration.

Stage 1 logs the current CE, mean optimizer-update CE, current batch real-token accuracy (excluding padding and EOS), pre-clipping gradient norm, learning rate, cumulative target tokens/s, allocated and reserved PyTorch VRAM, per-epoch peaks and training-only epoch ETA. Validation prints CE, noisy-input perplexity and real-token accuracy. Stage 2 logs SOL_real, SOL_self, their difference, recent mean loss, gradient norm, steps/s, VRAM and ETA. It does not optimize CE. The SOL batch remains 16 in full training: increasing it changes the empirical SOL objective. Per-step/interval CSV files (`stage1_updates.csv`, `stage2_updates.csv`) are flushed as training progresses; repeated attempts append rows, identifiable by SLURM job ID. Existing epoch/final CSV and plots remain available. Use `--log-every 1` for every update or the default 10 for lower overhead. ETA is an estimate based on observed training speed and excludes later validation/checkpoint overhead. VRAM is PyTorch allocator memory, not total device usage from nvidia-smi.

Update an existing Git checkout by replacing `train.py`, `train.slurm` and `README.md`; no new dependencies or setup are required. Commit and push those files, then pull on Jean Zay. GPU memory at microbatch 64 has not been measured on the cluster, and numerical results can differ with changed microbatch size.

## 8. Configurable chunk size (v3)

Use `--chunk-size N` at submission to change the number of tokens in each chunk (positive integer, default 100). This sets Stage 1 input length and the Stage 2 SOL generation horizon together. Stage 1 stores N+1 positions per example for shifted next-token targets, including padding when needed. The real SOL chunks, quantile weights, and generated samples all follow N. The Stage 1 checkpoint config already records chunk size; the Stage 2 checkpoint now records it explicitly as well. The startup log displays chunk size, padded sequence length and SOL horizon.

Example with 50-token chunks and microbatch 128:

```bash
bash submit.sh --smoke --smoke-full-batch --chunk-size 50 --microbatch 128 --log-every 1 --output-dir "$WORK/SOLFM_runs_mb128"
bash submit.sh --chunk-size 50 --microbatch 128 --output-dir "$WORK/SOLFM_runs_mb128"
```

For chunk sizes other than 100, a `chunk_N` directory is added beneath the output root, before `full`, `smoke`, or `smoke_full_batch`. For example, the full run above saves to `$WORK/SOLFM_runs_mb128/chunk_50/full/frozen/`. The default 100-token paths and Stage 1 checkpoint format remain unchanged. The legacy Stage 1 best checkpoint filename is retained for all chunk sizes. Use the same chunk size, microbatch and output root when resuming or launching Stage 2 separately. Do not run simultaneous jobs with identical output paths.

Longer chunks increase activation and logits memory; SOL quantile-weight storage scales quadratically with chunk size. Smoke-test the requested length and microbatch before running full training. The number of training passages stays fixed, but chunk count, optimizer updates per epoch, and validation token count can change with chunk size. Other hyperparameters and module configuration are unchanged. No new dependencies are needed; update `train.py` and `README.md` in an existing v2 checkout.
