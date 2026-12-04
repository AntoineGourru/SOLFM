# Adapted from OnePassInitial_SOL_clean(3).ipynb; see README for changes.
import argparse
import hashlib
import csv
import math
import shutil
import time
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from datasets import load_from_disk
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

parser = argparse.ArgumentParser(description="One-pass Qwen3 training / SOL priming")
parser.add_argument("--stage", choices=["both", "stage1", "stage2"], default="stage1")
parser.add_argument("--noise-schedule", type=float, nargs="+",
                    default=[0.5, 0.6, 0.7, 0.8, 0.8, 0.8, 0.85, 0.85, 0.9, 0.9, 0.95, 0.95],
                    help="Stage 1 upper noise bound per epoch (or exact level in fixed mode); number of values sets epochs")
parser.add_argument("--noise-mode", choices=["uniform", "fixed"], default="uniform",
                    help="Uniform per-sequence curriculum or fixed noise per epoch")
parser.add_argument("--noise-min", type=float, default=0.2,
                    help="Lower bound of uniform curriculum (default: 0.2)")
parser.add_argument("--val-noise", type=float, default=0.8,
                    help="Fixed validation noise for best checkpoint selection (default: 0.8)")
parser.add_argument("--noise-min-schedule", type=float, nargs="+", default=None,
                    help="Optional per-epoch lower bounds, same length as --noise-schedule")
parser.add_argument("--val-chunks", type=int, default=1024,
                    help="Number of validation chunks from deterministically shuffled validation passages")
parser.add_argument("--val-every", type=int, default=1000,
                    help="Evaluate primary validation noise every N updates within each epoch; 0 disables intermediate validation")
parser.add_argument("--extra-val-noise", type=float, nargs="*", default=[0.9, 0.95],
                    help="Additional validation levels, evaluated only at epoch boundaries; no values disables")
parser.add_argument("--stage1-lr", type=float, default=5e-5)
parser.add_argument("--init-stage1", type=Path, default=None,
                    help="Warm-start a new experiment from an existing Stage 1 best checkpoint (model weights only)")
parser.add_argument("--print-examples", type=int, default=3,
                    help="Number of text examples printed per evaluation (0 disables printing; max 8)")
parser.add_argument("--smoke", action="store_true", help="Small test in a separate output directory")
parser.add_argument("--microbatch", type=int, default=64)
parser.add_argument("--chunk-size", type=int, default=100,
                    help="Token chunk size for Stage 1 and SOL generation horizon (default: 100)")
parser.add_argument("--smoke-full-batch", action="store_true", help="Use full Stage 1 batch settings on a small dataset (requires --smoke)")
parser.add_argument("--log-every", type=int, default=50, help="Log every N Stage 1 optimizer updates and SOL steps")
parser.add_argument("--effective-batch", type=int, default=256)
parser.add_argument("--train-docs", type=int, default=50000)
parser.add_argument("--sol-steps", type=int, default=500)
parser.add_argument("--sol-batch", type=int, default=16)
parser.add_argument("--unfreeze-embeddings", action="store_true")
parser.add_argument("--force-retrain-stage1", action="store_true")
parser.add_argument("--output-dir", type=Path, default=Path("runs"))
parser.add_argument("--assets-dir", type=Path, default=Path("assets"))
args = parser.parse_args()
for option, values in (("--noise-schedule", args.noise_schedule),
                       ("--val-noise", [args.val_noise]),
                       ("--noise-min", [args.noise_min]),
                       ("--noise-min-schedule", args.noise_min_schedule or []),
                       ("--extra-val-noise", args.extra_val_noise)):
    if any(not math.isfinite(x) or not 0 <= x <= 1 for x in values):
        parser.error(f"{option}: all noise levels must be finite and in [0, 1]")
if args.noise_min_schedule is not None and len(args.noise_min_schedule) != len(args.noise_schedule):
    parser.error("--noise-min-schedule must have one value per epoch")
if args.noise_mode == "fixed" and args.noise_min_schedule is not None:
    parser.error("--noise-min-schedule requires uniform mode")
LOWER_SCHEDULE = (args.noise_min_schedule or [args.noise_min] * len(args.noise_schedule)) if args.noise_mode == 'uniform' else args.noise_schedule
if any(lo > hi for lo, hi in zip(LOWER_SCHEDULE, args.noise_schedule)):
    parser.error("Lower noise bounds must not exceed upper bounds")
if args.val_chunks < 1 or args.val_every < 0:
    parser.error("--val-chunks must be positive and --val-every nonnegative")
if not math.isfinite(args.stage1_lr) or args.stage1_lr <= 0:
    parser.error("--stage1-lr must be positive and finite")
if args.init_stage1 is not None and args.stage == 'stage2':
    parser.error("--init-stage1 is for Stage 1 training, not Stage 2")
if args.init_stage1 is not None and args.force_retrain_stage1:
    parser.error("Use a new --output-dir for --init-stage1; do not combine it with --force-retrain-stage1")
EXTRA_VAL_NOISE = tuple(dict.fromkeys(t for t in args.extra_val_noise if t != args.val_noise))
if args.chunk_size < 1:
    parser.error("--chunk-size must be positive")
if not 0 <= args.print_examples <= 8:
    parser.error("--print-examples must be between 0 and 8")
if args.log_every < 1:
    parser.error("--log-every must be positive")
if args.smoke_full_batch and not args.smoke:
    parser.error("--smoke-full-batch requires --smoke")
SEED = 0
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
assert torch.cuda.is_available(), 'Run on a GPU compute node.'
DEVICE = 'cuda'
AMP_DTYPE = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
AMP_SCALER_ENABLED = AMP_DTYPE == torch.float16
GENERATOR_NAME = 'Qwen/Qwen3-0.6B-Base'
DATASET_CONFIG = 'wikitext-103-raw-v1'
MODEL_PATH = args.assets_dir / 'qwen3-0.6b-base'
DATA_PATH = args.assets_dir / 'wikitext-103-raw-v1'
CHUNK_SIZE = args.chunk_size
MAX_LEN = CHUNK_SIZE + 1
HORIZON = CHUNK_SIZE
N_TRAIN_DOCS = (max(256, args.effective_batch) if args.smoke_full_batch else 64) if args.smoke else args.train_docs
N_VALID = 16 if args.smoke else args.val_chunks
BATCH_SIZE = 8 if args.smoke and not args.smoke_full_batch else args.effective_batch
MICROBATCH = 2 if args.smoke and not args.smoke_full_batch else args.microbatch
assert 0 < MICROBATCH <= BATCH_SIZE and BATCH_SIZE % MICROBATCH == 0
S = args.val_noise
NOISE_SCHEDULE = tuple(args.noise_schedule[:1] if args.smoke else args.noise_schedule)
LOWER_SCHEDULE = tuple(LOWER_SCHEDULE[:1] if args.smoke else LOWER_SCHEDULE)
STAGE1_LR = args.stage1_lr
# Preserve the actual notebook code: both the input embeddings and LM head are frozen.
FREEZE_EMBEDDINGS = not args.unfreeze_embeddings
RUN_SUFFIX = '_frozen_emb' if FREEZE_EMBEDDINGS else ''
# Preserve existing 100-token run paths; isolate all other chunk sizes.
OUTPUT_ROOT = args.output_dir if CHUNK_SIZE == 100 else args.output_dir / f'chunk_{CHUNK_SIZE}'
CHECKPOINT_DIR = OUTPUT_ROOT / ('smoke_full_batch' if args.smoke_full_batch else 'smoke' if args.smoke else 'full') / ('frozen' if FREEZE_EMBEDDINGS else 'unfrozen')
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
STAGE1_BEST_PATH = CHECKPOINT_DIR / f'stage1_best_10token{RUN_SUFFIX}.pt'
STAGE1_LATEST_PATH = CHECKPOINT_DIR / 'stage1_latest.pt'
STAGE2_PATH = CHECKPOINT_DIR / f'stage2_SOL_priming{RUN_SUFFIX}.pt'
FORCE_RETRAIN_STAGE1 = args.force_retrain_stage1
RUN_STAGE2 = args.stage in ('both', 'stage2')
if args.init_stage1 is not None and args.init_stage1.resolve() in (STAGE1_BEST_PATH.resolve(), STAGE1_LATEST_PATH.resolve()):
    parser.error('--init-stage1 source and destination must differ')
if not MODEL_PATH.is_dir() or not DATA_PATH.is_dir():
    raise FileNotFoundError('Missing offline assets; run bash setup.sh on a login node first.')
def duration(seconds):
    return time.strftime('%H:%M:%S', time.gmtime(max(0, seconds))) if seconds < 86400 else f'{seconds / 3600:.1f}h'


def gpu_metrics():
    gib = 1024 ** 3
    return {'allocated_gib': torch.cuda.memory_allocated() / gib,
            'reserved_gib': torch.cuda.memory_reserved() / gib,
            'peak_allocated_gib': torch.cuda.max_memory_allocated() / gib,
            'peak_reserved_gib': torch.cuda.max_memory_reserved() / gib}


def append_metrics(name, row):
    path = CHECKPOINT_DIR / name
    new = not path.exists() or path.stat().st_size == 0
    with path.open('a', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        if new:
            writer.writeheader()
        writer.writerow(row)


print('GPU:', torch.cuda.get_device_name(0), '| AMP:', AMP_DTYPE)
print('GPU capacity:', round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2), 'GiB')
print('PyTorch:', torch.__version__, '| CUDA:', torch.version.cuda, '| SLURM job:', os.getenv('SLURM_JOB_ID', 'local'))
print('Chunk size:', CHUNK_SIZE, '| padded sequence length:', MAX_LEN, '| SOL horizon:', HORIZON)
print('Effective batch:', BATCH_SIZE, '| microbatch:', MICROBATCH, '| accumulation:', BATCH_SIZE // MICROBATCH)
print('Output:', CHECKPOINT_DIR.resolve())
print(f'Filesystem free space (not user quota): {shutil.disk_usage(CHECKPOINT_DIR).free / 1024**3:.1f} GiB')
print('Stage selection:', args.stage, '| smoke:', args.smoke, '| log interval:', args.log_every)
print('Code:', Path(__file__).resolve(), '| SHA256:', hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12], flush=True)
print('Stage 1 noise mode:', args.noise_mode, '| schedule:', list(NOISE_SCHEDULE),
      '| lower schedule:', list(LOWER_SCHEDULE))
print('Fixed checkpoint validation noise:', S, '| extra epoch validation:', list(EXTRA_VAL_NOISE),
      '| validation chunks:', N_VALID, '| intermediate interval:', args.val_every)
if args.init_stage1 is not None:
    print('Requested warm-start source:', args.init_stage1.resolve())


tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
assert tokenizer.eos_token_id is not None
if tokenizer.pad_token_id != tokenizer.eos_token_id:
    tokenizer.pad_token = tokenizer.eos_token
PAD_ID = tokenizer.pad_token_id
EOS_ID = tokenizer.eos_token_id
VALID_VOCAB = len(tokenizer)


def make_data(split, n_docs=None, max_windows=None):
    ds = load_from_disk(str(DATA_PATH))[split]
    if split in ('train', 'validation'):
        ds = ds.shuffle(seed=SEED if split == 'train' else SEED + 100)

    sequences, labels = [], []
    docs_seen = 0
    for row in ds:
        text = row['text'].strip()
        if not text or text.startswith('='):
            continue
        ids = tokenizer.encode(text, add_special_tokens=False)
        if not ids:
            continue

        docs_seen += 1
        for start in range(0, len(ids), CHUNK_SIZE):
            chunk = ids[start:start + CHUNK_SIZE]
            next_token = ids[start + CHUNK_SIZE] if start + CHUNK_SIZE < len(ids) else EOS_ID
            example = chunk + [next_token]
            pad = MAX_LEN - len(example)
            sequences.append(example + [PAD_ID] * pad)
            labels.append(example + [-100] * pad)
            if max_windows is not None and len(sequences) >= max_windows:
                break

        if (n_docs is not None and docs_seen >= n_docs) or (max_windows is not None and len(sequences) >= max_windows):
            break

    if n_docs is not None and docs_seen < n_docs:
        raise ValueError(f'Only found {docs_seen} usable documents in {split}; need {n_docs}.')
    if max_windows is not None and len(sequences) < max_windows:
        raise ValueError(f'Only found {len(sequences)} chunks in {split}; need {max_windows}.')

    data = TensorDataset(torch.tensor(sequences, dtype=torch.long),
                         torch.tensor(labels, dtype=torch.long))
    print(f'{split}: {docs_seen:,} passages, {len(data):,} chunks')
    return data


train_data = make_data('train', n_docs=N_TRAIN_DOCS)
valid_data = make_data('validation', max_windows=N_VALID)
train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
valid_loader = DataLoader(valid_data, batch_size=MICROBATCH, shuffle=False)

def prefix_mask(ids):
    return ids.eq(EOS_ID).cumsum(dim=-1) == 0

print('Train chunks:', len(train_data), '| validation chunks:', len(valid_data))

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH, local_files_only=True, dtype=torch.float32, attn_implementation='sdpa'
).to(DEVICE)
model.config.use_cache = False
for parameter in model.parameters():
    parameter.requires_grad_(True)

input_embeddings = model.get_input_embeddings()
output_head = model.get_output_embeddings()
if output_head is None:
    raise RuntimeError('This generator has no LM output head.')

if FREEZE_EMBEDDINGS:
    # Preserve the notebook's independent frozen head and embeddings.
    if input_embeddings.weight.data_ptr() == output_head.weight.data_ptr():
        import copy
        model.set_output_embeddings(copy.deepcopy(output_head))
        model.config.tie_word_embeddings = False

    model.get_input_embeddings().requires_grad_(False)
    model.get_output_embeddings().requires_grad_(False)
    assert not model.get_input_embeddings().weight.requires_grad
    assert not model.get_output_embeddings().weight.requires_grad
    assert (model.get_input_embeddings().weight.data_ptr()
            != model.get_output_embeddings().weight.data_ptr())

TRAINABLE_PARAMETERS = [p for p in model.parameters() if p.requires_grad]
assert TRAINABLE_PARAMETERS, 'No trainable model parameters.'

print('Input embedding trainable:', model.get_input_embeddings().weight.requires_grad)
print('LM head trainable:', model.get_output_embeddings().weight.requires_grad)
print('Input and output weights tied:',
      model.get_input_embeddings().weight.data_ptr()
      == model.get_output_embeddings().weight.data_ptr())
print('Trainable parameters:', sum(p.numel() for p in TRAINABLE_PARAMETERS))

# Match the scalar standard deviation of the pretrained input embedding table.
# Keep this scale fixed for noisy CE, one-pass generation, and SOL, even if
# embeddings are unfrozen. This is a zero-mean isotropic Gaussian, not a fit
# to the full empirical embedding distribution.
EPS_STD = model.get_input_embeddings().weight.detach().float().std().item()
if not math.isfinite(EPS_STD) or EPS_STD <= 0:
    raise ValueError(f'Invalid pretrained embedding standard deviation: {EPS_STD}')


def sample_gaussian(shape, *, device, dtype):
    """Shared, fixed pretrained embedding-scale Gaussian for both stages."""
    return torch.randn(shape, device=device, dtype=dtype) * EPS_STD


def sample_noise_levels(batch_size, upper, lower, mode):
    """One independent scalar t per sequence, shared across its token positions."""
    if mode == 'fixed':
        return torch.full((batch_size,), upper, dtype=torch.float32)
    return lower + (upper - lower) * torch.rand(batch_size, dtype=torch.float32)


def corrupt_embeddings(inputs, noise_level):
    t = torch.as_tensor(noise_level, device=inputs.device, dtype=inputs.dtype)
    if t.ndim == 1:
        if t.numel() != inputs.shape[0]:
            raise ValueError('Expected one noise level per sequence.')
        t = t[:, None, None]
    elif t.ndim != 0:
        raise ValueError('Expected a scalar or a vector of noise levels.')
    eps = sample_gaussian(inputs.shape, device=inputs.device, dtype=inputs.dtype)
    return (1.0 - t) * inputs + t * eps


def gaussian_input_logits(batch_size):
    table = model.get_input_embeddings().weight
    noise = sample_gaussian((batch_size, HORIZON, table.shape[1]),
                            device=table.device, dtype=table.dtype)
    return model(inputs_embeds=noise, use_cache=False).logits[..., :VALID_VOCAB]


def predict_noisy(ids, noise_level=S):
    inputs = model.get_input_embeddings()(ids[:, :-1])
    noisy = corrupt_embeddings(inputs, noise_level)
    return model(inputs_embeds=noisy, use_cache=False).logits


@torch.no_grad()
def eval_stage1(noise_level=S, seed=123):
    model.eval()
    loss_sum = target_count = correct = real_count = 0
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(seed)
        for ids, labels in valid_loader:
            ids, labels = ids.to(DEVICE), labels.to(DEVICE)
            with torch.autocast('cuda', dtype=AMP_DTYPE):
                logits = predict_noisy(ids, noise_level=noise_level)
            target = labels[:, 1:]
            loss_sum += F.cross_entropy(
                logits.flatten(0, 1).float(), target.flatten(),
                ignore_index=-100, reduction='sum'
            ).item()
            target_count += (target != -100).sum().item()
            real = (target != -100) & (target != EOS_ID)
            correct += ((logits.argmax(-1) == target) & real).sum().item()
            real_count += real.sum().item()
            del logits
    return loss_sum / max(target_count, 1), correct / max(real_count, 1)


def report_validation(epoch, update, *, epoch_end=False):
    """Deterministic validation; intermediate checks do not select checkpoints."""
    levels = (S, *EXTRA_VAL_NOISE) if epoch_end else (S,)
    results = {}
    fields = []
    for t in levels:
        ce, acc = eval_stage1(noise_level=t)
        results[t] = (ce, acc)
        fields.append(f't={t:g}: CE={ce:.4f}, acc={acc:.2%}')
        append_metrics('stage1_validation.csv', {
            'epoch': epoch, 'update': update, 'global_update': (epoch - 1) * len(train_loader) + update if epoch else 0,
            'kind': 'initial' if epoch == 0 else 'epoch' if epoch_end else 'intermediate',
            'noise_level': t, 'val_ce': ce, 'val_real_token_accuracy': acc,
        })
    print(f'[validation] epoch={epoch} | update={update}/{len(train_loader)} | ' + ' | '.join(fields), flush=True)
    return results


@torch.no_grad()
def one_pass_samples(n=8, seed=777):
    model.eval()
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(seed)
        with torch.autocast('cuda', dtype=AMP_DTYPE):
            return gaussian_input_logits(n).argmax(-1).cpu()


print('Generator parameters:', sum(p.numel() for p in model.parameters()))
print(f'Gaussian embedding noise std (EPS_STD): {EPS_STD:.9g} | source: pretrained input embeddings | shared by CE and SOL', flush=True)


def _checkpoint_config():
    config = {
        'generator_name': GENERATOR_NAME,
        'dataset_config': DATASET_CONFIG,
        'chunk_size': CHUNK_SIZE,
        'vocab_size': VALID_VOCAB,
        'n_train_docs': N_TRAIN_DOCS,
        'n_valid': N_VALID,
        'validation_noise': S,
        'noise_schedule': tuple(NOISE_SCHEDULE),
        'noise_mode': args.noise_mode,
        'noise_min': args.noise_min if args.noise_mode == 'uniform' else None,
        'noise_min_schedule': LOWER_SCHEDULE,
        'validation_order': 'shuffled_passages_seed_100',
        'extra_val_noise': EXTRA_VAL_NOISE,
        'noise_scale': 'pretrained_embedding_std',
        'eps_std': float(EPS_STD),
        'effective_batch': BATCH_SIZE,
        'microbatch': MICROBATCH,
        'stage1_lr': STAGE1_LR,
        'seed': SEED,
    }
    if FREEZE_EMBEDDINGS:
        config['freeze_embeddings'] = True
    return config


def save_stage1(epoch, val_loss, val_acc, history, initial_metrics):
    payload = {
        'version': 1,
        'stage': 'stage1',
        'model': {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()},
        'epoch': int(epoch),
        'val_loss': float(val_loss),
        'val_acc': float(val_acc),
        'eps_std': float(EPS_STD),
        'config': _checkpoint_config(),
        'history': list(history),
        'initial_metrics': dict(initial_metrics),
    }
    atomic_save(payload, STAGE1_BEST_PATH)
    print(f'SAVED best Stage 1: epoch {epoch}, val_loss {val_loss:.4f}, '
          f'acc {val_acc:.2%} -> {STAGE1_BEST_PATH.resolve()}')


def restore_stage1(*, verbose=True):
    if not STAGE1_BEST_PATH.is_file():
        raise FileNotFoundError(
            f'Missing Stage 1 checkpoint: {STAGE1_BEST_PATH.resolve()}\n'
            'Run the Stage 1 training cell, or change CHECKPOINT_DIR to the saved file location.'
        )

    checkpoint = torch.load(STAGE1_BEST_PATH, map_location='cpu', weights_only=True)
    if checkpoint.get('stage') != 'stage1' or checkpoint.get('version') != 1:
        raise ValueError('Unrecognized Stage 1 checkpoint format. Use a checkpoint saved by this notebook.')
    if checkpoint.get('config') != _checkpoint_config():
        raise ValueError('Checkpoint configuration differs (model, data, batch, noise schedule or scale). Use a new --output-dir for a new experiment.')

    model.load_state_dict(checkpoint['model'], strict=True)
    # Loading weights never changes requires_grad, but verify the invariant.
    if FREEZE_EMBEDDINGS:
        assert not model.get_input_embeddings().weight.requires_grad
        assert not model.get_output_embeddings().weight.requires_grad
        assert (model.get_input_embeddings().weight.data_ptr()
                != model.get_output_embeddings().weight.data_ptr())
    if not math.isclose(float(checkpoint['eps_std']), EPS_STD, rel_tol=1e-6):
        raise ValueError('Checkpoint noise scale differs from the pretrained embedding scale.')
    model.eval()
    if verbose:
        print(f"RESTORED Stage 1: epoch {checkpoint['epoch']} | "
              f"saved val_loss {checkpoint['val_loss']:.4f} | "
              f"saved acc {checkpoint['val_acc']:.2%}")
    return checkpoint


# Stage 1: resume from the last completed epoch or restore the final best weights.
def atomic_save(payload, path):
    temp = path.with_suffix(path.suffix + '.tmp')
    started = time.monotonic()
    print(f'[checkpoint] Saving {path.resolve()} ...', flush=True)
    try:
        torch.save(payload, temp)
        os.replace(temp, path)
        print(f'[checkpoint] Saved {path.stat().st_size / 1024**3:.2f} GiB in {duration(time.monotonic() - started)}', flush=True)
    except Exception:
        print(f'[checkpoint] Write failed at {path.resolve()}; check quota, free space and filesystem permissions.', flush=True)
        raise
    finally:
        temp.unlink(missing_ok=True)


def save_history(rows, name):
    pd.DataFrame(rows).to_csv(CHECKPOINT_DIR / name, index=False)


if args.stage == 'stage2':
    checkpoint = restore_stage1()
    stage1_history = checkpoint['history']
    initial_metrics = checkpoint['initial_metrics']
    if STAGE1_LATEST_PATH.exists():
        latest = torch.load(STAGE1_LATEST_PATH, map_location='cpu', weights_only=True)
        if latest['epoch'] < len(NOISE_SCHEDULE):
            raise RuntimeError('Stage 1 has not completed; resume it before Stage 2.')
        stage1_history = latest['history']
        del latest
else:
    print(f'\n=== STAGE 1: noisy next-token CE | {len(NOISE_SCHEDULE)} epochs | {len(train_loader)} updates/epoch | lr={STAGE1_LR:g} ===')
    if FORCE_RETRAIN_STAGE1:
        STAGE1_LATEST_PATH.unlink(missing_ok=True)
        STAGE1_BEST_PATH.unlink(missing_ok=True)
    optimizer = torch.optim.AdamW(TRAINABLE_PARAMETERS, lr=STAGE1_LR, weight_decay=0.05)
    scaler = torch.amp.GradScaler('cuda', enabled=AMP_SCALER_ENABLED)
    start_epoch = 1
    if STAGE1_LATEST_PATH.exists():
        last = torch.load(STAGE1_LATEST_PATH, map_location='cpu', weights_only=True)
        if last['config'] != _checkpoint_config():
            raise ValueError('Resume configuration differs. Use a new --output-dir.')
        model.load_state_dict(last['model'], strict=True)
        optimizer.load_state_dict(last['optimizer'])
        scaler.load_state_dict(last['scaler'])
        stage1_history = last['history']
        initial_metrics = last['initial_metrics']
        if args.init_stage1 is not None and initial_metrics.get('init_stage1') != str(args.init_stage1.resolve()):
            raise ValueError('Resume warm-start source differs; use a new --output-dir')
        best_val_loss = last['best_val_loss']
        start_epoch = last['epoch'] + 1
        torch.set_rng_state(last['rng_cpu'])
        torch.cuda.set_rng_state(last['rng_cuda'])
        del last
        print('Resuming at epoch', start_epoch)
    elif STAGE1_BEST_PATH.exists():
        if args.init_stage1 is not None:
            raise ValueError('Destination contains a best-only checkpoint; use a new --output-dir')
        checkpoint = restore_stage1()
        stage1_history = checkpoint['history']
        initial_metrics = checkpoint['initial_metrics']
        best_val_loss = checkpoint['val_loss']
        start_epoch = len(NOISE_SCHEDULE) + 1
        print('Best-only checkpoint found; treating it as completed. Use --force-retrain-stage1 to restart.')
    else:
        source_epoch = None
        if args.init_stage1 is not None:
            source = torch.load(args.init_stage1, map_location='cpu', weights_only=True)
            if source.get('stage') != 'stage1' or source.get('version') != 1:
                raise ValueError('--init-stage1 expects a Stage 1 best checkpoint, not a Stage 2 or latest checkpoint')
            old = source['config']
            new = _checkpoint_config()
            for key in ('generator_name', 'chunk_size', 'vocab_size', 'noise_scale'):
                if old.get(key) != new.get(key):
                    raise ValueError(f'Warm-start checkpoint differs in {key}')
            if old.get('freeze_embeddings', False) != FREEZE_EMBEDDINGS:
                raise ValueError('Warm-start checkpoint differs in freeze_embeddings')
            if not math.isclose(float(source['eps_std']), EPS_STD, rel_tol=1e-6):
                raise ValueError('Warm-start noise scale differs from pretrained embedding scale')
            model.load_state_dict(source['model'], strict=True)
            source_epoch = int(source['epoch'])
            del source
            print(f'Warm-started from Stage 1 epoch {source_epoch}; new optimizer and validation history', flush=True)
        initial_loss, initial_acc = report_validation(0, 0, epoch_end=True)[S]
        initial_metrics = {'val_loss': float(initial_loss), 'val_acc': float(initial_acc),
                           'init_stage1': str(args.init_stage1.resolve()) if args.init_stage1 is not None else None,
                           'source_epoch': source_epoch}
        print(f'Initial {"warm-start" if source_epoch is not None else "pretrained"} at noise={S}: CE {initial_loss:.4f}, acc {initial_acc:.2%}')
        stage1_history = []
        best_val_loss = float('inf')

    for epoch in range(start_epoch, len(NOISE_SCHEDULE) + 1):
        noise = NOISE_SCHEDULE[epoch - 1]
        model.train()
        train_total = 0.0
        epoch_noise_sum = 0.0
        epoch_sequence_count = 0
        epoch_start = time.monotonic()
        total_tokens = 0
        torch.cuda.reset_peak_memory_stats()
        lower = LOWER_SCHEDULE[epoch - 1]
        print(f'[stage1] Starting epoch {epoch}/{len(NOISE_SCHEDULE)} | t=[{lower:.3g}, {noise:.3g}]')
        for batch_idx, (batch_ids, batch_labels) in enumerate(train_loader, 1):
            optimizer.zero_grad(set_to_none=True)
            # Exact token-weighted CE across microbatches; one optimizer step per effective batch.
            n_tokens = (batch_labels[:, 1:] != -100).sum().item()
            batch_loss = 0.0
            log_step = batch_idx == 1 or batch_idx % args.log_every == 0 or batch_idx == len(train_loader)
            batch_correct = batch_real = 0
            levels = sample_noise_levels(len(batch_ids), noise, lower, args.noise_mode)
            batch_noise_mean = levels.mean().item()
            epoch_noise_sum += levels.sum().item()
            epoch_sequence_count += len(levels)
            for ids, labels, micro_levels in zip(batch_ids.split(MICROBATCH), batch_labels.split(MICROBATCH), levels.split(MICROBATCH)):
                ids, labels = ids.to(DEVICE), labels.to(DEVICE)
                with torch.autocast('cuda', dtype=AMP_DTYPE):
                    logits = predict_noisy(ids, noise_level=micro_levels)
                    loss = F.cross_entropy(logits.flatten(0, 1).float(), labels[:, 1:].flatten(),
                                           ignore_index=-100, reduction='sum') / max(n_tokens, 1)
                scaler.scale(loss).backward()
                batch_loss += loss.detach().item()
                if log_step:
                    with torch.no_grad():
                        target = labels[:, 1:]
                        real = (target != -100) & (target != EOS_ID)
                        batch_correct += ((logits.detach().argmax(-1) == target) & real).sum().item()
                        batch_real += real.sum().item()
                del logits, loss
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(TRAINABLE_PARAMETERS, 0.5)
            scaler.step(optimizer)
            scaler.update()
            train_total += batch_loss
            total_tokens += n_tokens
            if log_step:
                torch.cuda.synchronize()
                elapsed = time.monotonic() - epoch_start
                rate = total_tokens / max(elapsed, 1e-6)
                eta = elapsed / batch_idx * (len(train_loader) - batch_idx)
                gpu = gpu_metrics()
                acc = batch_correct / max(batch_real, 1)
                grad = grad_norm.item()
                row = {'job_id': os.getenv('SLURM_JOB_ID', 'local'), 'epoch': epoch,
                       'update': batch_idx, 'noise': batch_noise_mean, 'noise_min': lower, 'noise_max': noise, 'ce': batch_loss,
                       'mean_update_ce': train_total / batch_idx, 'batch_real_token_accuracy': acc,
                       'grad_norm_before_clip': grad, 'lr': optimizer.param_groups[0]['lr'],
                       'target_tokens_per_second': rate, 'elapsed_s': elapsed, **gpu}
                append_metrics('stage1_updates.csv', row)
                print(f'[stage1] {epoch}/{len(NOISE_SCHEDULE)} | {batch_idx}/{len(train_loader)} '
                      f'| mean t={batch_noise_mean:.3f} | CE={batch_loss:.4f} | mean CE={train_total / batch_idx:.4f} '
                      f'| acc={acc:.2%} | {rate:,.0f} tok/s | peak VRAM={gpu["peak_reserved_gib"]:.1f} GiB '
                      f'| ETA={duration(eta)}', flush=True)
            if args.val_every and batch_idx % args.val_every == 0 and batch_idx < len(train_loader):
                optimizer.zero_grad(set_to_none=True)
                report_validation(epoch, batch_idx)
                model.train()
        print(f'[stage1] Epoch training done in {duration(time.monotonic() - epoch_start)}; validating at noise={S:.3g} ...')
        optimizer.zero_grad(set_to_none=True)
        validation_results = report_validation(epoch, len(train_loader), epoch_end=True)
        val_loss, val_acc = validation_results[S]
        row = {'epoch': epoch, 'noise_level': epoch_noise_sum / max(epoch_sequence_count, 1),
               'noise_min': lower, 'noise_max': noise, 'train_loss': train_total / len(train_loader),
               'val_loss': val_loss, 'val_acc': val_acc}
        for t in EXTRA_VAL_NOISE:
            ce, accuracy = validation_results[t]
            row[f'val_loss_t{t:g}'] = ce
            row[f'val_acc_t{t:g}'] = accuracy
        stage1_history.append(row)
        row.update({'val_perplexity': math.exp(min(val_loss, 700)), 'elapsed_s': time.monotonic() - epoch_start, **gpu_metrics()})
        print(f'[stage1] Epoch {epoch}/{len(NOISE_SCHEDULE)} complete | train CE={row["train_loss"]:.4f} '
              f'| val CE={val_loss:.4f} (s={S:.3g}) | val acc={val_acc:.2%} '
              f'| peak VRAM={row["peak_reserved_gib"]:.1f} GiB | elapsed={duration(row["elapsed_s"])}', flush=True)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_stage1(epoch, val_loss, val_acc, stage1_history, initial_metrics)
        atomic_save({'config': _checkpoint_config(), 'epoch': epoch, 'model': model.state_dict(),
                     'optimizer': optimizer.state_dict(), 'scaler': scaler.state_dict(),
                     'history': stage1_history, 'initial_metrics': initial_metrics,
                     'best_val_loss': best_val_loss, 'rng_cpu': torch.get_rng_state(),
                     'rng_cuda': torch.cuda.get_rng_state()}, STAGE1_LATEST_PATH)
        save_history(stage1_history, 'stage1_history.csv')
    del optimizer, scaler
    model.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    checkpoint = restore_stage1()

# Independent disk-loaded validation. This must reproduce the saved accuracy.
check_loss, check_acc = eval_stage1(noise_level=S, seed=123)
print(f'CHECKPOINT VALIDATION: CE {check_loss:.4f} | real-token accuracy {check_acc:.2%}')
if abs(check_acc - checkpoint['val_acc']) > 0.005 or abs(check_loss - checkpoint['val_loss']) > 0.05:
    raise RuntimeError('Restored Stage 1 metrics differ from saved metrics. Check environment/data/model.')

if stage1_history:
    history_df = pd.DataFrame(stage1_history)
    history_df.plot(x='epoch', y=['train_loss', 'val_loss'] + [f'val_loss_t{t:g}' for t in EXTRA_VAL_NOISE if f'val_loss_t{t:g}' in history_df], marker='o', figsize=(8, 4))
    plt.ylabel('Next-token cross-entropy')
    plt.tight_layout()
    plt.savefig(CHECKPOINT_DIR / 'stage1_loss.png', dpi=150)
    plt.close()
    save_history(stage1_history, 'stage1_history.csv')


restore_stage1(verbose=False)  # Safe even after running Stage 2: always restores the disk checkpoint.
model.eval()

N_EXAMPLES = 8
correct = total = 0
examples = []

with torch.no_grad():
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(123)
        for ids, labels in valid_loader:
            ids, labels = ids.to(DEVICE), labels.to(DEVICE)
            with torch.autocast('cuda', dtype=AMP_DTYPE):
                pred = predict_noisy(ids, noise_level=S).argmax(-1)

            target = labels[:, 1:]
            mask = (target != -100) & (target != EOS_ID)
            correct += ((pred == target) & mask).sum().item()
            total += mask.sum().item()

            for j in range(len(ids)):
                if mask[j].sum().item() >= min(8, CHUNK_SIZE):
                    examples.append((ids[j, 0].item(), target[j][mask[j]].cpu(), pred[j][mask[j]].cpu()))

acc = correct / max(total, 1)
print(f'Global Stage 1 validation accuracy at noise {S}: {acc:.2%} ({correct}/{total} tokens)')
if abs(acc - checkpoint['val_acc']) > 0.005:
    raise RuntimeError('Reconstruction and checkpoint validation accuracy disagree.')

reconstruction_lines = []
for i, (first_token, target, prediction) in enumerate(examples[:N_EXAMPLES], start=1):
    original = [first_token] + target.tolist()
    reconstructed = [first_token] + prediction.tolist()
    example_acc = (target == prediction).float().mean().item()
    text = (f'EXAMPLE {i} | next-token accuracy: {example_acc:.1%}\n'
            f'Original:      {tokenizer.decode(original, skip_special_tokens=True)}\n'
            f'Reconstructed: {tokenizer.decode(reconstructed, skip_special_tokens=True)}')
    reconstruction_lines.append(text)
    if i <= args.print_examples:
        print('\n' + text)
(CHECKPOINT_DIR / 'stage1_reconstructions.txt').write_text('\n\n'.join(reconstruction_lines) + '\n', encoding='utf-8')

restore_stage1(verbose=False)
stage1_samples = one_pass_samples(n=8, seed=777)
stage1_sample_lines = []
for i, ids in enumerate(stage1_samples, 1):
    text = f'{i:02d}: {tokenizer.decode(ids.tolist(), skip_special_tokens=True)}'
    stage1_sample_lines.append(text)
    if i <= args.print_examples:
        print(text)
(CHECKPOINT_DIR / 'stage1_samples.txt').write_text('\n'.join(stage1_sample_lines) + '\n', encoding='utf-8')

# Stage 2 settings
SOL_STEPS = 2 if args.smoke else args.sol_steps
SOL_BATCH = 4 if args.smoke else args.sol_batch
SOL_LR = 1e-6
SOL_PRINT_EVERY = args.log_every
SOL_L_XI = 128          # First-level random directions
SOL_L_G = 64            # Second-level GP draws
SOL_M = 64              # Quantile bins
SOL_GP_LENGTH = 0.1


def quantile_weights(max_tokens, bins, device):
    """Exact average of n-token empirical quantiles over each of M bins.

    Returns weights[n, m, t], including n < max_tokens. Each bin
    has weights summing to one over the n valid sorted tokens.
    """
    weights = torch.zeros(max_tokens + 1, bins, max_tokens, device=device)
    bin_edges = torch.arange(bins + 1, device=device) / bins
    for n in range(1, max_tokens + 1):
        token_edges = torch.arange(n + 1, device=device) / n
        left = torch.maximum(bin_edges[:-1, None], token_edges[None, :-1])
        right = torch.minimum(bin_edges[1:, None], token_edges[None, 1:])
        weights[n, :, :n] = (right - left).clamp_min(0) * bins
    return weights


def sample_sol_slices(dim, gp_cholesky):
    """One shared set of random directions and GP functions per update."""
    xi = F.normalize(torch.randn(SOL_L_XI, dim, device=DEVICE), dim=-1)
    g = torch.randn(SOL_L_G, SOL_M, device=DEVICE) @ gp_cholesky.T
    return xi, g


def sol_project(hidden, lengths, xi, g, weights):
    """Map a batch of token clouds to sorted double-sliced scalars.

    hidden: [B, T, d]; lengths: [B] with 1 <= lengths <= T.
    output: [B, L_XI, L_G] sorted along the batch dimension.
    """
    B, T, _ = hidden.shape
    valid = torch.arange(T, device=hidden.device)[None, :] < lengths[:, None]

    # Padded positions sort last and receive no quantile weight.
    projected = (hidden.float() @ xi.T).transpose(1, 2)  # [B, L_XI, T]
    projected = projected.masked_fill(~valid[:, None, :], float('inf'))
    projected = projected.sort(dim=-1).values
    projected = projected.masked_fill(~valid[:, None, :], 0.0)

    # Exact bin-averaged empirical quantile functions [B, L_XI, M].
    q = torch.einsum('blt,bmt->blm', projected, weights[lengths])
    # Approximate L2 inner products with GP functions [B, L_XI, L_G].
    z = q @ (g.T / SOL_M)
    return z.sort(dim=0).values


def sol_distance(sorted_a, sorted_b, dim):
    """sqrt(d * mean 1D-W2^2). Batches must have the same size."""
    assert sorted_a.shape == sorted_b.shape
    mean_sq = (sorted_a - sorted_b).square().mean()
    return (dim * mean_sq + 1e-12).sqrt()  # tiny stabilizer for gradients


if RUN_STAGE2:
    import gc

    restore_stage1(verbose=False)
    before_stage2 = one_pass_samples(n=8, seed=777)

    # Independent seed makes Stage 2 consistent across separate and combined submissions.
    torch.manual_seed(SEED + 1)

    # Keep the pretrained backbone fixed for real text features.
    real_encoder = AutoModel.from_pretrained(
        MODEL_PATH, local_files_only=True, dtype=AMP_DTYPE, attn_implementation='sdpa'
    ).to(DEVICE).eval()
    real_encoder.requires_grad_(False)

    dim = model.config.hidden_size
    assert real_encoder.config.hidden_size == dim
    real_pool = train_data.tensors[0][:, :HORIZON].contiguous()
    assert len(real_pool) >= SOL_BATCH

    weights = quantile_weights(HORIZON, SOL_M, DEVICE)
    grid = (torch.arange(SOL_M, device=DEVICE, dtype=torch.float64) + 0.5) / SOL_M
    cov = torch.exp(-0.5 * ((grid[:, None] - grid[None, :]) / SOL_GP_LENGTH).square())
    chol = torch.linalg.cholesky(
        cov + 1e-6 * torch.eye(SOL_M, device=DEVICE, dtype=torch.float64)
    ).float()

    def generated_hidden(batch_size):
        """Trainable contextual states from Gaussian input embeddings."""
        table = model.get_input_embeddings().weight
        noise = sample_gaussian((batch_size, HORIZON, table.shape[-1]),
                                device=table.device, dtype=table.dtype)
        with torch.autocast('cuda', dtype=AMP_DTYPE):
            hidden = model.model(inputs_embeds=noise, use_cache=False).last_hidden_state
        return hidden.float()

    @torch.no_grad()
    def real_hidden(ids, mask):
        """Frozen contextual states from real tokens (same base architecture)."""
        with torch.autocast('cuda', dtype=AMP_DTYPE):
            hidden = real_encoder(input_ids=ids, attention_mask=mask,
                                  use_cache=False).last_hidden_state
        return hidden.float()

    # Train the backbone only. Tied input/LM-head weights may change if unfrozen.
    backbone_params = [p for p in model.model.parameters() if p.requires_grad]
    assert backbone_params, 'No trainable backbone parameters.'
    optimizer = torch.optim.AdamW(backbone_params, lr=SOL_LR, weight_decay=0.01)
    scaler = torch.amp.GradScaler('cuda', enabled=AMP_SCALER_ENABLED)
    sol_history = []
    print(f'\n=== STAGE 2: SOL feature priming | {SOL_STEPS} steps | batch={SOL_BATCH} | lr={SOL_LR:g} ===')
    print(f'[stage2] directions={SOL_L_XI} | GP draws={SOL_L_G} | quantile bins={SOL_M} | GP length={SOL_GP_LENGTH}')
    torch.cuda.reset_peak_memory_stats()
    sol_start = time.monotonic()

    for step in range(1, SOL_STEPS + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        generated = generated_hidden(SOL_BATCH)

        with torch.no_grad():
            reference = generated_hidden(SOL_BATCH)  # independent Gaussian noise
            real_ids = real_pool[torch.randint(len(real_pool), (SOL_BATCH,))].to(DEVICE)
            real_mask = prefix_mask(real_ids)
            real_lengths = real_mask.sum(dim=1)
            assert (real_lengths > 0).all(), 'Empty real text sequence.'
            real = real_hidden(real_ids, real_mask.long())

        xi, g = sample_sol_slices(dim, chol)
        full_lengths = torch.full((SOL_BATCH,), HORIZON, device=DEVICE, dtype=torch.long)
        a = sol_project(generated, full_lengths, xi, g, weights)
        with torch.no_grad():
            b = sol_project(real, real_lengths, xi, g, weights)
            a_ref = sol_project(reference, full_lengths, xi, g, weights)

        d_real = sol_distance(a, b, dim)
        d_self = sol_distance(a, a_ref, dim)
        loss = d_real - d_self
        if not torch.isfinite(loss).item():
            raise FloatingPointError(f'Non-finite SOL priming loss at step {step}')

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(backbone_params, 1.0)
        scaler.step(optimizer)
        scaler.update()

        row = {'step': step, 'loss': loss.item(), 'SOL_real': d_real.item(),
               'SOL_self': d_self.item(), 'grad_norm_before_clip': grad_norm.item(),
               'lr': optimizer.param_groups[0]['lr'], 'elapsed_s': time.monotonic() - sol_start,
               **gpu_metrics()}
        sol_history.append(row)
        append_metrics('stage2_updates.csv', {'job_id': os.getenv('SLURM_JOB_ID', 'local'), **row})
        if step == 1 or step % SOL_PRINT_EVERY == 0 or step == SOL_STEPS:
            torch.cuda.synchronize()
            elapsed = time.monotonic() - sol_start
            rate = step / max(elapsed, 1e-6)
            print(f'[stage2] {step:04d}/{SOL_STEPS} | real={row["SOL_real"]:.5f} '
                  f'| self={row["SOL_self"]:.5f} | loss={row["loss"]:+.5f} '
                  f'| {rate:.2f} steps/s | peak VRAM={row["peak_reserved_gib"]:.1f} GiB '
                  f'| ETA={duration((SOL_STEPS - step) / max(rate, 1e-6))}', flush=True)

    model.eval()
    payload = {
        'version': 1,
        'stage': 'stage2_SOL_feature_priming',
        'model': {k: v.detach().cpu() for k, v in model.state_dict().items()},
        'history': sol_history,
        'stage1_source': str(STAGE1_BEST_PATH.resolve()),
        'eps_std': float(EPS_STD),
        'freeze_embeddings': bool(FREEZE_EMBEDDINGS),
        'steps': SOL_STEPS,
        'chunk_size': CHUNK_SIZE,
        'horizon': HORIZON,
        'config': _checkpoint_config(),
        'sol_config': {'L_XI': SOL_L_XI, 'L_G': SOL_L_G,
                       'M': SOL_M, 'gp_length': SOL_GP_LENGTH},
    }
    atomic_save(payload, STAGE2_PATH)
    print('Saved SOL Stage 2:', STAGE2_PATH.resolve())

    history_df = pd.DataFrame(sol_history).set_index('step')
    history_df[['SOL_real', 'SOL_self', 'loss']].plot(figsize=(8, 4))
    plt.ylabel('Distance / priming objective')
    plt.tight_layout()
    plt.savefig(CHECKPOINT_DIR / 'stage2_loss.png', dpi=150)
    plt.close()
    save_history(sol_history, 'stage2_history.csv')

    after_stage2 = one_pass_samples(n=8, seed=777)
    comparison_lines = []
    for i, (before, after) in enumerate(zip(before_stage2, after_stage2), start=1):
        text = (f'Example {i}\n'
                f'Stage 1: {tokenizer.decode(before.tolist(), skip_special_tokens=True)}\n'
                f'Stage 2: {tokenizer.decode(after.tolist(), skip_special_tokens=True)}')
        comparison_lines.append(text)
        if i <= args.print_examples:
            print('\n' + text)
    (CHECKPOINT_DIR / 'stage2_comparison.txt').write_text('\n\n'.join(comparison_lines) + '\n', encoding='utf-8')

    del optimizer, scaler, real_encoder
    gc.collect()
    torch.cuda.empty_cache()
else:
    print('SOL Stage 2 skipped (RUN_STAGE2=False).')

print(f'=== RUN COMPLETE | results: {CHECKPOINT_DIR.resolve()} ===', flush=True)

