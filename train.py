# Adapted from OnePassInitial_SOL_clean(3).ipynb; see README for changes.
import argparse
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
parser.add_argument("--stage", choices=["both", "stage1", "stage2"], default="both")
parser.add_argument("--smoke", action="store_true", help="Small test in a separate output directory")
parser.add_argument("--microbatch", type=int, default=16)
parser.add_argument("--effective-batch", type=int, default=256)
parser.add_argument("--train-docs", type=int, default=50000)
parser.add_argument("--sol-steps", type=int, default=500)
parser.add_argument("--sol-batch", type=int, default=16)
parser.add_argument("--unfreeze-embeddings", action="store_true")
parser.add_argument("--force-retrain-stage1", action="store_true")
parser.add_argument("--output-dir", type=Path, default=Path("runs"))
parser.add_argument("--assets-dir", type=Path, default=Path("assets"))
args = parser.parse_args()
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
CHUNK_SIZE = 100
MAX_LEN = CHUNK_SIZE + 1
HORIZON = CHUNK_SIZE
N_TRAIN_DOCS = 64 if args.smoke else args.train_docs
N_VALID = 16 if args.smoke else 128
BATCH_SIZE = 8 if args.smoke else args.effective_batch
MICROBATCH = 2 if args.smoke else args.microbatch
assert 0 < MICROBATCH <= BATCH_SIZE and BATCH_SIZE % MICROBATCH == 0
S = 0.8
NOISE_SCHEDULE = (0.5,) if args.smoke else (0.5, 0.6, 0.7) + (0.8,) * 3
STAGE1_LR = 1e-5
# Preserve the actual notebook code: both the input embeddings and LM head are frozen.
FREEZE_EMBEDDINGS = not args.unfreeze_embeddings
RUN_SUFFIX = '_frozen_emb' if FREEZE_EMBEDDINGS else ''
CHECKPOINT_DIR = args.output_dir / ('smoke' if args.smoke else 'full') / ('frozen' if FREEZE_EMBEDDINGS else 'unfrozen')
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
STAGE1_BEST_PATH = CHECKPOINT_DIR / f'stage1_best_10token{RUN_SUFFIX}.pt'
STAGE1_LATEST_PATH = CHECKPOINT_DIR / 'stage1_latest.pt'
STAGE2_PATH = CHECKPOINT_DIR / f'stage2_SOL_priming{RUN_SUFFIX}.pt'
FORCE_RETRAIN_STAGE1 = args.force_retrain_stage1
RUN_STAGE2 = args.stage in ('both', 'stage2')
if not MODEL_PATH.is_dir() or not DATA_PATH.is_dir():
    raise FileNotFoundError('Missing offline assets; run bash setup.sh on a login node first.')
print('GPU:', torch.cuda.get_device_name(0), '| AMP:', AMP_DTYPE)
print('Effective batch:', BATCH_SIZE, '| microbatch:', MICROBATCH)
print('Output:', CHECKPOINT_DIR.resolve())


tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
assert tokenizer.eos_token_id is not None
if tokenizer.pad_token_id != tokenizer.eos_token_id:
    tokenizer.pad_token = tokenizer.eos_token
PAD_ID = tokenizer.pad_token_id
EOS_ID = tokenizer.eos_token_id
VALID_VOCAB = len(tokenizer)


def make_data(split, n_docs=None, max_windows=None):
    ds = load_from_disk(str(DATA_PATH))[split]
    if split == 'train':
        ds = ds.shuffle(seed=SEED)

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

EPS_STD = 1 #model.get_input_embeddings().weight.detach().float().std().item() / torch.sqrt(torch.tensor(3.0))


def gaussian_input_logits(batch_size):
    table = model.get_input_embeddings().weight
    noise = torch.randn(batch_size, HORIZON, table.shape[1],
                        device=table.device, dtype=table.dtype) * EPS_STD
    return model(inputs_embeds=noise, use_cache=False).logits[..., :VALID_VOCAB]


def predict_noisy(ids, noise_level=S):
    inputs = model.get_input_embeddings()(ids[:, :-1])
    noisy = (1.0 - noise_level) * inputs + noise_level * (torch.randn_like(inputs) * EPS_STD)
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
    return loss_sum / max(target_count, 1), correct / max(real_count, 1)


@torch.no_grad()
def one_pass_samples(n=8, seed=777):
    model.eval()
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(seed)
        with torch.autocast('cuda', dtype=AMP_DTYPE):
            return gaussian_input_logits(n).argmax(-1).cpu()


print('Generator parameters:', sum(p.numel() for p in model.parameters()))
print('Gaussian embedding noise std:', EPS_STD)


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
    temp_path = STAGE1_BEST_PATH.with_suffix(STAGE1_BEST_PATH.suffix + '.tmp')
    try:
        torch.save(payload, temp_path)
        os.replace(temp_path, STAGE1_BEST_PATH)
    finally:
        if temp_path.exists():
            temp_path.unlink()
    print(f'SAVED best Stage 1: epoch {epoch}, val_loss {val_loss:.4f}, '
          f'acc {val_acc:.2%} -> {STAGE1_BEST_PATH.resolve()}')


def restore_stage1():
    global EPS_STD
    if not STAGE1_BEST_PATH.is_file():
        raise FileNotFoundError(
            f'Missing Stage 1 checkpoint: {STAGE1_BEST_PATH.resolve()}\n'
            'Run the Stage 1 training cell, or change CHECKPOINT_DIR to the saved file location.'
        )

    checkpoint = torch.load(STAGE1_BEST_PATH, map_location='cpu', weights_only=True)
    if checkpoint.get('stage') != 'stage1' or checkpoint.get('version') != 1:
        raise ValueError('Unrecognized Stage 1 checkpoint format. Use a checkpoint saved by this notebook.')
    if checkpoint.get('config') != _checkpoint_config():
        raise ValueError('Checkpoint config differs from this notebook. Check model, data, or noise schedule.')

    model.load_state_dict(checkpoint['model'], strict=True)
    # Loading weights never changes requires_grad, but verify the invariant.
    if FREEZE_EMBEDDINGS:
        assert not model.get_input_embeddings().weight.requires_grad
        assert not model.get_output_embeddings().weight.requires_grad
        assert (model.get_input_embeddings().weight.data_ptr()
                != model.get_output_embeddings().weight.data_ptr())
    EPS_STD = float(checkpoint['eps_std'])
    model.eval()
    print(f"RESTORED Stage 1: epoch {checkpoint['epoch']} | "
          f"saved val_loss {checkpoint['val_loss']:.4f} | "
          f"saved acc {checkpoint['val_acc']:.2%}")
    return checkpoint


# Stage 1: resume from the last completed epoch or restore the final best weights.
def atomic_save(payload, path):
    temp = path.with_suffix(path.suffix + '.tmp')
    try:
        torch.save(payload, temp)
        os.replace(temp, path)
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
        best_val_loss = last['best_val_loss']
        start_epoch = last['epoch'] + 1
        torch.set_rng_state(last['rng_cpu'])
        torch.cuda.set_rng_state(last['rng_cuda'])
        del last
        print('Resuming at epoch', start_epoch)
    elif STAGE1_BEST_PATH.exists():
        checkpoint = restore_stage1()
        stage1_history = checkpoint['history']
        initial_metrics = checkpoint['initial_metrics']
        best_val_loss = checkpoint['val_loss']
        start_epoch = len(NOISE_SCHEDULE) + 1
        print('Best-only checkpoint found; treating it as completed. Use --force-retrain-stage1 to restart.')
    else:
        initial_loss, initial_acc = eval_stage1()
        initial_metrics = {'val_loss': float(initial_loss), 'val_acc': float(initial_acc)}
        print(f'Initial pretrained at noise={S}: CE {initial_loss:.4f}, acc {initial_acc:.2%}')
        stage1_history = []
        best_val_loss = float('inf')

    for epoch in range(start_epoch, len(NOISE_SCHEDULE) + 1):
        noise = NOISE_SCHEDULE[epoch - 1]
        model.train()
        train_total = 0.0
        for batch_idx, (batch_ids, batch_labels) in enumerate(train_loader, 1):
            optimizer.zero_grad(set_to_none=True)
            # Exact token-weighted CE across microbatches; one optimizer step per effective batch.
            n_tokens = (batch_labels[:, 1:] != -100).sum().item()
            batch_loss = 0.0
            for ids, labels in zip(batch_ids.split(MICROBATCH), batch_labels.split(MICROBATCH)):
                ids, labels = ids.to(DEVICE), labels.to(DEVICE)
                with torch.autocast('cuda', dtype=AMP_DTYPE):
                    logits = predict_noisy(ids, noise_level=noise)
                    loss = F.cross_entropy(logits.flatten(0, 1).float(), labels[:, 1:].flatten(),
                                           ignore_index=-100, reduction='sum') / max(n_tokens, 1)
                scaler.scale(loss).backward()
                batch_loss += loss.detach().item()
                del logits, loss
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(TRAINABLE_PARAMETERS, 0.5)
            scaler.step(optimizer)
            scaler.update()
            train_total += batch_loss
            if batch_idx == 1 or batch_idx % 50 == 0:
                print(f'Stage 1 epoch {epoch} batch {batch_idx}/{len(train_loader)} CE {batch_loss:.4f}')
        val_loss, val_acc = eval_stage1(noise_level=S)
        row = {'epoch': epoch, 'noise_level': noise, 'train_loss': train_total / len(train_loader),
               'val_loss': val_loss, 'val_acc': val_acc}
        stage1_history.append(row)
        print(f'Stage 1 epoch {epoch}: CE {row["train_loss"]:.4f} | validation CE {val_loss:.4f}, acc {val_acc:.2%}')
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
    history_df.plot(x='epoch', y=['train_loss', 'val_loss'], marker='o', figsize=(7, 3))
    plt.ylabel('Next-token cross-entropy')
    plt.tight_layout()
    plt.savefig(CHECKPOINT_DIR / 'stage1_loss.png', dpi=150)
    plt.close()
    save_history(stage1_history, 'stage1_history.csv')


restore_stage1()  # Safe even after running Stage 2: always restores the disk checkpoint.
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
                if mask[j].sum().item() >= 8:
                    examples.append((ids[j, 0].item(), target[j][mask[j]].cpu(), pred[j][mask[j]].cpu()))

acc = correct / max(total, 1)
print(f'Global Stage 1 validation accuracy at noise {S}: {acc:.2%} ({correct}/{total} tokens)')
if abs(acc - checkpoint['val_acc']) > 0.005:
    raise RuntimeError('Reconstruction and checkpoint validation accuracy disagree.')

for i, (first_token, target, prediction) in enumerate(examples[:N_EXAMPLES], start=1):
    original = [first_token] + target.tolist()
    reconstructed = [first_token] + prediction.tolist()
    example_acc = (target == prediction).float().mean().item()
    print(f'\nEXAMPLE {i} | next-token accuracy: {example_acc:.1%}')
    print('Original:     ', tokenizer.decode(original, skip_special_tokens=True))
    print('Reconstructed:', tokenizer.decode(reconstructed, skip_special_tokens=True))

restore_stage1()
stage1_samples = one_pass_samples(n=8, seed=777)
for i, ids in enumerate(stage1_samples, 1):
    print(f'{i:02d}: {tokenizer.decode(ids.tolist(), skip_special_tokens=True)}')

# Stage 2 settings
SOL_STEPS = 2 if args.smoke else args.sol_steps
SOL_BATCH = 4 if args.smoke else args.sol_batch
SOL_LR = 1e-6
SOL_PRINT_EVERY = 25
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

    restore_stage1()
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
        noise = torch.randn(batch_size, HORIZON, table.shape[-1],
                            device=DEVICE, dtype=table.dtype) * EPS_STD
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
        torch.nn.utils.clip_grad_norm_(backbone_params, 1.0)
        scaler.step(optimizer)
        scaler.update()

        sol_history.append({'step': step, 'loss': loss.item(),
                            'SOL_real': d_real.item(), 'SOL_self': d_self.item()})
        if step == 1 or step % SOL_PRINT_EVERY == 0:
            print(f'SOL {step:04d}/{SOL_STEPS}: real={d_real.item():.5f} | '
                  f'self={d_self.item():.5f} | loss={loss.item():+.5f}')

    model.eval()
    payload = {
        'version': 1,
        'stage': 'stage2_SOL_feature_priming',
        'model': {k: v.detach().cpu() for k, v in model.state_dict().items()},
        'history': sol_history,
        'stage1_source': str(STAGE1_BEST_PATH.resolve()),
        'freeze_embeddings': bool(FREEZE_EMBEDDINGS),
        'steps': SOL_STEPS,
        'sol_config': {'L_XI': SOL_L_XI, 'L_G': SOL_L_G,
                       'M': SOL_M, 'gp_length': SOL_GP_LENGTH},
    }
    temp_path = STAGE2_PATH.with_suffix(STAGE2_PATH.suffix + '.tmp')
    try:
        torch.save(payload, temp_path)
        os.replace(temp_path, STAGE2_PATH)
    finally:
        if temp_path.exists():
            temp_path.unlink()
    print('Saved SOL Stage 2:', STAGE2_PATH.resolve())

    history_df = pd.DataFrame(sol_history).set_index('step')
    history_df[['SOL_real', 'SOL_self', 'loss']].plot(figsize=(8, 4))
    plt.ylabel('Distance / priming objective')
    plt.tight_layout()
    plt.savefig(CHECKPOINT_DIR / 'stage2_loss.png', dpi=150)
    plt.close()
    save_history(sol_history, 'stage2_history.csv')

    after_stage2 = one_pass_samples(n=8, seed=777)
    for i, (before, after) in enumerate(zip(before_stage2, after_stage2), start=1):
        print(f'\nExample {i}')
        print('Stage 1:', tokenizer.decode(before.tolist(), skip_special_tokens=True))
        print('Stage 2:', tokenizer.decode(after.tolist(), skip_special_tokens=True))

    del optimizer, scaler, real_encoder
    gc.collect()
    torch.cuda.empty_cache()
else:
    print('SOL Stage 2 skipped (RUN_STAGE2=False).')

