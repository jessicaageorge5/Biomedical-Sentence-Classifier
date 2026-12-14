"""
PubMed RCT 200k sentence classifier with single-node GPU DDP
"""
import argparse
import csv
import random
import os
import time
from socket import gethostname

import tiktoken
from pathlib import Path

import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

LABELS = ('BACKGROUND', 'OBJECTIVE', 'METHODS', 'RESULTS', 'CONCLUSIONS')
LABEL_TO_ID = {label: i for i, label in enumerate(LABELS)}
tokenizer = tiktoken.get_encoding('gpt2')
PAD_ID = tokenizer.n_vocab  # GPT-2 has no padding token; reserve one extra ID.
VOCAB_SIZE = tokenizer.n_vocab + 1


def read_rct(path):
    examples = []
    abstract_id = None
    with open(path, encoding='utf-8') as f:
        for line_no, raw in enumerate(f, 1):
            line = raw.strip()
            if not line:
                continue
            if line.startswith('###'):
                abstract_id = line[3:]
                continue
            if '\t' not in line:
                raise ValueError(f'{path}:{line_no}: expected LABEL<TAB>sentence')
            label, sentence = line.split('\t', 1)
            if label not in LABEL_TO_ID:
                raise ValueError(f'{path}:{line_no}: unknown label {label!r}')
            examples.append((sentence, LABEL_TO_ID[label], abstract_id))
    return examples


class RCTDataset(Dataset):
    def __init__(self, examples, max_len):
        self.examples = examples
        self.max_len = max_len

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        sentence, label, _ = self.examples[index]
        ids = tokenizer.encode(sentence)[:self.max_len]
        if not ids:
            ids = [tokenizer.eot_token]
        return torch.tensor(ids, dtype=torch.long), label


def collate_batch(batch):
    length = max(len(ids) for ids, _ in batch)
    x = torch.full((len(batch), length), PAD_ID, dtype=torch.long)
    mask = torch.zeros((len(batch), length), dtype=torch.bool)
    y = torch.tensor([label for _, label in batch], dtype=torch.long)
    for i, (ids, _) in enumerate(batch):
        x[i, :len(ids)] = ids
        mask[i, :len(ids)] = True
    return x, mask, y


class SingleHeadAttention(nn.Module):
    def __init__(self, embed_dim, head_size):
        super().__init__()
        self.query = nn.Linear(embed_dim, head_size, bias=False)
        self.key = nn.Linear(embed_dim, head_size, bias=False)
        self.value = nn.Linear(embed_dim, head_size, bias=False)
        self.last_weights = None

    def forward(self, context, mask):
        q, k, v = self.query(context), self.key(context), self.value(context)
        scores = q @ k.transpose(-2, -1) * (q.shape[-1] ** -0.5)
        # Bidirectional attention, but padded KEYS cannot receive attention.
        scores = scores.masked_fill(~mask[:, None, :], float('-inf'))
        weights = F.softmax(scores, dim=-1)
        self.last_weights = weights.detach()
        return weights @ v


class MultiHeadAttention(nn.Module):
    def __init__(self, embed_dim, n_heads, dropout):
        super().__init__()
        if embed_dim % n_heads:
            raise ValueError('embed_dim must be divisible by n_heads')
        head_size = embed_dim // n_heads
        self.heads = nn.ModuleList([SingleHeadAttention(embed_dim, head_size) for _ in range(n_heads)])
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, context, mask):
        heads = torch.cat([head(context, mask) for head in self.heads], dim=-1)
        return self.dropout(self.proj(heads))


class FeedForward(nn.Module):
    def __init__(self, embed_dim, dropout):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(embed_dim, 4 * embed_dim), nn.ReLU(),
                                     nn.Linear(4 * embed_dim, embed_dim), nn.Dropout(dropout))

    def forward(self, x):
        return self.network(x)


class AttentionBlock(nn.Module):
    def __init__(self, embed_dim, n_heads, dropout):
        super().__init__()
        self.mha = MultiHeadAttention(embed_dim, n_heads, dropout)
        self.ln1 = nn.LayerNorm(embed_dim)
        self.ff = FeedForward(embed_dim, dropout)
        self.ln2 = nn.LayerNorm(embed_dim)

    def forward(self, x, mask):
        x = x + self.mha(self.ln1(x), mask)
        return x + self.ff(self.ln2(x))


class TransformerClassifier(nn.Module):
    def __init__(self, vocab_size, max_len, embed_dim=128, n_heads=4, n_layers=4, dropout=0.0):
        super().__init__()
        self.TokenEmbedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_ID)
        self.PositionalEmbedding = nn.Embedding(max_len, embed_dim)
        self.blocks = nn.ModuleList([AttentionBlock(embed_dim, n_heads, dropout) for _ in range(n_layers)])
        self.lnn = nn.LayerNorm(embed_dim)
        self.classifier = nn.Linear(embed_dim, len(LABELS))

    def forward(self, context, mask, targets=None):
        positions = torch.arange(context.shape[1], device=context.device)
        x = self.TokenEmbedding(context) + self.PositionalEmbedding(positions)[None, :, :]
        for block in self.blocks:
            x = block(x, mask)
        x = self.lnn(x)
        weights = mask.unsqueeze(-1).to(x.dtype)
        sentence_embedding = (x * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1)
        logits = self.classifier(sentence_embedding)
        loss = F.cross_entropy(logits, targets) if targets is not None else None
        return logits, loss


def evaluate(model, loader, device):
    model.eval()
    total_loss, total, correct = 0.0, 0, 0
    confusion = torch.zeros((len(LABELS), len(LABELS)), dtype=torch.long)
    with torch.no_grad():
        for x, mask, y in loader:
            x, mask, y = x.to(device), mask.to(device), y.to(device)
            logits, loss = model(x, mask, y)
            preds = logits.argmax(dim=-1)
            total_loss += loss.item() * len(y)
            total += len(y)
            correct += (preds == y).sum().item()
            indices = (y * len(LABELS) + preds).cpu()
            confusion += torch.bincount(indices, minlength=len(LABELS)**2).reshape(len(LABELS), len(LABELS))
    per_class = {}
    precision_scores = []
    recall_scores = []
    f1_scores = []
    supports = []

    for i, label in enumerate(LABELS):
        tp = confusion[i, i].item()
        fp = confusion[:, i].sum().item() - tp
        fn = confusion[i, :].sum().item() - tp
        support = confusion[i, :].sum().item()

        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)

        per_class[label] = {
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'support': support
        }

        precision_scores.append(precision)
        recall_scores.append(recall)
        f1_scores.append(f1)
        supports.append(support)

    return {'loss': total_loss / total, 'accuracy': correct / total, 'macro_precision': sum(precision_scores) / len(LABELS), 'macro_recall': sum(recall_scores) / len(LABELS), 'macro_f1': sum(f1_scores) / len(LABELS), 'weighted_f1': sum(f * n for f, n in zip(f1_scores, supports)) / total, 'per_class': per_class, 'confusion': confusion.tolist()}


def setup_distributed():
    """One process per GPU, launched with srun (as in the class DDP examples)."""

    rank = int(os.environ["SLURM_PROCID"])
    world_size = int(os.environ["SLURM_NTASKS"])
    local_rank = int(os.environ["SLURM_LOCALID"])

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for this benchmark.")

    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    if world_size > 1:
        dist.init_process_group(
            backend="nccl",
            rank=rank,
            world_size=world_size
        )

    print(
        f"Hello from rank {rank}/{world_size} "
        f"on {gethostname()}, GPU {local_rank}",
        flush=True
    )

    return rank, world_size, device


def sync():
    if dist.is_initialized():
        dist.barrier()


def sum_across_ranks(values, device):
    tensor = torch.tensor(values, dtype=torch.float64, device=device)
    if dist.is_initialized():
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return tensor.tolist()


def write_csv(path, rows, fieldnames):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)



def train_epoch(model, loader, sampler, optimizer, device, epoch, rank,
                max_steps, warmup_steps, log_interval, loss_history):

    model.train()

    if sampler is not None:
        sampler.set_epoch(epoch)

    loss_sum = 0.0
    sample_count = 0
    cumulative_tokens = 0
    timed_tokens = 0
    timed_steps = 0

    steps = len(loader) if max_steps is None else min(len(loader), max_steps)

    if steps <= warmup_steps:
        raise ValueError("Training steps must exceed warm-up steps.")

    measurement_steps = (
        {0, 5, 10, 20, 50, 100, 200, 300, 500, 1000, 2000}
        | set(range(50, steps + 1, 50))
        | {steps, warmup_steps}
    )

    snapshots = []

    torch.cuda.synchronize(device)
    sync()

    benchmark_start = time.perf_counter()

    snapshots.append({
        "step": 0,
        "local_tokens": 0,
        "elapsed_seconds": 0.0
    })

    for step, (x, mask, y) in enumerate(loader, start=1):

        x = x.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        _, loss = model(x, mask, y)

        loss.backward()
        optimizer.step()

        loss_sum += loss.item() * y.size(0)
        sample_count += y.size(0)

        batch_tokens = int(mask.sum().item())
        cumulative_tokens += batch_tokens

        if step > warmup_steps:
            timed_tokens += batch_tokens
            timed_steps += 1

        if step % log_interval == 0:

            loss_values = sum_across_ranks(
                [loss.item() * y.size(0), y.size(0)],
                device
            )

            if rank == 0:

                record = {
                    "epoch": epoch,
                    "step": step,
                    "train_loss": loss_values[0] / loss_values[1]
                }

                loss_history.append(record)

                print(
                    f"Epoch {epoch}, step {step}: "
                    f"loss={record['train_loss']:.4f}",
                    flush=True
                )

        if step in measurement_steps:

            torch.cuda.synchronize(device)

            snapshots.append({
                "step": step,
                "local_tokens": cumulative_tokens,
                "elapsed_seconds":
                    time.perf_counter() - benchmark_start
            })

        if step >= steps:
            break

    # Collect measurements only after the benchmark.
    if dist.is_initialized():

        gathered = [None] * dist.get_world_size()
        dist.all_gather_object(gathered, snapshots)

    else:

        gathered = [snapshots]

    benchmark_records = []

    for i, snapshot in enumerate(snapshots):

        rank_snapshots = [rows[i] for rows in gathered]

        assert all(
            row["step"] == snapshot["step"]
            for row in rank_snapshots
        )

        benchmark_records.append({
            "step": snapshot["step"],
            "cumulative_tokens": sum(
                row["local_tokens"]
                for row in rank_snapshots
            ),
            "elapsed_seconds": max(
                row["elapsed_seconds"]
                for row in rank_snapshots
            )
        })

    records_by_step = {
        row["step"]: row
        for row in benchmark_records
    }

    elapsed = (
        records_by_step[steps]["elapsed_seconds"]
        - records_by_step[warmup_steps]["elapsed_seconds"]
    )

    totals = sum_across_ranks(
        [loss_sum, sample_count, timed_tokens],
        device
    )

    assert int(totals[2]) == (
        records_by_step[steps]["cumulative_tokens"]
        - records_by_step[warmup_steps]["cumulative_tokens"]
    )

    return {
        "train_loss": totals[0] / totals[1],
        "tokens_per_sec": totals[2] / elapsed,
        "timed_tokens": int(totals[2]),
        "timed_seconds": elapsed,
        "timed_steps": timed_steps,
        "steps": steps,
        "benchmark_records": benchmark_records
    }


def save_test_outputs(outdir, test):
    overall = {k: v for k, v in test.items() if k not in ('per_class', 'confusion')}
    write_csv(outdir / 'test_metrics.csv', [overall], list(overall))
    write_csv(outdir / 'classification_report.csv',
              [dict(class_label=label, **metrics) for label, metrics in test['per_class'].items()],
              ['class_label', 'precision', 'recall', 'f1', 'support'])
    with open(outdir / 'confusion_matrix.csv', 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['Actual / Predicted'] + list(LABELS))
        for label, counts in zip(LABELS, test['confusion']):
            writer.writerow([label] + counts)
    with open(outdir / 'confusion_matrix_normalized.csv', 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['Actual / Predicted'] + list(LABELS))
        for label, counts in zip(LABELS, test['confusion']):
            denominator = max(sum(counts), 1)
            writer.writerow([label] + [n / denominator for n in counts])
    print('Test metrics:', overall, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--outdir', type=Path, default=Path('rct_results_ddp'))
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--batch-size', type=int, default=32, help='Per-GPU batch size')
    parser.add_argument('--max-len', type=int, default=512)
    parser.add_argument('--embed-dim', type=int, default=256)
    parser.add_argument('--n-heads', type=int, default=4)
    parser.add_argument('--n-layers', type=int, default=8)
    parser.add_argument('--dropout', type=float, default=0.0)
    parser.add_argument('--lr', type=float, default=0.0005)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--num-workers', type=int, default=2, help='Workers per GPU')
    parser.add_argument('--max-steps', type=int, default=None,
                        help='Limit training steps per epoch; intended for short benchmark')
    parser.add_argument('--warmup-steps', type=int, default=10)
    parser.add_argument('--log-interval', type=int, default=200)
    parser.add_argument('--benchmark-only', action='store_true',
                        help='Skip validation, test evaluation, and checkpoint saving')
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.max_len < 1 or args.log_interval < 1:
        parser.error('epochs, batch-size, max-len and log-interval must be positive')
    if args.warmup_steps < 0:
        parser.error('warmup-steps must be nonnegative')
    if args.max_steps is not None and args.max_steps <= args.warmup_steps:
        parser.error('max-steps must exceed warmup-steps')
    if args.benchmark_only and args.max_steps is None:
        parser.error('--benchmark-only requires --max-steps')

    rank, world_size, device = setup_distributed()
    try:
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        if rank == 0:
            args.outdir.mkdir(parents=True, exist_ok=True)
        sync()
        train_examples = read_rct(args.data_dir / 'train.txt')
        train_dataset = RCTDataset(train_examples, args.max_len)
        sampler = DistributedSampler(train_dataset, num_replicas=world_size,
                                     rank=rank, shuffle=True, seed=args.seed) if world_size > 1 else None
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size,
                                  shuffle=(sampler is None), sampler=sampler,
                                  collate_fn=collate_batch, num_workers=args.num_workers,
                                  pin_memory=True)
        model_kwargs = dict(vocab_size=VOCAB_SIZE, max_len=args.max_len,
                            embed_dim=args.embed_dim, n_heads=args.n_heads,
                            n_layers=args.n_layers, dropout=args.dropout)
        base_model = TransformerClassifier(**model_kwargs).to(device)
        model = DDP(base_model, device_ids=[device.index], output_device=device.index) if world_size > 1 else base_model
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
        if rank == 0:
            print(f'GPUs={world_size}; GPU={torch.cuda.get_device_name(device)}; '
                  f'parameters={sum(p.numel() for p in base_model.parameters()):,}; '
                  f'per_GPU_batch={args.batch_size}', flush=True)

        # As in the MNIST class example, rank 0 handles evaluation and saving.
        # Evaluate base_model (not DDP wrapper), then barrier before next epoch.
        if rank == 0 and not args.benchmark_only:
            dev_examples = read_rct(args.data_dir / 'dev.txt')
            test_examples = read_rct(args.data_dir / 'test.txt')
            dev_loader = DataLoader(RCTDataset(dev_examples, args.max_len),
                                    batch_size=args.batch_size, collate_fn=collate_batch,
                                    num_workers=args.num_workers)
            test_loader = DataLoader(RCTDataset(test_examples, args.max_len),
                                     batch_size=args.batch_size, collate_fn=collate_batch,
                                     num_workers=args.num_workers)
        history, loss_history = [], []
        best_val = float('inf')
        for epoch in range(1, args.epochs + 1):
            stats = train_epoch(model, train_loader, sampler, optimizer, device, epoch,
                                rank, args.max_steps, args.warmup_steps,
                                args.log_interval, loss_history)
            sync()
            if rank == 0:
                benchmark_records = stats.pop('benchmark_records')
                write_csv(
                    args.outdir / f'benchmark_steps_epoch{epoch}.csv',
                    benchmark_records,
                    ['step', 'cumulative_tokens', 'elapsed_seconds']
                )
                
                row = dict(epoch=epoch, gpu_count=world_size, **stats)
                if not args.benchmark_only:
                    validation = evaluate(base_model, dev_loader, device)
                    row.update(val_loss=validation['loss'], val_acc=validation['accuracy'],
                               val_f1=validation['macro_f1'])
                    if validation['loss'] < best_val:
                        best_val = validation['loss']
                        torch.save({'model_state_dict': base_model.state_dict(),
                                    'model_kwargs': model_kwargs, 'labels': LABELS,
                                    'tokenizer': 'gpt2', 'pad_id': PAD_ID, 'epoch': epoch},
                                   args.outdir / 'best_model.pt')
                history.append(row)
                write_csv(args.outdir / 'history.csv', history, list(history[0]))
                write_csv(args.outdir / 'step_losses.csv', loss_history,
                          ['epoch', 'step', 'train_loss'])
                print(f'Epoch {epoch}: {row}', flush=True)
            sync()

        if rank == 0 and not args.benchmark_only:
            checkpoint = torch.load(args.outdir / 'best_model.pt',
                                    map_location=device, weights_only=True)
            base_model.load_state_dict(checkpoint['model_state_dict'])
            test = evaluate(base_model, test_loader, device)
            save_test_outputs(args.outdir, test)
        sync()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == '__main__':
    main()
