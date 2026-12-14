"""
PubMed RCT sentence-section classifier
"""
import argparse
import csv
import json
import random
import tiktoken
from pathlib import Path

import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

import time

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


def train_epoch(model, loader, optimizer, device, loss_history,
                epoch, log_interval=200):
    model.train()
    total_loss, total = 0.0, 0
    total_tokens = 0

    ## time token throughput
    if device.type == 'cuda':
        torch.cuda.synchronize()
    start = time.perf_counter()

    for step, (x, mask, y) in enumerate(loader, start=1):
        x, mask, y = x.to(device), mask.to(device), y.to(device)
        _, loss = model(x, mask, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(y)
        total += len(y)
        total_tokens += x.numel()

        global_step = (epoch - 1) * len(loader) + step

        ## track loss at each step
        if global_step % log_interval == 0:
            loss_history.append({
                'step': global_step,
                'train_loss': loss.item()
            })

    if device.type == 'cuda':
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start
    throughput = total_tokens / elapsed

    return total_loss / total, throughput


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--outdir', type=Path, default=Path('rct_results'))
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--max-len', type=int, default=512)
    parser.add_argument('--embed-dim', type=int, default=128)
    parser.add_argument('--n-heads', type=int, default=4)
    parser.add_argument('--n-layers', type=int, default=4)
    parser.add_argument('--dropout', type=float, default=0.0)
    parser.add_argument('--lr', type=float, default=0.0005)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--num-workers', type=int, default=0)
    args = parser.parse_args()
    if args.epochs < 1 or args.max_len < 1:
        parser.error('epochs and max-len must be positive')
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    args.outdir.mkdir(parents=True, exist_ok=True)

    train_examples = read_rct(args.data_dir / 'train.txt')
    dev_examples = read_rct(args.data_dir / 'dev.txt')
    test_examples = read_rct(args.data_dir / 'test.txt')
    print(f'Dataset sizes: train={len(train_examples)}, dev={len(dev_examples)}, test={len(test_examples)}', flush=True)
    print(f'Tokenizer: GPT-2 tiktoken; vocabulary size: {VOCAB_SIZE}; device: {device}', flush=True)
    if device.type == 'cuda':
        print(f'GPU: {torch.cuda.get_device_name(0)}', flush=True)

    def make_loader(examples, shuffle):
        return DataLoader(RCTDataset(examples, args.max_len), batch_size=args.batch_size,
                          shuffle=shuffle, collate_fn=collate_batch, num_workers=args.num_workers)
    train_loader = make_loader(train_examples, True)
    dev_loader = make_loader(dev_examples, False)
    test_loader = make_loader(test_examples, False)

    model_kwargs = dict(vocab_size=VOCAB_SIZE, max_len=args.max_len, embed_dim=args.embed_dim,
                        n_heads=args.n_heads, n_layers=args.n_layers, dropout=args.dropout)
    model = TransformerClassifier(**model_kwargs).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    print(f'Parameters: {sum(p.numel() for p in model.parameters()):,}', flush=True)
    loss_history = []
    history = []
    best_val = float('inf')

    for epoch in range(1, args.epochs + 1):
        train_loss, throughput = train_epoch(
            model, train_loader, optimizer, device,
            loss_history, epoch
        )

        validation = evaluate(model, dev_loader, device)
        val_loss = validation['loss']
        val_acc = validation['accuracy']
        val_f1 = validation['macro_f1']

        row = {
            'epoch': epoch,
            'train_loss': train_loss,
            'val_loss': val_loss,
            'val_acc': val_acc,
            'val_f1': val_f1,
            'tokens_per_sec': throughput
        }
        history.append(row)

        print(f'Epoch {epoch}: {row}', flush=True)

        if val_loss < best_val:
            best_val = val_loss
            torch.save({
                'model_state_dict': model.state_dict(),
                'model_kwargs': model_kwargs,
                'labels': LABELS,
                'tokenizer': 'gpt2',
                'pad_id': PAD_ID,
                'epoch': epoch
            }, args.outdir / 'best_model.pt')

        # Save epoch-level results
        with open(args.outdir / 'history.csv', 'w',
                  newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(history)

    # Save training loss every 200 steps
    with open(args.outdir / 'step_losses.csv', 'w',
              newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(
            f, fieldnames=['step', 'train_loss']
        )
        writer.writeheader()
        writer.writerows(loss_history)

    # Evaluate the best checkpoint on the test set
    checkpoint = torch.load(
        args.outdir / 'best_model.pt',
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(checkpoint['model_state_dict'])

    test = evaluate(model, test_loader, device)

    # Save overall test metrics
    overall_metrics = {
        k: v for k, v in test.items()
        if k not in ('per_class', 'confusion')
    }
    
    with open(args.outdir / 'test_metrics.csv', 'w',
              newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(
            f, fieldnames=list(overall_metrics)
        )
        writer.writeheader()
        writer.writerow(overall_metrics)

    # Save per-class classification report
    with open(args.outdir / 'classification_report.csv', 'w',
              newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow([
            'class', 'precision', 'recall', 'f1', 'support'
        ])

        for label, metrics in test['per_class'].items():
            writer.writerow([
                label,
                metrics['precision'],
                metrics['recall'],
                metrics['f1'],
                metrics['support']
            ])

    # Save confusion matrix
    with open(args.outdir / 'confusion_matrix.csv', 'w',
              newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['Actual / Predicted'] + list(LABELS))

        for label, counts in zip(LABELS, test['confusion']):
            writer.writerow([label] + counts)

    print('Test metrics:', overall_metrics, flush=True)

if __name__ == '__main__':
    main()
