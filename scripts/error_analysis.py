import argparse
import csv
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from PubMedRCT_Transformer_DDP import (TransformerClassifier, RCTDataset, read_rct, collate_batch, LABELS, PAD_ID)

ROOT = Path('/project2/irahbari_1147/TAC450/HW1/jmgeorge/Final_Project/pubmed-rct')

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--test', type=Path, default=ROOT/'PubMed_200k_RCT/test.txt')
    p.add_argument('--checkpoint', type=Path, default=ROOT/'results_2gpu_200k_ddp/best_model.pt')
    p.add_argument('--outdir', type=Path, default=ROOT/'results_2gpu_200k_ddp/error_analysis')
    p.add_argument('--batch-size', type=int, default=32)
    args = p.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    assert tuple(ckpt['labels']) == tuple(LABELS)
    assert ckpt['pad_id'] == PAD_ID and ckpt['tokenizer'] == 'gpt2'
    model = TransformerClassifier(**ckpt['model_kwargs'])
    model.load_state_dict(ckpt['model_state_dict'])
    model.to(device).eval()
    examples = read_rct(args.test)
    loader = DataLoader(RCTDataset(examples, ckpt['model_kwargs']['max_len']), batch_size=args.batch_size, shuffle=False, collate_fn=collate_batch, num_workers=0)
    rows = []
    confusion = torch.zeros((len(LABELS), len(LABELS)), dtype=torch.long)
    print(f'Device: {device}; checkpoint epoch: {ckpt["epoch"]}; sentences: {len(examples)}', flush=True)
    with torch.inference_mode():
        for x, mask, y in loader:
            logits, _ = model(x.to(device), mask.to(device))
            probs = logits.softmax(-1).cpu()
            preds = probs.argmax(-1)
            confusion += torch.bincount(y*len(LABELS)+preds, minlength=len(LABELS)**2).reshape(len(LABELS),len(LABELS))
            for j, (truth, pred) in enumerate(zip(y.tolist(), preds.tolist())):
                i = len(rows)
                sentence, label, aid = examples[i]
                assert truth == label
                prev = examples[i-1] if i>0 and aid is not None and examples[i-1][2]==aid else None
                nxt = examples[i+1] if i+1<len(examples) and aid is not None and examples[i+1][2]==aid else None
                row = dict(test_index=i, abstract_id=aid, sentence=sentence, true_label=LABELS[truth], predicted_label=LABELS[pred], correct=int(truth==pred), confidence=float(probs[j,pred]), true_label_probability=float(probs[j,truth]), previous_sentence=prev[0] if prev else '', previous_label=LABELS[prev[1]] if prev else '', next_sentence=nxt[0] if nxt else '', next_label=LABELS[nxt[1]] if nxt else '')
                row.update({f'prob_{name}':float(probs[j,k]) for k,name in enumerate(LABELS)})
                rows.append(row)
    assert len(rows)==len(examples) and rows
    args.outdir.mkdir(parents=True, exist_ok=True)
    errors = sorted((r for r in rows if not r['correct']), key=lambda r:r['confidence'], reverse=True)
    pairs = [('BACKGROUND','OBJECTIVE'),('OBJECTIVE','BACKGROUND'),('RESULTS','CONCLUSIONS'),('CONCLUSIONS','RESULTS')]
    shortlist = []
    for truth,pred in pairs:
        candidates = [r for r in errors if r['true_label']==truth and r['predicted_label']==pred]
        # Prefer concise sentences with at least one neighboring sentence; retain up to 10 per pair.
        preferred = [r for r in candidates if len(r['sentence'].split())<=45 and (r['previous_sentence'] or r['next_sentence'])]
        shortlist.extend((preferred + [r for r in candidates if r not in preferred])[:10])
    for name, data in [('all_predictions.csv',rows),('misclassified_sentences.csv',errors),('presentation_candidates.csv',shortlist)]:
        with (args.outdir/name).open('w',encoding='utf-8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(data)
    accuracy=confusion.diag().sum().item()/len(rows)
    f1=(2*confusion.diag()/(confusion.sum(0)+confusion.sum(1)).clamp(min=1)).mean().item()
    print(f'Accuracy: {accuracy:.8f}; macro-F1: {f1:.8f}; errors: {len(errors)}',flush=True)
    print('Confusion matrix (rows=true, columns=predicted):', LABELS, confusion.tolist(), sep='\n')
    original=args.checkpoint.parent/'test_metrics.csv'
    if original.exists():
        with original.open() as f: expected=next(csv.DictReader(f))
        if abs(accuracy-float(expected['accuracy']))>1e-6 or abs(f1-float(expected['macro_f1']))>1e-6:
            print('WARNING: metrics differ from original evaluation; verify checkpoint and test set.')
        else: print('Metrics match original evaluation.')
    print(f'Output: {args.outdir}')

if __name__=='__main__': main()
