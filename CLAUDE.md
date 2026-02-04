# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

KBQA is a Knowledge Base Question Answering system. Currently implements a Named Entity Recognition (NER) component using BERT + CRF architecture for extracting entities (INVESTOR, COMPANY) from text.

## Commands

**Training:**
```bash
python ner/train.py --do_train --data_dir <path> --model_name_or_path <bert-model> --output_dir <output>
```

**Evaluation:**
```bash
python ner/train.py --do_evaluate --data_dir <path> --model_name_or_path <checkpoint>
```

**Prediction:**
```bash
python ner/test.py --do_predict --data_dir <path> --model_name_or_path <checkpoint>
```

**Key Arguments:**
- `--max_length`: Token sequence length (default: 125)
- `--batch_size`: Batch size (default: 30)
- `--epoch`: Training epochs (default: 15)

## Dependencies (not in requirements.txt)

```
torch
transformers
torchcrf
sklearn
numpy
tqdm
```

## Architecture

```
ner/
├── train.py              # Training entry point (two modes: Trainer API or custom loop)
├── test.py               # Inference/prediction
├── models/
│   ├── bert_for_ner.py   # BertCrfForNer: BERT encoder + CRF decoder
│   └── layers/
│       ├── crf.py        # CRF with Viterbi decoding
│       └── linears.py    # Feed-forward and pooler layers
└── tools/
    └── finetuning_argparse.py  # CLI argument parser
```

**Data Flow:**
```
Text → BERT Tokenizer → BERT Encoder → Dense Classifier → CRF Decoder → Entity Tags
```

**Label Scheme (BIO format):**
`[PAD], B-INVESTOR, I-INVESTOR, B-COMPANY, I-COMPANY, [CLS], [SEP], O`

## Training Configuration

- Optimizer: AdamW (lr=5e-5)
- Warmup: 10% of training steps
- Input format: JSON with text and label annotations
