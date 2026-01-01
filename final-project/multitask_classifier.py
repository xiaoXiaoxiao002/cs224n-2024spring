"""
Multitask BERT class, starter training code, evaluation, and test code.

Of note are:
* class MultitaskBERT: Your implementation of multitask BERT.
* function train_multitask: Training procedure for MultitaskBERT. Starter code
    copies training procedure from `classifier.py` (single-task SST).
* function test_multitask: Test procedure for MultitaskBERT. This function generates
    the required files for submission.

Running `python multitask_classifier.py` trains and tests your MultitaskBERT and
writes all required submission files.
"""
import os.path
import random, numpy as np, argparse
import time
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader


from optimizer import AdamW
from tqdm import tqdm

from datasets import (
    SentenceClassificationDataset,
    SentenceClassificationTestDataset,
    SentencePairDataset,
    SentencePairTestDataset,
    load_multitask_data
)

from evaluation import model_eval_sst, model_eval_multitask, model_eval_test_multitask
from ex.smart import SmoothRegularizer, Bregman
from ex.base import MultitaskBERT
from ex.dora import BERTWithDoRA


TQDM_DISABLE=False


# Fix the random seed.
def seed_everything(seed=11711):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


BERT_HIDDEN_SIZE = 768
N_SENTIMENT_CLASSES = 5


def save_model(model, optimizer, args, config, filepath):
    save_info = {
        'model': model.state_dict(),
        'optim': optimizer.state_dict(),
        'args': args,
        'model_config': config,
        'system_rng': random.getstate(),
        'numpy_rng': np.random.get_state(),
        'torch_rng': torch.random.get_rng_state(),
    }

    torch.save(save_info, filepath)
    print(f"save the model to {filepath}")


def train_multitask(args):
    """Train MultitaskBERT.

    Currently only trains on SST dataset. The way you incorporate training examples
    from other datasets into the training procedure is up to you. To begin, take a
    look at test_multitask below to see how you can use the custom torch `Dataset`s
    in datasets.py to load in examples from the Quora and SemEval datasets.
    """
    device = torch.device('cuda') if args.use_gpu else torch.device('cpu')
    # Create the data and its corresponding datasets and dataloader.
    sst_train_data, num_labels,para_train_data, sts_train_data = load_multitask_data(args.sst_train,args.para_train,args.sts_train, split='train')
    sst_dev_data, num_labels,para_dev_data, sts_dev_data = load_multitask_data(args.sst_dev,args.para_dev,args.sts_dev, split='train')

    sst_train_data = SentenceClassificationDataset(sst_train_data, args)
    sst_dev_data = SentenceClassificationDataset(sst_dev_data, args)

    sst_train_dataloader = DataLoader(sst_train_data, shuffle=True, batch_size=args.batch_size,
                                      collate_fn=sst_train_data.collate_fn)
    sst_dev_dataloader = DataLoader(sst_dev_data, shuffle=False, batch_size=args.batch_size,
                                    collate_fn=sst_dev_data.collate_fn)

    # TODO: Put another two datasets into DataLoader
    para_train_data = SentencePairDataset(para_train_data, args)
    para_dev_data = SentencePairDataset(para_dev_data, args)

    sts_train_data = SentencePairDataset(sts_train_data, args)
    sts_dev_data = SentencePairDataset(sts_dev_data, args)

    para_train_dataloader = DataLoader(para_train_data, shuffle=True, batch_size=args.batch_size,
                                       collate_fn=para_train_data.collate_fn)
    para_dev_dataloader = DataLoader(para_dev_data, shuffle=True, batch_size=args.batch_size,
                                       collate_fn=para_dev_data.collate_fn)

    sts_train_dataloader = DataLoader(sts_train_data, shuffle=True, batch_size=args.batch_size,
                                      collate_fn=sts_train_data.collate_fn)
    sts_dev_dataloader = DataLoader(sts_dev_data, shuffle=True, batch_size=args.batch_size,
                                      collate_fn=sts_dev_data.collate_fn)

    # TODO: Put dataloader into cycle()
    train_iters = max(len(sst_train_dataloader), len(para_train_dataloader), len(sts_train_dataloader))
    total_steps = train_iters * args.epochs        # SMART optimizer total steps
    from itertools import cycle
    sst_train_cycleloader = cycle(sst_train_dataloader)
    para_train_cycleloader = cycle(para_train_dataloader)
    sts_train_cycleloader = cycle(sts_train_dataloader)

    # Init model.
    config = {'hidden_dropout_prob': args.hidden_dropout_prob,
              'num_labels': len(num_labels),
              'hidden_size': 768,
              'data_dir': '.',
              'fine_tune_mode': args.fine_tune_mode}

    config = SimpleNamespace(**config)

    # TODO: Choose the model
    model = None
    if args.method == "base":
        model = MultitaskBERT(config)
    elif args.method == "smart":
        model = SmoothRegularizer(config)
    elif args.method == "dora":
        model = BERTWithDoRA(config)
    else:
        assert "Illegal method, please choose base, smart or dora."

    model = model.to(device)

    lr = args.lr
    # TODO: Choose the optimizer (AdamW or Bregman)
    optimizer = None
    if args.method == "smart":
        optimizer = Bregman(params=model.parameters(), lr=lr, total_steps=total_steps)
    elif args.method in ["base", "dora"]:
        optimizer = AdamW(model.parameters(), lr=lr)
    else:
        assert "Illegal method, please choose tbase, smart or dora."

    best_composite_score = 0

    if not os.path.exists(args.train_log):
        os.makedirs("./log")

    with open(args.train_log, "a", encoding='utf-8') as f:
        print(f"Training time: {time.asctime()}")
        f.write(f"Training time: {time.asctime()}")
        print(f"Training method: {args.method}")
        f.write(f"Training method: {args.method}")
    f.close()

    # Run for the specified number of epochs.
    for epoch in range(args.epochs):
        model.train()
        train_loss = 0
        num_batches = 0

        pbar = tqdm(range(train_iters), desc=f'train-epoch-{epoch} | loss_sst: -- | loss_para: -- | loss_sts: --',
                         disable=TQDM_DISABLE)
        for _ in pbar:
            # TODO: Multitask trainning for SST, PARA, STS task.
            sst_batch = next(sst_train_cycleloader)
            para_batch = next(para_train_cycleloader)
            sts_batch = next(sts_train_cycleloader)

            # SST
            sst_ids = sst_batch['token_ids'].to(device)
            sst_mask = sst_batch['attention_mask'].to(device)
            sst_labels = sst_batch['labels'].to(device)
            sst_logits = model.predict_sentiment(sst_ids, sst_mask)
            loss_sst = F.cross_entropy(sst_logits, sst_labels.view(-1))
            # para
            para_ids1 = para_batch['token_ids_1'].to(device)
            para_mask1 = para_batch['attention_mask_1'].to(device)
            para_ids2 = para_batch['token_ids_2'].to(device)
            para_mask2 = para_batch['attention_mask_2'].to(device)
            para_labels = para_batch['labels'].to(device).float()
            para_logits = model.predict_paraphrase(para_ids1, para_mask1,
                                                   para_ids2, para_mask2)
            loss_para = F.binary_cross_entropy_with_logits(para_logits, para_labels.unsqueeze(-1))
            # STS
            sts_ids1 = sts_batch['token_ids_1'].to(device)
            sts_mask1 = sts_batch['attention_mask_1'].to(device)
            sts_ids2 = sts_batch['token_ids_2'].to(device)
            sts_mask2 = sts_batch['attention_mask_2'].to(device)
            sts_scores = sts_batch['labels'].to(device).float()
            sts_logits = model.predict_similarity(sts_ids1, sts_mask1,
                                                   sts_ids2, sts_mask2)
            loss_sts = F.mse_loss(sts_logits, sts_scores.unsqueeze(-1))

            loss = loss_sst + loss_para + loss_sts

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            num_batches += 1

            pbar.set_description(
                f"train-epoch-{epoch} | loss_sst: {loss_sst.item():.3f} | loss_para: {loss_para.item():.3f} \
                | loss_sts: {loss_sts.item():.3f}"
            )
        pbar.close()

        train_loss = train_loss / num_batches

        dev_sst_acc, _, _, dev_para_acc, _, _, dev_sts_corr, _, _ = model_eval_multitask(
            sst_dev_dataloader, para_dev_dataloader, sts_dev_dataloader, model, device
        )
        train_acc, train_f1, *_ = model_eval_sst(sst_train_dataloader, model, device)
        dev_acc, dev_f1, *_ = model_eval_sst(sst_dev_dataloader, model, device)

        normalized_sts_corr = (dev_sts_corr + 1) / 2    # [-1, 1]归一化到[0, 1]
        composite_score = (
            0.5 * dev_sst_acc +
            0.25 * dev_para_acc +
            0.25 * normalized_sts_corr
        )
        if composite_score > best_composite_score:
            best_composite_score = dev_acc
            save_model(model, optimizer, args, config, args.filepath)

        log_str = f"""
        Epoch {epoch} Summary:
        Train Loss: {train_loss:.3f} | SST Train Acc: {train_acc:.3f}
        SST Dev Acc: {dev_sst_acc:.3f} | Quora Dev Acc: {dev_para_acc:.3f} | STS Dev Corr: {dev_sts_corr:.3f}
        Normalized STS Corr: {normalized_sts_corr:.3f} | Composite Score: {composite_score:.4f}
        Best Composite Score: {best_composite_score:.4f}
        """
        print(log_str)
        with open(args.train_log, 'a', encoding='utf-8') as f:
            f.write(log_str)
        f.close()


def test_multitask(args):
    """Test and save predictions on the dev and test sets of all three tasks."""
    with torch.no_grad():
        device = torch.device('cuda') if args.use_gpu else torch.device('cpu')
        saved = torch.load(args.filepath)
        config = saved['model_config']

        # TODO: Choose the model
        model = None
        if args.method == "base":
            model = MultitaskBERT(config)
        elif args.method == "smart":
            model = SmoothRegularizer(config)
        elif args.method == "dora":
            model = BERTWithDoRA(config)
        else:
            assert "Illegal method, please choose base, smart or dora."
        model.load_state_dict(saved['model'])
        model = model.to(device)
        print(f"Loaded model to test from {args.filepath}")

        sst_test_data, num_labels,para_test_data, sts_test_data = \
            load_multitask_data(args.sst_test,args.para_test, args.sts_test, split='test')

        sst_dev_data, num_labels,para_dev_data, sts_dev_data = \
            load_multitask_data(args.sst_dev,args.para_dev,args.sts_dev,split='dev')

        sst_test_data = SentenceClassificationTestDataset(sst_test_data, args)
        sst_dev_data = SentenceClassificationDataset(sst_dev_data, args)

        sst_test_dataloader = DataLoader(sst_test_data, shuffle=True, batch_size=args.batch_size,
                                         collate_fn=sst_test_data.collate_fn)
        sst_dev_dataloader = DataLoader(sst_dev_data, shuffle=False, batch_size=args.batch_size,
                                        collate_fn=sst_dev_data.collate_fn)

        para_test_data = SentencePairTestDataset(para_test_data, args)
        para_dev_data = SentencePairDataset(para_dev_data, args)

        para_test_dataloader = DataLoader(para_test_data, shuffle=True, batch_size=args.batch_size,
                                          collate_fn=para_test_data.collate_fn)
        para_dev_dataloader = DataLoader(para_dev_data, shuffle=False, batch_size=args.batch_size,
                                         collate_fn=para_dev_data.collate_fn)

        sts_test_data = SentencePairTestDataset(sts_test_data, args)
        sts_dev_data = SentencePairDataset(sts_dev_data, args, isRegression=True)

        sts_test_dataloader = DataLoader(sts_test_data, shuffle=True, batch_size=args.batch_size,
                                         collate_fn=sts_test_data.collate_fn)
        sts_dev_dataloader = DataLoader(sts_dev_data, shuffle=False, batch_size=args.batch_size,
                                        collate_fn=sts_dev_data.collate_fn)

        dev_sentiment_accuracy,dev_sst_y_pred, dev_sst_sent_ids, \
            dev_paraphrase_accuracy, dev_para_y_pred, dev_para_sent_ids, \
            dev_sts_corr, dev_sts_y_pred, dev_sts_sent_ids = model_eval_multitask(sst_dev_dataloader,
                                                                    para_dev_dataloader,
                                                                    sts_dev_dataloader, model, device)

        test_sst_y_pred, \
            test_sst_sent_ids, test_para_y_pred, test_para_sent_ids, test_sts_y_pred, test_sts_sent_ids = \
                model_eval_test_multitask(sst_test_dataloader,
                                          para_test_dataloader,
                                          sts_test_dataloader, model, device)

        with open(args.sst_dev_out, "w+") as f:
            print(f"dev sentiment acc :: {dev_sentiment_accuracy :.3f}")
            f.write(f"id \t Predicted_Sentiment \n")
            for p, s in zip(dev_sst_sent_ids, dev_sst_y_pred):
                f.write(f"{p} , {s} \n")

        with open(args.sst_test_out, "w+") as f:
            f.write(f"id \t Predicted_Sentiment \n")
            for p, s in zip(test_sst_sent_ids, test_sst_y_pred):
                f.write(f"{p} , {s} \n")

        with open(args.para_dev_out, "w+") as f:
            print(f"dev paraphrase acc :: {dev_paraphrase_accuracy :.3f}")
            f.write(f"id \t Predicted_Is_Paraphrase \n")
            for p, s in zip(dev_para_sent_ids, dev_para_y_pred):
                f.write(f"{p} , {s} \n")

        with open(args.para_test_out, "w+") as f:
            f.write(f"id \t Predicted_Is_Paraphrase \n")
            for p, s in zip(test_para_sent_ids, test_para_y_pred):
                f.write(f"{p} , {s} \n")

        with open(args.sts_dev_out, "w+") as f:
            print(f"dev sts corr :: {dev_sts_corr :.3f}")
            f.write(f"id \t Predicted_Similiary \n")
            for p, s in zip(dev_sts_sent_ids, dev_sts_y_pred):
                f.write(f"{p} , {s} \n")

        with open(args.sts_test_out, "w+") as f:
            f.write(f"id \t Predicted_Similiary \n")
            for p, s in zip(test_sts_sent_ids, test_sts_y_pred):
                f.write(f"{p} , {s} \n")


def get_args():
    parser = argparse.ArgumentParser()
    # sentiment classify
    parser.add_argument("--sst_train", type=str, default="data/ids-sst-train.csv")
    parser.add_argument("--sst_dev", type=str, default="data/ids-sst-dev.csv")
    parser.add_argument("--sst_test", type=str, default="data/ids-sst-test-student.csv")

    # paraphrase detection
    parser.add_argument("--para_train", type=str, default="data/quora-train.csv")
    parser.add_argument("--para_dev", type=str, default="data/quora-dev.csv")
    parser.add_argument("--para_test", type=str, default="data/quora-test-student.csv")

    # semantic textual similarity
    parser.add_argument("--sts_train", type=str, default="data/sts-train.csv")
    parser.add_argument("--sts_dev", type=str, default="data/sts-dev.csv")
    parser.add_argument("--sts_test", type=str, default="data/sts-test-student.csv")

    parser.add_argument("--seed", type=int, default=11711)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--fine-tune-mode", type=str,
                        help='last-linear-layer: the BERT parameters are frozen and the task specific head parameters are updated; full-model: BERT parameters are updated as well',
                        choices=('last-linear-layer', 'full-model'), default="last-linear-layer")
    parser.add_argument("--use_gpu", action='store_true')

    parser.add_argument("--sst_dev_out", type=str, default="predictions/sst-dev-output.csv")
    parser.add_argument("--sst_test_out", type=str, default="predictions/sst-test-output.csv")

    parser.add_argument("--para_dev_out", type=str, default="predictions/para-dev-output.csv")
    parser.add_argument("--para_test_out", type=str, default="predictions/para-test-output.csv")

    parser.add_argument("--sts_dev_out", type=str, default="predictions/sts-dev-output.csv")
    parser.add_argument("--sts_test_out", type=str, default="predictions/sts-test-output.csv")

    # TODO: Training Logs
    parser.add_argument("--train_log", type=str, default="log/log.txt")

    parser.add_argument("--batch_size", help='sst: 64, cfimdb: 8 can fit a 12GB GPU', type=int, default=8)
    parser.add_argument("--hidden_dropout_prob", type=float, default=0.3)
    parser.add_argument("--lr", type=float, help="learning rate", default=1e-5)

    # TODO: Training method
    parser.add_argument("--method", type=str, help="choose base, smart or dora", default="base")

    args = parser.parse_args()
    return args


if __name__ == "__main__":
    args = get_args()
    args.filepath = f'{args.fine_tune_mode}-{args.epochs}-{args.lr}-multitask.pt' # Save path.
    seed_everything(args.seed)  # Fix the seed for reproducibility.
    train_multitask(args)
    test_multitask(args)
