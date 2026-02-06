import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm
from pathlib import Path
from torch.utils.tensorboard import SummaryWriter
import torchmetrics

# Import model, dataset, and configuration utilities
from model import build_transformer
from dataset import BilingualDataset, causal_mask
from config import get_config, get_weights_file_path, latest_weights_file_path
from datasets import load_dataset
from tokenizers import Tokenizer

# Function to decode greedily
def greedy_decode(model, source, source_mask, tokenizer_src, tokenizer_tgt, max_len, device):
    sos_idx = tokenizer_tgt.token_to_id('[SOS]')
    eos_idx = tokenizer_tgt.token_to_id('[EOS]')

    encoder_output = model.encode(source, source_mask)
    decoder_input = torch.full((source.size(0), 1), sos_idx, dtype=torch.long, device=device)

    while decoder_input.size(1) < max_len:
        seq_len = decoder_input.size(1)
        decoder_mask = torch.tril(torch.ones((seq_len, seq_len), device=device)).unsqueeze(0).unsqueeze(0)
        out = model.decode(encoder_output, source_mask, decoder_input, decoder_mask)
        logits = model.project(out[:, -1])  # Last time step's logits
        next_word = logits.argmax(dim=-1, keepdim=True)
        decoder_input = torch.cat([decoder_input, next_word], dim=1)

        if (next_word == eos_idx).all():
            break

    return decoder_input

# Function to validate the model
def run_validation(model, validation_ds, tokenizer_src, tokenizer_tgt, max_len, device, writer, global_step):
    model.eval()
    predicted, expected = [], []

    with torch.no_grad():
        for batch in validation_ds:
            encoder_input = batch["encoder_input"].to(device)
            encoder_mask = batch["encoder_mask"].to(device)

            model_out = greedy_decode(model, encoder_input, encoder_mask, tokenizer_src, tokenizer_tgt, max_len, device)
            source_text = batch["src_text"][0]
            target_text = batch["tgt_text"][0]
            predicted_text = tokenizer_tgt.decode(model_out[0].tolist())

            predicted.append(predicted_text)
            expected.append(target_text)

    # Calculate metrics
    cer_metric = torchmetrics.CharErrorRate()
    cer = cer_metric(predicted, expected)
    writer.add_scalar('validation/cer', cer, global_step)

    wer_metric = torchmetrics.WordErrorRate()
    wer = wer_metric(predicted, expected)
    writer.add_scalar('validation/wer', wer, global_step)

    bleu_metric = torchmetrics.BLEUScore()
    bleu = bleu_metric(predicted, expected)
    writer.add_scalar('validation/bleu', bleu, global_step)

# Load datasets and tokenizers
def get_ds(config):
    raw_ds = load_dataset(f"{config['datasource']}", f"{config['lang_src']}-{config['lang_tgt']}", split='train')
    tokenizer_src = Tokenizer.from_file(config['tokenizer_file'].format(config['lang_src']))
    tokenizer_tgt = Tokenizer.from_file(config['tokenizer_file'].format(config['lang_tgt']))

    train_size = int(0.9 * len(raw_ds))
    val_size = len(raw_ds) - train_size
    train_ds_raw, val_ds_raw = random_split(raw_ds, [train_size, val_size])

    train_ds = BilingualDataset(train_ds_raw, tokenizer_src, tokenizer_tgt, config['lang_src'], config['lang_tgt'], config['seq_len'])
    val_ds = BilingualDataset(val_ds_raw, tokenizer_src, tokenizer_tgt, config['lang_src'], config['lang_tgt'], config['seq_len'])

    train_dl = DataLoader(train_ds, batch_size=config['batch_size'], shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=1)

    return train_dl, val_dl, tokenizer_src, tokenizer_tgt

# Build and train the model
def train_model(config):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    train_dataloader, val_dataloader, tokenizer_src, tokenizer_tgt = get_ds(config)
    model = build_transformer(tokenizer_src.get_vocab_size(), tokenizer_tgt.get_vocab_size(), config["seq_len"], config["seq_len"], d_model=config["d_model"]).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
    loss_fn = nn.CrossEntropyLoss(ignore_index=tokenizer_src.token_to_id("[PAD]"), label_smoothing=0.1).to(device)
    writer = SummaryWriter(config["experiment_name"])

    # Preload model if specified
    initial_epoch = 0
    if config["preload"]:
        weights_path = latest_weights_file_path(config) if config["preload"] == "latest" else get_weights_file_path(config, config["preload"])
        if weights_path:
            print(f"Loading model from {weights_path}")
            state = torch.load(weights_path)
            model.load_state_dict(state["model_state_dict"])
            optimizer.load_state_dict(state["optimizer_state_dict"])
            initial_epoch = state["epoch"] + 1

    for epoch in range(initial_epoch, config["num_epochs"]):
        model.train()
        batch_iterator = tqdm(train_dataloader, desc=f"Epoch {epoch}")
        for batch in batch_iterator:
            encoder_input = batch["encoder_input"].to(device)
            decoder_input = batch["decoder_input"].to(device)
            encoder_mask = batch["encoder_mask"].to(device)
            decoder_mask = batch["decoder_mask"].to(device)
            labels = batch["label"].to(device)

            encoder_output = model.encode(encoder_input, encoder_mask)
            decoder_output = model.decode(encoder_output, encoder_mask, decoder_input, decoder_mask)
            proj_output = model.project(decoder_output)

            loss = loss_fn(proj_output.view(-1, tokenizer_tgt.get_vocab_size()), labels.view(-1))
            batch_iterator.set_postfix(loss=f"{loss.item():.4f}")

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        # Validation at the end of epoch
        run_validation(model, val_dataloader, tokenizer_src, tokenizer_tgt, config["seq_len"], device, writer, epoch)

        # Save the model
        save_path = get_weights_file_path(config, f"{epoch:02d}")
        torch.save({"epoch": epoch, "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict()}, save_path)

if __name__ == "__main__":
    config = get_config()
    train_model(config)
