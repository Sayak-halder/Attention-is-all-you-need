import torch 
import torch.nn as nn
from torch.utils.data import DataLoader,Dataset
from model.transformer import Transformer
from data.dummy_data import DummyTranslationDataset
from config import Config

def collate_fn(batch):
    srcs,trgs=zip(*batch)
    srcs=torch.nn.utils.rnn.pad_sequence(srcs,padding_value=Config.PAD_IDX)
    trgs=torch.nn.utils.rnn.pad_sequence(trgs,padding_value=Config.PAD_IDX)
    return srcs.t(),trgs.t()

def main():
    device=torch.device(Config.DEVICE)
    train_data=DummyTranslationDataset(
        num_samples=20,
        seq_len=torch.randint(3,Config.MAX_LENGTH,()).item(),
        vocab_size=Config.SRC_VOCAB_SIZE
    )

    train_loader=DataLoader(
        train_data,
        batch_size=Config.BATCH_SIZE,
        collate_fn=collate_fn
    )

    model=Transformer(
        src_vocab_size=Config.SRC_VOCAB_SIZE,
        trg_vocab_size=Config.TRG_VOCAB_SIZE,
        src_pad_idx=Config.PAD_IDX,
        trg_pad_idx=Config.PAD_IDX,
        embed_size=Config.EMBED_SIZE,
        num_layers=Config.NUM_LAYERS,
        forward_expansion=Config.FORWARD_EXPANSION,
        heads=Config.HEADS,
        dropout=Config.DROPOUT,
        device=device,
        max_length=Config.MAX_LENGTH
    ).to(device)

    criterion=nn.CrossEntropyLoss(ignore_index=Config.PAD_IDX)
    optimizer=torch.optim.Adam(model.parameters(),lr=Config.LEARNING_RATE)

    for epoch in range(Config.EPOCHS):
        total_loss=0
        for src,trg in train_loader:
            src,trg=src.to(device),trg.to(device)
            optimizer.zero_grad()

            output=model(src,trg[:,:-1])

            loss=criterion(
                output.reshape(-1,Config.TRG_VOCAB_SIZE),
                trg[:,:-1].reshape(-1)
            )

            loss.backward()

            optimizer.step()

            total_loss+=loss.item()
        
        print(f"Epoch [{epoch+1}/{Config.EPOCHS}], Loss: {total_loss/len(train_loader)}")


if __name__=="__main__":
    main()