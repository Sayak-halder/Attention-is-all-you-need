import torch

class Config:
    SRC_VOCAB_SIZE = 20
    TRG_VOCAB_SIZE = 20
    PAD_IDX = 0
    EMBED_SIZE = 128
    NUM_LAYERS = 2
    HEADS = 4
    FORWARD_EXPANSION = 4
    DROPOUT = 0.1
    MAX_LENGTH = 10
    BATCH_SIZE = 4
    LEARNING_RATE = 0.001
    EPOCHS = 50
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"