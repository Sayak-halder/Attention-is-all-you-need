# Transformer for Sequence-to-Sequence Learning 

## 📖 Overview
This project implements a complete **Transformer model** from scratch using PyTorch, following the original "Attention Is All You Need" architecture [1]. Designed for sequence-to-sequence tasks (like machine translation), it features multi-head attention, positional encoding, and encoder-decoder structure with residual connections.

## 🧠 Key Features
- 🧩 **Full Transformer implementation** (Encoder + Decoder)
- 👀 **Multi-head self-attention** mechanism
- 📍 **Positional embeddings** for sequence order
- 🏗️ **Modular architecture** (separate blocks for attention, FFN)
- 🛠️ **Masking support** (padding + look-ahead)
- ⚡ **GPU-accelerated** training

## 🏗️ Architecture Breakdown

### 🔍 Encoder Path
```mermaid
graph TD
    A[Input] --> B[Token Embedding]
    B --> C[+ Positional Encoding]
    C --> D[Dropout]
    D --> E[Repeat N Layers]
    E --> F[MultiHead Attention]
    F --> G[Add & Norm]
    G --> H[Feed Forward]
    H --> I[Add & Norm]
```

### 🧮 Decoder Path
```mermaid
graph TD
    A[Input] --> B[Token Embedding]
    B --> C[+ Positional Encoding]
    C --> D[Dropout]
    D --> E[Repeat N Layers]
    E --> F[Masked MultiHead Attention]
    F --> G[Add & Norm]
    G --> H[Encoder-Decoder Attention]
    H --> I[Add & Norm]
    I --> J[Feed Forward]
    J --> K[Add & Norm]
    K --> L[Linear Projection]
```

## ⚙️ Configuration (config.py)
| Parameter            | Value     |
|----------------------|-----------|
| Embedding Size       | 128       |
| Number of Layers     | 2         |
| Attention Heads      | 4         |
| Feed Forward Dim     | 512       |
| Dropout Rate         | 0.1       |
| Batch Size           | 4         |
| Learning Rate        | 0.001     |
| Epochs              | 50        |

## 🚀 Training Pipeline
1. **Data Preparation**:
   - Dummy parallel corpus generation
   - Dynamic padding and batching
   - Source/target masking

2. **Model Components**:
   ```python
   transformer = Transformer(
       src_vocab_size=20,
       trg_vocab_size=20,
       embed_size=128,
       num_layers=2,
       heads=4,
       ...
   )
   ```

3. **Training Loop**:
   - Teacher forcing with right-shifted targets
   - Cross-entropy loss (ignoring padding)
   - Adam optimizer

## 📚 References
1. Vaswani, A., et al. (2017). [Attention Is All You Need](https://arxiv.org/abs/1706.03762). *NeurIPS*.
2. The Illustrated Transformer [Blog Post](https://jalammar.github.io/illustrated-transformer/)
3. YouTube Video [Aladdin Persson](https://www.youtube.com/@AladdinPersson)
