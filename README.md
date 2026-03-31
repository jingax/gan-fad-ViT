# Token Expansion for Vision Transformers

This project implements **Token Expansion**, a method to **adaptively increase token capacity** in Vision Transformers by expanding selected tokens during inference/training.

The goal is to start with a **coarse model (ViT-B/32)** and selectively increase resolution/capacity to approach the performance of **smaller patch models (ViT-B/16)** without incurring full computational cost.

---

## 🚀 Key Idea

Instead of using uniformly small patches:

```
ViT-B/32 → coarse tokens
ViT-B/16 → many tokens (expensive)
```

We do:

```
ViT-B/32 → selectively expand important tokens → adaptive resolution
```

---

## 🧠 Method Overview

At selected transformer layers:

1. Use **CLS attention** to identify important tokens
2. Select top-`r` tokens
3. Expand each token into `s` tokens using:

```
t_i^j = x_i + MLP_j(x_i) + slot_j
```

4. Apply **diversity regularization** to prevent collapse
5. Continue forward pass

---

## 📦 Features

* ✅ Hugging Face ViT backbone
* ✅ True attention reuse (no recomputation)
* ✅ Mid-block insertion (Attention → Expansion → FFN)
* ✅ Optional token attribution tracking
* ✅ Modular injection (LoRA-style API)
* ✅ FLOPs + accuracy evaluation

---

## 📁 Project Structure

```
.
├── token_expansion.py   # core module (adapter + wrapper)
├── train.py             # training script (CIFAR-100)
├── eval.py              # evaluation + FLOPs
├── model_expansion.pt   # saved model (after training)
├── data/                # dataset folder
└── README.md
```

---

## ⚙️ Installation

```bash
pip install -r requirements.txt
```

---

## 🏋️ Training

```bash
python train.py
```

* Trains on CIFAR-100
* Freezes backbone
* Trains only expansion modules

---

## 📊 Evaluation

```bash
python eval.py
```

Outputs:

* Accuracy
* FLOPs
* Parameter count

---

## 🔧 Configuration

Inside scripts:

```python
config = ExpansionConfig(
    target_layers=[6],
    r=8,          # number of tokens to expand
    s=2,          # expansion factor
    alpha=0.01,   # diversity loss weight
)
```

---

## 📈 Expected Behavior

| Model           | Tokens | Accuracy    | Compute   |
| --------------- | ------ | ----------- | --------- |
| ViT-B/32        | Low    | Lower       | Cheap     |
| ViT-B/16        | High   | Higher      | Expensive |
| Token Expansion | Medium | Competitive | Efficient |

---

## 🔬 Research Insights

* Token expansion increases **representational capacity**
* CLS attention is an effective **selection signal**
* Diversity loss prevents **token collapse**
* Adaptive token count is more efficient than uniform scaling

---

## ⚠️ Notes

* CLS token is **never expanded**
* Expansion happens **after attention, before FFN**
* Optional scaling (`1/√s`) can stabilize training

---

## 🚀 Future Work

* Adaptive `r` (dynamic token budget)
* Merge + split hybrid models
* Better token selection (entropy / learned scoring)
* Visualization of token importance
* ImageNet-scale experiments

---

## 🧑‍💻 Example Usage

```python
from transformers import ViTForImageClassification
from token_expansion import inject_token_expansion, ExpansionConfig

model = ViTForImageClassification.from_pretrained(
    "google/vit-base-patch32-224"
)

config = ExpansionConfig(
    target_layers=[6],
    r=8,
    s=2,
    alpha=0.01
)

model = inject_token_expansion(model, config)
```

---

## 📜 License

MIT License
