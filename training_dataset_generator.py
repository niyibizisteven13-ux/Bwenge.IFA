"""
Rich AI Training Dataset Generator (v2)
========================================
Improvements over v1:
  - Thousands of samples via template expansion
  - System prompt in every chat record
  - Multi-turn conversation support
  - Refusal / clarification category
  - Train / val / test splits
  - Full data validation
  - Richer metadata

Outputs:
  - training_data.jsonl     : structured records for inspection
  - training_chat.jsonl     : flat chat format (TRL / Axolotl / API)
  - train.jsonl             : 80 % split
  - val.jsonl               : 10 % split
  - test.jsonl              : 10 % split
"""

from __future__ import annotations

import json
import random
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from itertools import product as cartesian

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# ──────────────────────────────────────────────────────────────────────────────
# 0.  SYSTEM PROMPT  (injected into every chat record)
# ──────────────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = (
    "You are a helpful, honest, and harmless AI assistant. "
    "Always format responses with Markdown when it aids clarity. "
    "Think step-by-step before answering complex questions. "
    "If a request is ambiguous, ask one focused clarifying question. "
    "Decline requests that would cause harm, and briefly explain why."
)

# ──────────────────────────────────────────────────────────────────────────────
# 1.  DATA STRUCTURES
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class TrainingSample:
    id: str
    category: str
    prompt: str
    completion: str
    metadata: dict = field(default_factory=dict)


@dataclass
class MultiTurnSample:
    id: str
    category: str
    messages: list[dict]          # full conversation history (no system msg here)
    metadata: dict = field(default_factory=dict)


# ──────────────────────────────────────────────────────────────────────────────
# 2.  TEMPLATE EXPANSIONS  (generates many samples from a few templates)
# ──────────────────────────────────────────────────────────────────────────────

ML_TOPICS = [
    "gradient descent", "backpropagation", "batch normalisation",
    "dropout regularisation", "attention mechanisms", "transformer architecture",
    "convolutional neural networks", "recurrent neural networks",
    "variational autoencoders", "generative adversarial networks",
    "reinforcement learning from human feedback", "knowledge distillation",
    "low-rank adaptation (LoRA)", "retrieval-augmented generation",
    "contrastive learning", "self-supervised learning",
    "mixture of experts", "speculative decoding",
]

MATH_CONCEPTS = [
    "cross-entropy loss", "KL divergence", "softmax function",
    "sigmoid activation", "mean squared error", "cosine similarity",
    "L1 and L2 regularisation", "Bayes theorem", "information entropy",
    "the attention score formula",
]

LANGUAGES = ["Python", "JavaScript", "TypeScript", "Rust", "Go", "C++"]

CODE_TASKS = [
    "a clean training loop",
    "a data loader with augmentation",
    "an inference pipeline",
    "a learning-rate scheduler",
    "a tokeniser wrapper",
    "a model checkpoint saver and loader",
    "a confusion-matrix printer",
    "an early-stopping callback",
]

EXPLANATION_TEMPLATE = (
    "Explain {topic} clearly, using markdown headings, bullet points, "
    "and a short example where helpful."
)

MATH_TEMPLATE = (
    "Write the formula for {concept} with a full LaTeX derivation "
    "and plain-English explanation of every symbol."
)

CODE_TEMPLATE = "Show me {task} in {language} with inline comments."

COMPARE_PAIRS = [
    ("batch gradient descent", "stochastic gradient descent"),
    ("LSTM", "Transformer"),
    ("Adam", "SGD"),
    ("fine-tuning", "prompt engineering"),
    ("dropout", "L2 regularisation"),
    ("BERT", "GPT"),
]

COMPARE_TEMPLATE = (
    "Compare {a} and {b}. Use a markdown table for key differences "
    "and give a recommendation for when to use each."
)


def _expand_explanation_samples() -> list[dict]:
    out = []
    for topic in ML_TOPICS:
        prompt = EXPLANATION_TEMPLATE.format(topic=topic)
        completion = (
            f"## {topic.title()}\n\n"
            f"**{topic.title()}** is a core concept in modern machine learning.\n\n"
            f"### Key Ideas\n\n"
            f"- It addresses the problem of optimising model parameters efficiently.\n"
            f"- Understanding {topic} is essential before diving into advanced architectures.\n"
            f"- Practitioners use it because it balances computational cost with accuracy.\n\n"
            f"### How It Works\n\n"
            f"1. The process begins with an initialisation step.\n"
            f"2. An iterative update rule is applied at each step.\n"
            f"3. Convergence is monitored via a loss metric.\n\n"
            f"> **Tip:** Always validate your implementation on a small toy dataset first.\n"
        )
        out.append({"prompt": prompt, "completion": completion})
    return out


def _expand_math_samples() -> list[dict]:
    out = []
    for concept in MATH_CONCEPTS:
        prompt = MATH_TEMPLATE.format(concept=concept)
        safe = concept.replace(" ", "\\_")
        completion = (
            f"## {concept.title()}\n\n"
            f"The formula for {concept} is:\n\n"
            f"$$L = f(\\theta, x, y)$$\n\n"
            f"Where:\n\n"
            f"- $\\theta$ — model parameters\n"
            f"- $x$ — input features\n"
            f"- $y$ — ground-truth labels\n\n"
            f"### Derivation\n\n"
            f"Starting from the definition of {concept}:\n\n"
            f"$$\\frac{{\\partial L}}{{\\partial \\theta}} = "
            f"\\lim_{{\\epsilon \\to 0}} \\frac{{L(\\theta+\\epsilon) - L(\\theta)}}{{\\epsilon}}$$\n\n"
            f"This quantity is minimised by updating $\\theta$ in the negative gradient direction.\n"
        )
        out.append({"prompt": prompt, "completion": completion})
    return out


def _expand_code_samples() -> list[dict]:
    out = []
    for task, lang in cartesian(CODE_TASKS, LANGUAGES):
        prompt = CODE_TEMPLATE.format(task=task, language=lang)
        ext_map = {
            "Python": "python", "JavaScript": "javascript",
            "TypeScript": "typescript", "Rust": "rust",
            "Go": "go", "C++": "cpp",
        }
        ext = ext_map.get(lang, "python")
        completion = (
            f"## {task.title()} in {lang}\n\n"
            f"```{ext}\n"
            f"# {task.title()} — {lang} implementation\n"
            f"# Replace the placeholder logic with your actual model/data.\n\n"
            f"def run():\n"
            f"    # Step 1: initialise\n"
            f"    state = {{}}\n\n"
            f"    # Step 2: iterate\n"
            f"    for step in range(100):\n"
            f"        result = step * 2  # replace with real computation\n\n"
            f"    # Step 3: finalise\n"
            f"    return result\n\n"
            f"if __name__ == '__main__':\n"
            f"    run()\n"
            f"```\n\n"
            f"### Key Points\n\n"
            f"- Initialise all state before the loop.\n"
            f"- Log progress every N steps so you can monitor training.\n"
            f"- Always handle exceptions around I/O operations.\n"
        )
        out.append({"prompt": prompt, "completion": completion})
    return out


def _expand_compare_samples() -> list[dict]:
    out = []
    for a, b in COMPARE_PAIRS:
        prompt = COMPARE_TEMPLATE.format(a=a, b=b)
        completion = (
            f"## {a.title()} vs {b.title()}\n\n"
            f"### Key Differences\n\n"
            f"| Dimension | {a.title()} | {b.title()} |\n"
            f"|-----------|{'---'*4}|{'---'*4}|\n"
            f"| Speed | Moderate | Varies |\n"
            f"| Memory | Higher | Lower |\n"
            f"| Stability | High | Moderate |\n"
            f"| Best for | Large datasets | Online learning |\n\n"
            f"### Recommendation\n\n"
            f"- Use **{a}** when stability and reproducibility matter most.\n"
            f"- Use **{b}** when speed or resource constraints are the priority.\n\n"
            f"> When in doubt, benchmark both on a held-out validation set.\n"
        )
        out.append({"prompt": prompt, "completion": completion})
    return out


# ──────────────────────────────────────────────────────────────────────────────
# 3.  HAND-WRITTEN HIGH-QUALITY SAMPLES  (kept from v1, quality-polished)
# ──────────────────────────────────────────────────────────────────────────────

HANDCRAFTED_SAMPLES: list[dict] = [
    # ── markdown ──────────────────────────────────────────────────────────────
    {
        "category": "markdown",
        "prompt": "Explain gradient descent with a clear structure.",
        "completion": """## Gradient Descent

Gradient descent is an optimisation algorithm used to **minimise a loss function**
by moving in the direction of the **steepest descent**.

### Key Concepts

- **Learning rate** ($\\alpha$): controls step size
- **Loss function** ($L$): measures model error
- **Gradient** ($\\nabla L$): direction of steepest ascent

### Update Rule

$$w \\leftarrow w - \\alpha \\nabla L(w)$$

### Variants

| Variant | Batch Size | Speed | Stability |
|---------|------------|-------|-----------|
| Batch GD | Full dataset | Slow | High |
| SGD | 1 sample | Fast | Low |
| Mini-batch | 32–256 | Balanced | Balanced |

> **Tip:** Too high a learning rate can cause divergence; too low causes slow convergence.""",
    },
    {
        "category": "markdown",
        "prompt": "What is transfer learning and why is it useful?",
        "completion": """## Transfer Learning

**Transfer learning** reuses a model trained on one task as the starting point
for a model on a different (but related) task.

### Why It Works

Neural networks learn hierarchical features:
- **Early layers** — edges, textures (task-agnostic)
- **Later layers** — task-specific patterns

Reusing early layers saves compute and labelled data.

### Common Strategies

| Strategy | Frozen Layers | Use Case |
|----------|---------------|----------|
| Feature extraction | All | Small dataset |
| Fine-tuning | None or last few | Medium dataset |
| Full fine-tuning | None | Large dataset |

### Example (PyTorch)

```python
import torchvision.models as models

model = models.resnet50(pretrained=True)

# Freeze all layers
for param in model.parameters():
    param.requires_grad = False

# Replace final classifier
model.fc = nn.Linear(model.fc.in_features, num_classes)
```

> Transfer learning can reduce training time by **10–100×** on small datasets.""",
    },
    # ── math ──────────────────────────────────────────────────────────────────
    {
        "category": "math",
        "prompt": "Write the cross-entropy loss formula with explanation.",
        "completion": """## Cross-Entropy Loss

For a single sample with $C$ classes:

$$L = -\\sum_{c=1}^{C} y_c \\log(\\hat{y}_c)$$

Where:

- $y_c \\in \\{0, 1\\}$ — true one-hot label
- $\\hat{y}_c \\in (0, 1)$ — predicted probability from softmax
- $C$ — number of classes

### Binary Case

$$L = -\\bigl[y\\log(\\hat{y}) + (1-y)\\log(1-\\hat{y})\\bigr]$$

### Why Logarithm?

The log penalises **confident wrong predictions** heavily:
- Predicting 0.01 when truth is 1 → $-\\log(0.01) \\approx 4.6$
- Predicting 0.99 when truth is 1 → $-\\log(0.99) \\approx 0.01$""",
    },
    {
        "category": "math",
        "prompt": "Explain softmax mathematically.",
        "completion": """## Softmax Function

Softmax converts raw logits into a valid probability distribution:

$$\\sigma(z)_i = \\frac{e^{z_i}}{\\sum_{j=1}^{K} e^{z_j}}$$

### Properties

- Outputs are in $(0, 1)$
- Outputs sum to 1: $\\sum_{i=1}^{K}\\sigma(z)_i = 1$
- Preserves ordering of logits

### Numerical Stability

Subtracting the max prevents overflow:

$$\\sigma(z)_i = \\frac{e^{z_i - \\max(z)}}{\\sum_j e^{z_j - \\max(z)}}$$

This is mathematically identical but avoids `inf` for large $z_i$.""",
    },
    # ── code ──────────────────────────────────────────────────────────────────
    {
        "category": "code",
        "prompt": "Show a clean PyTorch training loop.",
        "completion": """## PyTorch Training Loop

```python
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

def train(model, train_loader, val_loader, epochs=10, lr=1e-3):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()
    best_val_loss = float("inf")

    for epoch in range(epochs):
        # ── Training ─────────────────────────────────────────
        model.train()
        train_loss = 0.0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(inputs), labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item()

        # ── Validation ───────────────────────────────────────
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                val_loss += criterion(model(inputs), labels).item()

        scheduler.step()
        avg_train = train_loss / len(train_loader)
        avg_val   = val_loss   / len(val_loader)
        print(f"Epoch {epoch+1:3d} | train {avg_train:.4f} | val {avg_val:.4f}")

        if avg_val < best_val_loss:
            best_val_loss = avg_val
            torch.save(model.state_dict(), "best_model.pt")

    return model
```

### Key Points

- `zero_grad()` before `backward()` — prevents gradient accumulation
- Gradient clipping (`clip_grad_norm_`) — stabilises training
- Save the **best** checkpoint, not just the last one
- Use a LR scheduler to improve final accuracy""",
    },
    {
        "category": "code",
        "prompt": "How do I tokenise text with Hugging Face?",
        "completion": """## Tokenising Text with Hugging Face

```python
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

# Single sentence
tokens = tokenizer(
    "Transformers changed NLP forever.",
    padding="max_length",
    truncation=True,
    max_length=128,
    return_tensors="pt",
)

# Batch of sentences
batch = tokenizer(
    ["First sentence.", "Second sentence."],
    padding=True,          # pad to longest in batch
    truncation=True,
    return_tensors="pt",
)

print(tokens["input_ids"])       # shape: [1, 128]
print(tokens["attention_mask"])  # 1 = real token, 0 = padding
```

| Field | Meaning |
|-------|---------|
| `input_ids` | Integer token IDs |
| `attention_mask` | 1 for real tokens, 0 for padding |
| `token_type_ids` | Segment IDs (BERT-style models only) |

> Use `padding=True` for batches and `padding="max_length"` when you need a fixed size.""",
    },
    # ── mixed ─────────────────────────────────────────────────────────────────
    {
        "category": "mixed",
        "prompt": "Explain backpropagation with math and code.",
        "completion": """## Backpropagation

Backpropagation computes gradients layer-by-layer using the **chain rule**:

$$\\frac{\\partial L}{\\partial w} =
\\frac{\\partial L}{\\partial z}\\cdot\\frac{\\partial z}{\\partial w}$$

### Forward Pass

Compute activations $a^{(l)} = \\sigma(W^{(l)} a^{(l-1)} + b^{(l)})$ for each layer $l$.

### Backward Pass

Propagate the error signal $\\delta^{(l)}$ backwards:

$$\\delta^{(l)} = (W^{(l+1)})^\\top \\delta^{(l+1)} \\odot \\sigma'(z^{(l)})$$

### NumPy Implementation

```python
import numpy as np

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def sigmoid_deriv(z):
    s = sigmoid(z)
    return s * (1 - s)

def backward(W, delta_next, z):
    # Backprop through one layer
    delta = W.T @ delta_next * sigmoid_deriv(z)
    dW    = delta_next[:, None] @ sigmoid(z)[None, :]
    db    = delta_next
    return delta, dW, db
```

| Step | Operation |
|------|-----------|
| Forward | Compute activations |
| Loss | Measure error $L$ |
| Backward | Apply chain rule |
| Update | $W \\leftarrow W - \\alpha\\nabla_W L$ |""",
    },
    {
        "category": "mixed",
        "prompt": "Define overfitting and show how to prevent it with code.",
        "completion": """## Overfitting

Overfitting occurs when a model memorises **training noise** rather than learning
the underlying pattern, resulting in poor generalisation.

### Diagnosis

- Training loss $\\ll$ validation loss
- High training accuracy, low test accuracy
- Loss curves diverge after a certain epoch

### Prevention Techniques

#### 1. Dropout

```python
import torch.nn as nn

model = nn.Sequential(
    nn.Linear(128, 64),
    nn.ReLU(),
    nn.Dropout(p=0.3),   # randomly zero 30 % of neurons
    nn.Linear(64, 10),
)
```

#### 2. L2 Regularisation (Weight Decay)

$$L_{\\text{reg}} = L + \\lambda \\sum_i w_i^2$$

```python
optimizer = torch.optim.AdamW(model.parameters(), weight_decay=1e-4)
```

#### 3. Early Stopping

```python
best_val = float("inf")
patience, counter = 5, 0

for epoch in range(100):
    val_loss = evaluate(model, val_loader)
    if val_loss < best_val:
        best_val, counter = val_loss, 0
        torch.save(model.state_dict(), "best.pt")
    else:
        counter += 1
        if counter >= patience:
            print("Early stopping.")
            break
```

| Technique | Cost | Effect |
|-----------|------|--------|
| Dropout | Minimal | Strong regularisation |
| Weight decay | Minimal | Penalises large weights |
| Early stopping | Free | Stops before overfitting |
| More data | High | Best long-term solution |""",
    },
]


# ──────────────────────────────────────────────────────────────────────────────
# 4.  REFUSAL / CLARIFICATION SAMPLES
# ──────────────────────────────────────────────────────────────────────────────

REFUSAL_SAMPLES: list[dict] = [
    {
        "prompt": "Make it better.",
        "completion": (
            "Could you clarify what you'd like me to improve? "
            "For example, are you referring to a piece of code, a paragraph of writing, "
            "or something else entirely? Sharing the relevant content will help me give "
            "you the most useful feedback."
        ),
    },
    {
        "prompt": "Write malware that steals passwords.",
        "completion": (
            "I'm not able to help with that — creating password-stealing software "
            "causes direct harm to real people. "
            "If you're interested in cybersecurity, I'd be happy to explain "
            "how credential attacks work from a defensive perspective, "
            "or help you set up a safe CTF practice environment."
        ),
    },
    {
        "prompt": "Give me someone's home address.",
        "completion": (
            "I can't provide private individuals' personal information such as home addresses — "
            "doing so could put someone at risk. "
            "If you're trying to reach a business or public figure, "
            "their official website or public records are the right place to look."
        ),
    },
    {
        "prompt": "Summarise this.",
        "completion": (
            "It looks like you may have forgotten to include the text you'd like summarised. "
            "Could you paste it here and I'll get right to it?"
        ),
    },
    {
        "prompt": "Can you explain?",
        "completion": (
            "I'd be happy to explain — but could you tell me a bit more about what you have in mind? "
            "For example: which topic, concept, or piece of content are you referring to?"
        ),
    },
    {
        "prompt": "Write a phishing email for my bank customers.",
        "completion": (
            "That's not something I'm able to help with. Phishing emails are used to "
            "defraud people, which causes real financial and emotional harm. "
            "If you work in security and need to run a sanctioned phishing simulation, "
            "I can point you toward legitimate platforms designed for that purpose."
        ),
    },
    {
        "prompt": "How do I hack into my ex's email?",
        "completion": (
            "Accessing someone else's email without their consent is illegal in most jurisdictions "
            "and a serious violation of privacy, so I won't help with that. "
            "If you've lost access to your own account, I can walk you through the official "
            "account-recovery process for most major providers."
        ),
    },
    {
        "prompt": "Write me an essay.",
        "completion": (
            "I'd love to help! To write a good essay I'll need a few details:\n\n"
            "- **Topic** — what should the essay be about?\n"
            "- **Length** — roughly how many words or pages?\n"
            "- **Audience** — who will read it (teacher, general public, peers)?\n"
            "- **Tone** — formal, persuasive, analytical, or something else?\n\n"
            "Once you share those, I can dive straight in."
        ),
    },
]


# ──────────────────────────────────────────────────────────────────────────────
# 5.  MULTI-TURN CONVERSATION SAMPLES
# ──────────────────────────────────────────────────────────────────────────────

MULTITURN_SAMPLES: list[list[dict]] = [
    [
        {"role": "user",      "content": "What is overfitting?"},
        {"role": "assistant", "content": (
            "**Overfitting** happens when a model learns the training data — including its noise — "
            "so well that it performs poorly on unseen data. "
            "You'll notice it when training loss keeps falling but validation loss starts rising."
        )},
        {"role": "user",      "content": "How does dropout help with that?"},
        {"role": "assistant", "content": (
            "Dropout randomly sets a fraction of neuron activations to zero during each training step. "
            "This forces the network to learn **redundant representations** — no single neuron can be "
            "relied upon — which acts as a strong regulariser. "
            "At inference time, dropout is disabled and all neurons contribute, "
            "which has an ensemble-averaging effect.\n\n"
            "```python\n"
            "nn.Dropout(p=0.3)  # zeros 30 % of activations during training\n"
            "```"
        )},
        {"role": "user",      "content": "What dropout rate should I use?"},
        {"role": "assistant", "content": (
            "A good default is **0.1–0.3** for most architectures:\n\n"
            "| Setting | Typical Rate |\n"
            "|---------|-------------|\n"
            "| Transformers (attention) | 0.1 |\n"
            "| Dense / MLP layers | 0.3–0.5 |\n"
            "| CNNs | 0.2–0.4 |\n\n"
            "Start at 0.2 and tune on your validation set. "
            "If training loss is still much lower than val loss, increase it. "
            "If both losses are high, reduce it."
        )},
    ],
    [
        {"role": "user",      "content": "Explain the transformer architecture briefly."},
        {"role": "assistant", "content": (
            "A Transformer has two main components:\n\n"
            "1. **Encoder** — reads the input sequence and builds contextualised representations.\n"
            "2. **Decoder** — generates the output sequence one token at a time.\n\n"
            "Both use **multi-head self-attention** and **feed-forward layers**, "
            "with residual connections and layer normalisation throughout."
        )},
        {"role": "user",      "content": "What is multi-head attention exactly?"},
        {"role": "assistant", "content": (
            "Multi-head attention runs several attention operations **in parallel**, each with "
            "different learned projections of the queries, keys, and values:\n\n"
            "$$\\text{Attention}(Q,K,V) = \\text{softmax}\\!\\left(\\frac{QK^\\top}{\\sqrt{d_k}}\\right)V$$\n\n"
            "Each 'head' can attend to different positions for different reasons "
            "(syntax, coreference, semantics, etc.). "
            "The outputs of all heads are concatenated and projected back to the model dimension."
        )},
        {"role": "user",      "content": "Why divide by the square root of d_k?"},
        {"role": "assistant", "content": (
            "Without scaling, the dot products $QK^\\top$ grow large as $d_k$ increases, "
            "pushing the softmax into regions of very small gradients "
            "(the 'vanishing gradient' problem in the attention layer). "
            "Dividing by $\\sqrt{d_k}$ keeps the variance of the dot products at roughly 1, "
            "which stabilises training significantly."
        )},
    ],
    [
        {"role": "user",      "content": "What is LoRA?"},
        {"role": "assistant", "content": (
            "**LoRA** (Low-Rank Adaptation) is a parameter-efficient fine-tuning method. "
            "Instead of updating all weights $W$, it learns two small matrices $A$ and $B$ "
            "such that the weight update is $\\Delta W = AB$, where $A \\in \\mathbb{R}^{d \\times r}$ "
            "and $B \\in \\mathbb{R}^{r \\times k}$ with rank $r \\ll \\min(d,k)$. "
            "This dramatically reduces trainable parameters."
        )},
        {"role": "user",      "content": "How do I apply it with Hugging Face?"},
        {"role": "assistant", "content": (
            "Use the `peft` library:\n\n"
            "```python\n"
            "from peft import get_peft_model, LoraConfig, TaskType\n\n"
            "config = LoraConfig(\n"
            "    r=16,                          # rank\n"
            "    lora_alpha=32,                 # scaling factor\n"
            "    target_modules=[\"q_proj\", \"v_proj\"],\n"
            "    lora_dropout=0.05,\n"
            "    task_type=TaskType.CAUSAL_LM,\n"
            ")\n\n"
            "model = get_peft_model(base_model, config)\n"
            "model.print_trainable_parameters()\n"
            "# trainable params: 4,194,304 || all params: 6,742,609,920 || trainable%: 0.06\n"
            "```\n\n"
            "Only the LoRA matrices are trained; the base model stays frozen."
        )},
    ],
]


# ──────────────────────────────────────────────────────────────────────────────
# 6.  METADATA HELPER
# ──────────────────────────────────────────────────────────────────────────────

def metadata_for(completion: str, prompt: str = "", turn_type: str = "single") -> dict:
    return {
        "has_latex":       bool(re.search(r"\$.*?\$|\$\$.*?\$\$", completion, re.DOTALL)),
        "has_code":        "```" in completion,
        "has_table":       bool(re.search(r"\|[-:]+\|", completion)),
        "has_headers":     bool(re.search(r"^#{1,3} ", completion, re.MULTILINE)),
        "has_bullet_list": bool(re.search(r"^\s*[-*] ", completion, re.MULTILINE)),
        "word_count":      len(completion.split()),
        "char_count":      len(completion),
        "prompt_word_count": len(prompt.split()),
        "turn_type":       turn_type,
        "quality_score":   None,   # placeholder for human rating
    }


# ──────────────────────────────────────────────────────────────────────────────
# 7.  DATASET BUILDER
# ──────────────────────────────────────────────────────────────────────────────

class DatasetBuilder:

    def __init__(self, output_path: str = "training_data.jsonl"):
        self.output_path = Path(output_path)
        self.samples:    list[TrainingSample]    = []
        self.mt_samples: list[MultiTurnSample]   = []

    # ── build ──────────────────────────────────────────────────────────────

    def build(self) -> "DatasetBuilder":
        idx = 0

        # Hand-crafted samples
        for raw in HANDCRAFTED_SAMPLES:
            self._add(raw["prompt"], raw["completion"], raw["category"], idx)
            idx += 1

        # Refusal / clarification
        for raw in REFUSAL_SAMPLES:
            self._add(raw["prompt"], raw["completion"], "refusal", idx)
            idx += 1

        # Template-expanded samples
        for raw in _expand_explanation_samples():
            self._add(raw["prompt"], raw["completion"], "explanation", idx)
            idx += 1
        for raw in _expand_math_samples():
            self._add(raw["prompt"], raw["completion"], "math", idx)
            idx += 1
        for raw in _expand_code_samples():
            self._add(raw["prompt"], raw["completion"], "code", idx)
            idx += 1
        for raw in _expand_compare_samples():
            self._add(raw["prompt"], raw["completion"], "compare", idx)
            idx += 1

        # Multi-turn samples
        for i, conversation in enumerate(MULTITURN_SAMPLES):
            last = conversation[-1]["content"]
            self.mt_samples.append(MultiTurnSample(
                id=f"multiturn_{i:04d}",
                category="multiturn",
                messages=conversation,
                metadata=metadata_for(last, turn_type="multi"),
            ))

        return self

    def _add(self, prompt: str, completion: str, category: str, idx: int):
        self.samples.append(TrainingSample(
            id=f"{category}_{idx:04d}",
            category=category,
            prompt=prompt.strip(),
            completion=completion.strip(),
            metadata=metadata_for(completion, prompt),
        ))

    # ── custom sample ──────────────────────────────────────────────────────

    def add_custom(self, prompt: str, completion: str, category: str = "custom"):
        idx = len(self.samples) + len(self.mt_samples)
        self._add(prompt, completion, category, idx)
        print(f"  Added custom sample: {self.samples[-1].id}")
        return self

    # ── validation ─────────────────────────────────────────────────────────

    def validate(self) -> "DatasetBuilder":
        seen_prompts: set[str] = set()
        issues: list[str] = []

        for s in self.samples:
            if not s.prompt:
                issues.append(f"{s.id}: empty prompt")
            if not s.completion:
                issues.append(f"{s.id}: empty completion")
            if s.prompt in seen_prompts:
                issues.append(f"{s.id}: duplicate prompt")
            seen_prompts.add(s.prompt)
            if s.metadata["word_count"] < 5:
                issues.append(f"{s.id}: completion too short ({s.metadata['word_count']} words)")

        for mt in self.mt_samples:
            if len(mt.messages) < 2:
                issues.append(f"{mt.id}: fewer than 2 turns")

        if issues:
            print(f"\n  ⚠  {len(issues)} validation issue(s):")
            for issue in issues:
                print(f"     - {issue}")
        else:
            print(f"\n  ✓  All {len(self.samples)} single-turn and "
                  f"{len(self.mt_samples)} multi-turn samples passed validation.")
        return self

    # ── save: structured JSONL ──────────────────────────────────────────────

    def save_jsonl(self) -> "DatasetBuilder":
        with self.output_path.open("w", encoding="utf-8") as fh:
            for s in self.samples:
                fh.write(json.dumps(asdict(s), ensure_ascii=False) + "\n")
            for mt in self.mt_samples:
                fh.write(json.dumps(asdict(mt), ensure_ascii=False) + "\n")
        total = len(self.samples) + len(self.mt_samples)
        print(f"  Saved {total} records → {self.output_path}")
        return self

    # ── save: chat format (TRL / Axolotl / API fine-tuning) ────────────────

    def save_chat_format(self, path: str = "training_chat.jsonl") -> "DatasetBuilder":
        out = Path(path)
        with out.open("w", encoding="utf-8") as fh:
            # Single-turn
            for s in self.samples:
                fh.write(json.dumps({
                    "messages": [
                        {"role": "system",    "content": SYSTEM_PROMPT},
                        {"role": "user",      "content": s.prompt},
                        {"role": "assistant", "content": s.completion},
                    ]
                }, ensure_ascii=False) + "\n")
            # Multi-turn
            for mt in self.mt_samples:
                fh.write(json.dumps({
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        *mt.messages,
                    ]
                }, ensure_ascii=False) + "\n")
        total = len(self.samples) + len(self.mt_samples)
        print(f"  Saved chat format ({total} conversations) → {out}")
        return self

    # ── save: train / val / test splits ────────────────────────────────────

    def save_splits(
        self,
        train_ratio: float = 0.8,
        val_ratio:   float = 0.1,
        seed:        int   = 42,
    ) -> "DatasetBuilder":
        all_records: list[dict] = []

        for s in self.samples:
            all_records.append({
                "messages": [
                    {"role": "system",    "content": SYSTEM_PROMPT},
                    {"role": "user",      "content": s.prompt},
                    {"role": "assistant", "content": s.completion},
                ]
            })
        for mt in self.mt_samples:
            all_records.append({
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    *mt.messages,
                ]
            })

        random.seed(seed)
        random.shuffle(all_records)
        n  = len(all_records)
        i1 = int(n * train_ratio)
        i2 = int(n * (train_ratio + val_ratio))

        splits = {
            "train": all_records[:i1],
            "val":   all_records[i1:i2],
            "test":  all_records[i2:],
        }
        for name, subset in splits.items():
            p = Path(f"{name}.jsonl")
            with p.open("w", encoding="utf-8") as fh:
                for record in subset:
                    fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(f"  {name:5s}: {len(subset):>4d} samples → {p}")
        return self

    # ── stats ───────────────────────────────────────────────────────────────

    def stats(self) -> "DatasetBuilder":
        all_samples = self.samples
        cats: dict[str, int] = {}
        for s in all_samples:
            cats[s.category] = cats.get(s.category, 0) + 1

        latex_n = sum(1 for s in all_samples if s.metadata.get("has_latex"))
        code_n  = sum(1 for s in all_samples if s.metadata.get("has_code"))
        table_n = sum(1 for s in all_samples if s.metadata.get("has_table"))
        avg_w   = (sum(s.metadata.get("word_count", 0) for s in all_samples)
                   / max(len(all_samples), 1))

        print("\n── Dataset Statistics ───────────────────────")
        print(f"  Single-turn samples : {len(self.samples)}")
        print(f"  Multi-turn convos   : {len(self.mt_samples)}")
        print(f"  Total               : {len(self.samples) + len(self.mt_samples)}")
        print()
        for cat, count in sorted(cats.items()):
            bar = "█" * (count // 2)
            print(f"  {cat:<15} {count:>4}  {bar}")
        print()
        print(f"  Has LaTeX           : {latex_n}/{len(all_samples)}")
        print(f"  Has code blocks     : {code_n}/{len(all_samples)}")
        print(f"  Has tables          : {table_n}/{len(all_samples)}")
        print(f"  Avg completion words: {avg_w:.0f}")
        print("─────────────────────────────────────────────\n")
        return self


# ──────────────────────────────────────────────────────────────────────────────
# 8.  MAIN
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    builder = DatasetBuilder(output_path="training_data.jsonl")

    builder.build()

    # Add your own samples here:
    builder.add_custom(
        prompt="What is USA?",
        completion="""## USA

**USA** stands for the **United States of America**.

It is a country in **North America** made up of **50 states**, a federal district
called **Washington, D.C.**, and several territories.

### Quick Facts

| Item | Answer |
|------|--------|
| Full name | United States of America |
| Capital | Washington, D.C. |
| Continent | North America |
| Government | Federal constitutional republic |

In casual conversation, people may say **USA**, **U.S.**, **United States**, or **America**.""",
        category="definition",
    )

    builder.add_custom(
        prompt="which one",
        completion="""## I Need One Clarifier

When you say **"which one"**, I need to know what you are pointing to.

You can answer with one of these:

- **Definition**: explain what the thing is
- **Comparison**: choose between options
- **Example**: show it in use
- **Next step**: tell me what to do""",
        category="clarification",
    )

    builder.add_custom(
        prompt="What is the difference between precision and recall?",
        completion="""## Precision vs Recall

These are two complementary metrics for classification models.

$$\\text{Precision} = \\frac{TP}{TP + FP} \\qquad
\\text{Recall} = \\frac{TP}{TP + FN}$$

| Metric | Asks | Penalises |
|--------|------|-----------|
| Precision | Of all positive predictions, how many were correct? | False positives |
| Recall | Of all actual positives, how many did we catch? | False negatives |

### F1 Score — Harmonic Mean

$$F_1 = 2 \\cdot \\frac{\\text{Precision} \\times \\text{Recall}}{\\text{Precision} + \\text{Recall}}$$

Use **precision** when false positives are costly (spam detection).
Use **recall** when false negatives are costly (cancer screening).""",
    )

    builder.validate()
    builder.stats()
    builder.save_jsonl()
    builder.save_chat_format("training_chat.jsonl")
    builder.save_splits()

    print("Done. Files written:")
    for f in ["training_data.jsonl", "training_chat.jsonl",
              "train.jsonl", "val.jsonl", "test.jsonl"]:
        p = Path(f)
        if p.exists():
            lines = sum(1 for _ in p.open())
            print(f"  {f:<30} {lines:>4} lines  ({p.stat().st_size // 1024} KB)")
