# TinyMoE Implementation Guide: Sub-3B Mixture-of-Experts for Mobile Devices

**Author**: Research Compilation
**Date**: January 26, 2026
**Focus**: Implementing efficient MoE architectures for models under 3B parameters
**Target**: Resource-constrained environments (edge devices, mobile, laptops)

---

## Table of Contents

1. [Executive Summary](#executive-summary)
2. [Research Motivation & Novelty](#research-motivation--novelty)
3. [Architecture Design Decisions](#architecture-design-decisions)
4. [Implementation Approaches](#implementation-approaches)
5. [Training Strategies](#training-strategies)
6. [Memory Optimization Techniques](#memory-optimization-techniques)
7. [Tools & Frameworks](#tools--frameworks)
8. [Step-by-Step Implementation Guide](#step-by-step-implementation-guide)
9. [Experimental Design](#experimental-design)
10. [Expected Results & Evaluation](#expected-results--evaluation)
11. [Complete References](#complete-references)

---

## 1. Executive Summary

### Problem Statement
Existing Mixture-of-Experts (MoE) research focuses almost exclusively on large models (7B+ parameters), with minimal attention to **tiny models (<3B)** optimized for mobile deployment. This creates a significant gap for on-device AI applications.

### Our Solution
**TinyMoE**: A systematic approach to implementing efficient MoE architectures specifically designed for sub-3B models targeting mobile deployment.

### Key Innovations
1. **Optimal expert count for tiny models** (4-8 experts vs 16-64 for large models)
2. **Memory-first design** (expert swapping, cache-aware loading)
3. **Upcycling existing dense models** (Qwen3-0.6B → MoE)
4. **Mobile-optimized routing** (top-1 routing, adaptive top-k)

### Target Architecture
```
Base Model: Qwen3-0.6B
MoE Version: TinyMoE-Qwen-0.6B-8E
- Total parameters: ~1.2B (2x base)
- Active parameters: ~750M (1.25x base)
- Expert count: 8
- Top-k: 1-2 (adaptive)
- Shared experts: 1
```

---

## 2. Research Motivation & Novelty

### 2.1 Why TinyMoE is Novel

| Aspect | Existing Work | Our Contribution |
|--------|--------------|------------------|
| **Model Size** | 7B-70B (Mixtral, DeepSeek-MoE) | **600M-3B** (unexplored) |
| **Platform** | Server-side GPU | **Resource-constrained** (edge, mobile) |
| **Expert Count** | 16-128 experts | **4-8 experts** (memory-constrained) |
| **Training** | Train from scratch | **Upcycle dense → MoE** |
| **Routing** | Top-2, fixed | **Adaptive top-k** based on difficulty |
| **Memory** | Abundant GPU memory | **Memory-efficient** design |

### 2.2 Research Questions

1. **RQ1**: What is the optimal number of experts for sub-3B models?
   - Hypothesis: 4-8 experts (vs 16-64 for large models)
   - Metric: Quality vs. parameter efficiency trade-off

2. **RQ2**: How does top-k selection affect tiny model performance?
   - Hypothesis: Top-1 sufficient for tiny models
   - Metric: Accuracy loss vs. speedup

3. **RQ3**: Can upcycled MoE match dense model quality with 1.5x parameters?
   - Hypothesis: Yes, with proper router training
   - Metric: Compare to Qwen3-0.6B dense baseline

4. **RQ4**: What memory optimizations enable resource-constrained deployment?
   - Hypothesis: Expert swapping + cache-aware routing
   - Metric: Peak memory usage <4GB

### 2.3 Novel Contributions

✅ **First systematic study** of MoE architectures for sub-3B models
✅ **Memory-efficient design** with expert swapping and cache management
✅ **Upcycling methodology** for tiny models (no training from scratch)
✅ **Adaptive routing** based on prompt difficulty and resource constraints
✅ **Open-source implementation** for resource-constrained environments

---

## 3. Architecture Design Decisions

### 3.1 Expert Count: How Many Experts?

**Research Findings**:

For tiny models (<3B), the optimal expert count differs significantly from large models:

| Model Size | Expert Count (Large MoE) | Expert Count (Tiny MoE) | Rationale |
|------------|------------------------|------------------------|-----------|
| 50B-70B | 64-128 | N/A | Sufficient capacity for specialization |
| 7B-15B | 16-32 | N/A | Balance specialization and efficiency |
| **1B-3B** | N/A | **4-8** | Limited capacity, memory constraints |
| **<1B** | N/A | **2-4** | Minimal viable specialization |

**Key Sources**:
- [OLMoE-1B-7B](https://arxiv.org/abs/2409.02060): 1B active with 8 experts performs well
- [Phi-mini-MoE](https://huggingface.co/microsoft/Phi-mini-MoE-instruct): 7.6B total with sparse experts
- [MoE Scaling Laws](https://openreview.net/forum?id=ZBBo19jldX): Optimal expert count scales with model size

**Our Recommendation**:
```
Starting point: 8 experts for 600M-1B models
- 6 routed experts (top-k selection)
- 1-2 shared experts (always active for common knowledge)
- Total: ~1.2-1.5B parameters (2-2.5x base)
```

### 3.2 Top-K Routing: How Many Experts to Activate?

**Research Findings**:

For tiny models, fewer active experts are preferable:

| Top-K | Large Models (7B+) | Tiny Models (<3B) | Reason |
|-------|-------------------|-------------------|--------|
| **1** | Too restrictive, quality loss | ✅ **Optimal** | Faster, less memory |
| **2** | Standard choice | ⚠️ Acceptable | Balance quality/speed |
| **4** | High quality | ❌ Overkill | Memory overflow |

**Key Sources**:
- [Expert Choice Routing](https://arxiv.org/abs/2202.09368): Top-1 can work with proper routing
- [LExI: Layer-Adaptive Experts](https://arxiv.org/abs/2509.08731): Adaptive k per layer
- [HuggingFace MoE Guide](https://huggingface.co/blog/moe): Top-2 recommended for general use

**Our Recommendation**:
```
Adaptive Top-K Strategy:
- Easy prompts (factual, creative): k=1
- Medium prompts (instruction-heavy): k=2
- Hard prompts (reasoning, math): k=2
- Battery low: Force k=1
- Memory constrained: Force k=1
```

### 3.3 Expert Architecture: How Big Should Each Expert Be?

**Formula**:
```
expert_size = base_ffn_size / num_experts * expansion_factor

For Qwen3-0.6B:
- Base FFN dimension: 1536 (estimated)
- Num experts: 8
- Expansion factor: 1.5-2.0 (to maintain capacity)
- Expert FFN size: 1536 / 8 * 1.75 ≈ 336-384

Better approach (upcycling):
- Keep FFN dimension similar to base (1536)
- Distribute across experts via routing
- Each expert: 1536 / 4 = 384 (using top-2 routing)
```

**Key Sources**:
- [DeepSeekMoE Architecture](https://arxiv.org/abs/2401.06066): Fine-grained experts with shared layers
- [Switch Transformer](https://papers.neurips.cc/paper_files/2022/file/2f00ecd787b432c1d36f3de9800728eb-Paper-Conference.pdf): Expert sizing strategies
- [OLMoE Implementation](https://github.com/allenai/OLMoE): Practical expert dimensions

### 3.4 Shared Experts: Capturing Common Knowledge

**Architecture**:
```
Output = Shared_Experts(Input) + Σ Routed_Experts(Input)

For TinyMoE-Qwen-0.6B:
- 1-2 shared experts (10-20% of total capacity)
- 6-7 routed experts (80-90% of total capacity)
```

**Benefits**:
- Reduces redundancy between experts
- Captures common linguistic patterns
- Improves routing stability
- Better for rare tokens

**Key Sources**:
- [DeepSeekMoE: Shared Experts](https://arxiv.org/abs/2401.06066): Reduces redundancy by 30-50%
- [Beyond Vanilla MoE](https://medium.com/@chris.p.hughes10/beyond-vanilla-moe-fine-grained-experts-shared-experts-and-modern-architectural-innovations-f89dd62e433b): Modern shared expert designs

---

## 4. Implementation Approaches

### 4.1 Approach Comparison

| Approach | Pros | Cons | Feasibility | Time |
|----------|------|------|-------------|------|
| **Train from Scratch** | Full control, optimal architecture | Expensive, needs data | ❌ Low | 6-8 months |
| **Upcycle Dense → MoE** | Reuses weights, minimal data needed | Sub-optimal initialization | ✅ **High** | 2-3 months |
| **Merge Existing Models** | Fast, no training | Quality mismatch | ⚠️ Medium | 1 month |
| **Adapter-Based MoE** | Very fast, parameter-efficient | Limited capacity | ✅ High | 1-2 months |

### 4.2 Recommended: Upcycling Approach

**Why Upcycling?**
1. ✅ Reuses existing pre-trained weights (Qwen3-0.6B-q4f32_1)
2. ✅ Minimal training data needed (your 100 prompts + more)
3. ✅ Faster convergence (router learns from frozen experts)
4. ✅ Proven technique (OLMoE, Phi-mini-MoE use variants)

**Upcycling Process**:

```
Step 1: Analyze Dense Model
├─ Identify FFN layers to convert
├─ Extract FFN dimensions
└─ Analyze layer-wise importance

Step 2: Initialize MoE Architecture
├─ Create N expert copies of each FFN
├─ Initialize router network
└─ Add shared experts (optional)

Step 3: Train Router (Experts Frozen)
├─ Use small dataset (1K-10K prompts)
├─ Train only router parameters
├─ Monitor load balancing
└─ Early stopping on convergence

Step 4: Fine-tune Experts (Optional)
├─ Unfreeze experts
├─ Low learning rate (1e-5)
├─ Short training (1-2 epochs)
└─ Heavy regularization

Step 5: Quantization & Optimization
├─ Apply q4f32_1 to routed experts
├─ Keep shared experts in q0f32
├─ Optimize for mobile (MLC LLM)
└─ Test on iOS device
```

**Key Sources**:
- [Upcycling LLMs to MoE](https://arxiv.org/abs/2410.07524): Comprehensive upcycling methodology
- [OLMoE Implementation](https://github.com/allenai/OLMoE/issues/9): Sparse upcycling code examples
- [Parameter-Efficient MoE](https://github.com/wuhy68/Parameter-Efficient-MoE): GitHub implementation
- [Scaling Laws for Upcycling](https://openreview.net/forum?id=ZBBo19jldX): Theoretical foundation

---

## 5. Training Strategies

### 5.1 Load Balancing Loss

**Problem**: Without proper regularization, router collapses to using only 1-2 experts.

**Solution**: Auxiliary load balancing loss

```python
# Standard Load Balancing Loss
def load_balance_loss(gate_scores, num_tokens):
    """
    gate_scores: [num_tokens, num_experts]
    Encourages uniform expert utilization
    """
    # Calculate fraction of tokens routed to each expert
    expert_mask = (gate_scores > 0).float()
    tokens_per_expert = expert_mask.sum(dim=0) / num_tokens

    # Target: uniform distribution
    target = 1.0 / gate_scores.size(1)

    # Loss: KL divergence or MSE
    loss = F.mse_loss(tokens_per_expert, target)
    return loss

# Combined loss from Switch Transformer
def total_loss(model_loss, gate_scores, num_tokens, aux_loss_weight=0.01):
    lb_loss = load_balance_loss(gate_scores, num_tokens)
    return model_loss + aux_loss_weight * lb_loss
```

**Key Sources**:
- [Switch Transformer Paper](https://papers.neurips.cc/paper_files/2022/file/2f00ecd787b432c1d36f3de9800728eb-Paper-Conference.pdf): Original load balancing loss
- [ACL 2025: Load Balancing Loss](https://aclanthology.org/2025.acl-long.249.pdf): Modern LBL analysis
- [Medium: How MoE Models Learn](https://medium.com/@chris.p.hughes10/how-moe-models-actually-learn-a-guide-to-auxiliary-losses-and-expert-balancing-293084e3f600): Practical guide

### 5.2 Router Z-Loss

**Additional stabilization** for large routing logits:

```python
def router_z_loss(router_logits):
    """
    Penalizes large router logits to prevent numerical instability
    From: https://arxiv.org/abs/2202.09368
    """
    return torch.sum(torch.square(router_logits)) * 1e-3

# Combined with load balancing
total_loss = model_loss + 0.01 * lb_loss + 0.001 * z_loss
```

**Key Sources**:
- [nanoMoE Tutorial](https://cameronrwolfe.substack.com/p/nano-moe): Complete code implementation
- [Gist: MoE Load Balancing](https://gist.github.com/wolfecameron/12219c5293853610fc46785d8518cb45): Practical implementation

### 5.3 Training Schedule for Upcycling

**Phase 1: Router Training** (Experts Frozen)
```python
# Configuration
learning_rate = 1e-3
batch_size = 32
epochs = 5-10
aux_loss_weight = 0.01
z_loss_weight = 0.001

# Only train router
for param in model.experts.parameters():
    param.requires_grad = False

for param in model.router.parameters():
    param.requires_grad = True
```

**Phase 2: Expert Fine-tuning** (Optional)
```python
# Configuration
learning_rate = 1e-5  # Very low
batch_size = 16
epochs = 1-2
weight_decay = 0.01  # Heavy regularization

# Unfreeze experts
for param in model.parameters():
    param.requires_grad = True

# Use gradient clipping
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
```

**Key Sources**:
- [MegaScale-MoE Training](https://arxiv.org/abs/2505.11432): Large-scale training strategies
- [PyTorch MoE Blog](https://pytorch.org/blog/training-moes/): Official PyTorch recommendations

---

## 6. Memory Optimization Techniques

### 6.1 Expert Swapping (Critical for Mobile)

**Problem**: All experts don't fit in device memory.

**Solution**: Load experts on-demand from storage.

```python
class ExpertManager:
    def __init__(self, expert_paths, cache_size=2):
        self.expert_paths = expert_paths
        self.cache = LRUCache(capacity=cache_size)
        self.storage = ExpertStorage(expert_paths)

    def get_expert(self, expert_id):
        # Check cache
        if expert_id in self.cache:
            return self.cache[expert_id]

        # Load from storage
        if len(self.cache) >= self.cache.capacity:
            # Evict least recently used
            victim = self.cache.evict()
            self.storage.save(victim)

        # Load expert
        expert = self.storage.load(expert_id)
        self.cache[expert_id] = expert
        return expert
```

**Key Sources**:
- [Mixture of Cache-Conditional Experts](https://arxiv.org/abs/2412.00099): Cache-aware expert loading
- [EdgeMoE](https://www.computer.org/csdl/journal/tm/2025/08/10906629/24GiOh3U4pi): On-device inference engine

### 6.2 Capacity Factor Optimization

**Problem**: How many tokens can each expert process?

**Recommendation for Tiny Models**:
```
Standard: capacity_factor = 1.25-1.5
Mobile: capacity_factor = 1.0-1.2 (stricter)

Why?
- Limited memory
- Batch size typically 1 on mobile
- Can't afford extra buffer
```

**Implementation**:
```python
def calculate_capacity(num_tokens, num_experts, capacity_factor=1.0):
    """
    Maximum tokens each expert can process
    """
    capacity = (num_tokens * capacity_factor) / num_experts
    return int(capacity)
```

### 6.3 Gradient Checkpointing (Training Only)

**Reduce memory by 40-60% during training**:

```python
from torch.utils.checkpoint import checkpoint

class MoELayer(nn.Module):
    def forward(self, x):
        # Use gradient checkpointing for experts
        def expert_forward(expert, x):
            return expert(x)

        outputs = []
        for expert_id in selected_experts:
            expert = self.experts[expert_id]
            # Checkpoint saves memory
            output = checkpoint(expert_forward, expert, x)
            outputs.append(output)

        return self.combine(outputs)
```

**Key Sources**:
- [MoEtion: Sparse Checkpointing](https://arxiv.org/abs/2412.15411): MoE-specific checkpointing
- [Capricorn](https://www.computer.org/csdl/proceedings-article/cluster/2025/11186488/2aCq0F0jiTu): In-memory checkpointing

---

## 7. Tools & Frameworks

### 7.1 Open Source Implementations

| Repository | Features | Model Size | License |
|------------|----------|------------|---------|
| [OLMoE](https://github.com/allenai/OLMoE) | ✅ Upcycling, training, inference | 1B-7B | Apache 2.0 |
| [MoE-in-PyTorch](https://github.com/junfanz1/MoE-Mixture-of-Experts-in-PyTorch) | ✅ Clean implementation, aux losses | Any | MIT |
| [Parameter-Efficient-MoE](https://github.com/wuhy68/Parameter-Efficient-MoE) | ✅ Upcycling, EMNLP 2024 | Any | Academic |
| [DeepSeek-MoE](https://github.com/deepseek-ai/DeepSeek-MoE) | ✅ Shared experts, production | 16B | MIT |
| [Phi-mini-MoE](https://huggingface.co/microsoft/Phi-mini-MoE-instruct) | ✅ Tiny model, mobile-ready | 7.6B | MIT |

### 7.2 Training Frameworks

#### **PyTorch Native** (Recommended)
```bash
# Install PyTorch with MoE support
pip install torch torchvision

# Use torch.distributed for multi-GPU training
# See: https://pytorch.org/blog/training-moes/
```

#### **Megatron-LM** (For larger experiments)
```bash
git clone https://github.com/NVIDIA/Megatron-LM
cd Megatron-LM
# Has MoE support since 2024
```

#### **HuggingFace Transformers** (Easy integration)
```python
from transformers import MixtralForCausalLM, OlmoeForCausalLM

# Load existing MoE models
model = OlmoeForCausalLM.from_pretrained("allenai/OLMoE-1B-7B-0924")
```

### 7.3 Inference & Deployment

#### **HuggingFace Transformers** (Recommended for inference)
```python
from transformers import AutoModelForCausalLM, AutoTokenizer

# Load your trained TinyMoE model
model = AutoModelForCausalLM.from_pretrained("./tinymoe-qwen-0.6b-8e")
tokenizer = AutoTokenizer.from_pretrained("./tinymoe-qwen-0.6b-8e")

# Generate
outputs = model.generate(
    input_ids,
    max_new_tokens=150,
    do_sample=True,
    temperature=0.7
)
```

#### **vLLM** (For fast inference testing)
```bash
# Fast inference testing
pip install vllm
python -m vllm.entrypoints.openai.api_server --model ./tinymoe-qwen-0.6b-8e
```

---

## 8. Step-by-Step Implementation Guide

### 8.1 Prerequisites

```bash
# Hardware
- GPU with 16GB+ VRAM (for training)
- CPU with 8GB+ RAM (for inference testing)

# Software
- Python 3.9+
- PyTorch 2.0+
- Transformers 4.35+
- (Optional) vLLM for fast inference testing

# Data
- Your 100-prompt dataset (benchmarking)
- Additional training data (10K-100K prompts)
```

### 8.2 Step 1: Prepare Base Model

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

# Load Qwen3-0.6B
model_name = "Qwen/Qwen3-0.6B"
model = AutoModelForCausalLM.from_pretrained(model_name)
tokenizer = AutoTokenizer.from_pretrained(model_name)

# Analyze architecture
print(model)  # Note FFN dimensions, num_layers, hidden_size
```

**Expected Architecture for Qwen3-0.6B**:
- Hidden size: 1536
- FFN dimension: ~6144 (4x hidden)
- Num layers: 24
- Num attention heads: 12

### 8.3 Step 2: Define MoE Layer

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class MoEFeedForward(nn.Module):
    def __init__(self, hidden_size, ffn_size, num_experts, top_k=1):
        super().__init__()
        self.hidden_size = hidden_size
        self.ffn_size = ffn_size
        self.num_experts = num_experts
        self.top_k = top_k

        # Router (gate)
        self.gate = nn.Linear(hidden_size, num_experts, bias=False)

        # Experts
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_size, ffn_size),
                nn.SiLU(),  # SwiGLU activation
                nn.Linear(ffn_size, hidden_size)
            )
            for _ in range(num_experts)
        ])

    def forward(self, x):
        """
        x: [batch_size, seq_len, hidden_size]
        """
        batch_size, seq_len, hidden_size = x.shape
        x_flat = x.view(-1, hidden_size)  # [batch*seq, hidden]

        # Compute gate scores
        gate_scores = self.gate(x_flat)  # [batch*seq, num_experts]

        # Top-k routing
        top_k_scores, top_k_indices = torch.topk(
            gate_scores, self.top_k, dim=-1
        )

        # Normalize scores (for weighting)
        top_k_scores = F.softmax(top_k_scores, dim=-1)

        # Process tokens through experts
        output = torch.zeros_like(x_flat)

        for k in range(self.top_k):
            expert_idx = top_k_indices[:, k]      # Which expert for each token
            score = top_k_scores[:, k:k+1]         # Weight for each token

            # Group tokens by expert
            for expert_id in range(self.num_experts):
                mask = (expert_idx == expert_id)
                if mask.any():
                    expert_input = x_flat[mask]
                    expert_output = self.experts[expert_id](expert_input)
                    output[mask] += score[mask] * expert_output

        return output.view(batch_size, seq_len, hidden_size)

    def load_balance_loss(self, gate_scores):
        """
        Compute load balancing loss
        gate_scores: [batch*seq, num_experts]
        """
        num_tokens = gate_scores.size(0)

        # Which experts were selected (top-1)
        expert_mask = (gate_scores > 0).float()

        # Fraction of tokens per expert
        tokens_per_expert = expert_mask.sum(dim=0) / num_tokens

        # Target: uniform distribution
        target = torch.ones_like(tokens_per_expert) / self.num_experts

        # MSE loss
        loss = F.mse_loss(tokens_per_expert, target)
        return loss
```

### 8.4 Step 3: Convert Model to MoE

```python
def convert_dense_to_moe(
    dense_model,
    num_experts=8,
    top_k=1,
    layers_to_convert="all"  # or [0, 6, 12, 18, 23]
):
    """
    Convert dense model to MoE by replacing FFN layers
    """
    # Get model config
    config = dense_model.config
    hidden_size = config.hidden_size
    intermediate_size = config.intermediate_size

    # Expert FFN size (smaller than dense)
    expert_ffn_size = intermediate_size // 2  # Or keep same

    # Convert selected layers
    layers_to_convert = (
        range(len(dense_model.model.layers))
        if layers_to_convert == "all"
        else layers_to_convert
    )

    for layer_idx in layers_to_convert:
        layer = dense_model.model.layers[layer_idx]

        # Replace FFN with MoE
        old_ffn = layer.mlp

        # Create MoE layer
        new_moe = MoEFeedForward(
            hidden_size=hidden_size,
            ffn_size=expert_ffn_size,
            num_experts=num_experts,
            top_k=top_k
        )

        # Initialize: Copy dense FFN weights to first expert
        new_moe.experts[0][0].weight.data = old_ffn.gate_proj.weight.data.clone()
        new_moe.experts[0][1].weight.data = old_ffn.up_proj.weight.data.clone()
        new_moe.experts[0][2].weight.data = old_ffn.down_proj.weight.data.clone()

        # Randomly initialize other experts
        for expert_id in range(1, num_experts):
            for param in new_moe.experts[expert_id].parameters():
                nn.init.xavier_uniform_(param)

        # Initialize router randomly
        nn.init.xavier_uniform_(new_moe.gate.weight)

        # Replace in model
        layer.mlp = new_moe

    return dense_model

# Convert
moe_model = convert_dense_to_moe(
    model,
    num_experts=8,
    top_k=1,
    layers_to_convert=[6, 12, 18, 23]  # Every 6th layer
)
```

### 8.5 Step 4: Training Setup

```python
from torch.utils.data import Dataset, DataLoader
import torch.optim as optim

class PromptDataset(Dataset):
    def __init__(self, prompts_file):
        with open(prompts_file, 'r') as f:
            self.prompts = json.load(f)['prompts']

    def __len__(self):
        return len(self.prompts)

    def __getitem__(self, idx):
        prompt = self.prompts[idx]
        encoded = tokenizer(
            prompt['prompt'],
            max_length=512,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        return {
            'input_ids': encoded['input_ids'].squeeze(0),
            'category': prompt['category']
        }

# Create dataset
dataset = PromptDataset('prompts.json')
dataloader = DataLoader(dataset, batch_size=4, shuffle=True)

# Optimizer (only router initially)
optimizer = optim.AdamW(
    [p for n, p in moe_model.named_parameters() if 'gate' in n],
    lr=1e-3,
    weight_decay=0.01
)

# Training loop
def train_step(model, batch, aux_loss_weight=0.01):
    input_ids = batch['input_ids'].to(device)

    # Forward pass
    outputs = model(input_ids=input_ids, labels=input_ids)
    loss = outputs.loss

    # Add load balancing loss
    gate_scores = []  # Collect from MoE layers
    def hook(module, input, output):
        if hasattr(module, 'gate_scores'):
            gate_scores.append(module.gate_scores)

    # Register hooks...
    # Then compute aux loss
    aux_loss = sum([moe_layer.load_balance_loss(gs)
                    for moe_layer, gs in zip(moe_layers, gate_scores)])

    total_loss = loss + aux_loss_weight * aux_loss

    # Backward
    optimizer.zero_grad()
    total_loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()

    return {
        'total_loss': total_loss.item(),
        'model_loss': loss.item(),
        'aux_loss': aux_loss.item()
    }
```

### 8.6 Step 5: Save and Export Model

```python
# Save trained model in HuggingFace format
moe_model.save_pretrained("./tinymoe-qwen-0.6b-8e")
tokenizer.save_pretrained("./tinymoe-qwen-0.6b-8e")

# Optional: Upload to HuggingFace Hub
from huggingface_hub import HfApi
api = HfApi()
api.upload_folder(
    folder_path="./tinymoe-qwen-0.6b-8e",
    repo_id="your-username/tinymoe-qwen-0.6b-8e",
    repo_type="model"
)
```

### 8.7 Step 6: Evaluation & Benchmarking

```python
import json
import time
from tqdm import tqdm

def evaluate_tinymoe(model, tokenizer, prompts_file):
    """
    Evaluate TinyMoE on your 100-prompt dataset
    """
    # Load prompts
    with open(prompts_file, 'r') as f:
        prompts = json.load(f)['prompts']

    results = []

    for item in tqdm(prompts, desc="Evaluating"):
        # Tokenize input
        inputs = tokenizer(
            item['prompt'],
            return_tensors='pt',
            truncation=True,
            max_length=512
        )

        # Measure latency
        start_time = time.time()

        # Generate completion
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=150,
                do_sample=False,
                temperature=0.1
            )

        latency_ms = int((time.time() - start_time) * 1000)

        # Decode completion
        completion = tokenizer.decode(
            outputs[0][inputs['input_ids'].shape[1]:],
            skip_special_tokens=True
        )

        # Calculate tokens per second
        num_tokens = outputs[0].shape[0] - inputs['input_ids'].shape[1]
        tps = num_tokens / (latency_ms / 1000.0)

        results.append({
            'id': item['id'],
            'category': item['category'],
            'prompt': item['prompt'],
            'completion': completion,
            'latency_ms': latency_ms,
            'tokens': num_tokens,
            'tps': tps
        })

    return results

# Run evaluation
results = evaluate_tinymoe(moe_model, tokenizer, 'prompts.json')

# Save results
with open('tinymoe_benchmark_results.json', 'w') as f:
    json.dump(results, f, indent=2)

# Calculate summary statistics
avg_latency = sum(r['latency_ms'] for r in results) / len(results)
avg_tps = sum(r['tps'] for r in results) / len(results)

print(f"Average Latency: {avg_latency:.2f}ms")
print(f"Average TPS: {avg_tps:.2f}")
```

---

## 9. Experimental Design

### 9.1 Models to Compare

| Model | Parameters | Active | Architecture |
|-------|-----------|--------|--------------|
| **Qwen3-0.6B-q4f32_1** (baseline) | 600M | 600M | Dense, quantized |
| **Qwen3-0.6B-q0f32** (baseline) | 600M | 600M | Dense, full precision |
| **TinyMoE-Qwen-0.6B-4E** | ~900M | ~450M | 4 experts, top-1 |
| **TinyMoE-Qwen-0.6B-8E** | ~1.2B | ~600M | 8 experts, top-1 |
| **TinyMoE-Qwen-0.6B-8E-k2** | ~1.2B | ~750M | 8 experts, top-2 |

### 9.2 Metrics to Track

| Metric | Description | Target |
|--------|-------------|--------|
| **Accuracy** | % of correct completions | >90% of q0f32 |
| **Latency** | Avg generation time (ms) | <30ms per prompt |
| **Memory** | Peak RSS (bytes) | <3GB |
| **Energy** | Total per 100 prompts (mJ) | <400 mJ |
| **TPS** | Tokens per second | >15 |
| **Expert Utilization** | % experts used | >80% |
| **Load Balance** | Gini index | <0.3 |

### 9.3 Ablation Studies

1. **Expert Count**: 4 vs 8 vs 16 experts
2. **Top-K**: k=1 vs k=2 vs adaptive
3. **Upcycling**: Random init vs copy from dense
4. **Shared Experts**: 0 vs 1 vs 2 shared experts
5. **Quantization**: q4f32_1 on routed vs all experts

---

## 10. Expected Results & Evaluation

### 10.1 Hypothesized Results

| Model | Accuracy | Latency | Memory | Energy |
|-------|----------|---------|--------|--------|
| Qwen3-0.6B-q4f32_1 | 75% | 20ms | 1.5GB | 300mJ |
| Qwen3-0.6B-q0f32 | 95% | 45ms | 3GB | 800mJ |
| **TinyMoE-8E-k1** | **88%** | **25ms** | **2GB** | **400mJ** |
| TinyMoE-8E-k2 | 92% | 35ms | 2.5GB | 550mJ |

### 10.2 Success Criteria

✅ **TinyMoE-8E-k1 achieves**:
- Accuracy within 5% of q0f32 baseline (target: >90%)
- Latency within 10ms of q4f32_1 baseline (target: <30ms)
- Memory <3GB (iOS compatible)
- Energy <500mJ per 100 prompts

✅ **Research contributions**:
- First systematic study of sub-3B MoE
- Demonstrates viability of upcycling for tiny models
- Establishes optimal expert count for memory-constrained deployment
- Open-source implementation for mobile AI

---

## 11. Complete References

### Academic Papers

#### MoE Fundamentals & Architecture
1. [Switch Transformers: Scaling to Trillion Parameter Models](https://papers.neurips.cc/paper_files/2022/file/2f00ecd787b432c1d36f3de9800728eb-Paper-Conference.pdf) - Fedus et al., NeurIPS 2022
2. [Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer](https://arxiv.org/abs/1701.06538) - Shazeer et al., 2017
3. [Mixture-of-Experts for Image Recognition and Object Detection](https://arxiv.org/abs/2109.01725) - Puigcerver et al., 2021

#### Upcycling & Training
4. [Upcycling LLMs to MoE](https://arxiv.org/abs/2410.07524) - October 2024, 28 citations
5. [Parameter-Efficient Sparsity Crafting from Dense to MoE](https://aclanthology.org/2024.emnlp-main.43.pdf) - EMNLP 2024
6. [Scaling Laws for Upcycling Mixture-of-Experts Language Models](https://openreview.net/forum?id=ZBBo19jldX) - OpenReview
7. [Upcycling Instruction Tuning from Dense to Mixture-of-Experts](https://arxiv.org/html/2410.01610v1) - October 2024
8. [Scaling Multimodal LLM with Co-Upcycled Mixture-of-Experts](https://proceedings.neurips.cc/paper_files/2024/file/ed1d3d4c64dc1b95332a8cde3f2a0bdf-Paper-Conference.pdf) - NeurIPS 2024

#### Tiny MoE Models
9. [OLMoE: Open Mixture-of-Experts Language Models](https://arxiv.org/abs/2409.02060) - September 2024, 120 citations
10. [Phi-3 Technical Report: A Highly Capable Language Model](https://arxiv.org/pdf/2404.14219) - Microsoft, 2024
11. [Phi-4-Mini Technical Report: Compact yet Powerful](https://www.researchgate.net/publication/389581742_Phi-4-Mini_Technical_Report_Compact_yet_Powerful_Multimodal_Language_Models_via_Mixture-of-LoRAs) - 2025

#### Routing Mechanisms
12. [Mixture-of-Experts with Expert Choice Routing](https://arxiv.org/abs/2202.09368) - NeurIPS 2022, 300+ citations
13. [LExI: Layer-Adaptive Active Experts](https://arxiv.org/abs/2509.08731) - September 2025
14. [Optimizing MoE Routers: Design, Implementation, and Understanding](https://arxiv.org/abs/2506.16419) - June 2025
15. [Understanding Routing Mechanism in Mixture-of-Experts](https://openreview.net/forum?id=BqyPLOkxFY) - 2025

#### Memory Optimization
16. [Mixture of Cache-Conditional Experts for Efficient Mobile Inference](https://arxiv.org/abs/2412.00099) - December 2024, 9 citations
17. [EdgeMoE: Empowering Sparse Large Language Models on Edge Devices](https://www.computer.org/csdl/journal/tm/2025/08/10906629/24GiOh3U4pi) - IEEE TMC 2025, 25 citations
18. [MoEtion: Sparse Checkpointing for Efficient MoE Training](https://arxiv.org/abs/2412.15411) - December 2024

#### Load Balancing & Training
19. [On Implementing Load Balancing Loss for Training MoEs](https://aclanthology.org/2025.acl-long.249.pdf) - ACL 2025
20. [MegaScale-MoE: Large-Scale Communication-Efficient Training](https://arxiv.org/abs/2505.11432) - May 2025, 9 citations
21. [A Theoretical Framework for Auxiliary-Loss-Free Load Balancing](https://arxiv.org/abs/2512.03915) - December 2025

#### Surveys & Overviews
22. [A Comprehensive Survey of Mixture-of-Experts](https://arxiv.org/abs/2503.07137) - March 2025, 76 citations
23. [Mixture-of-Experts for LLMs Survey](https://arxiv.org/pdf/2407.06204) - July 2024
24. [Joint MoE Scaling Laws](https://arxiv.org/abs/2502.05172) - February 2025
25. [Mixture of Experts in LLMs: Survey](https://arxiv.org/abs/2507.11181) - July 2025

### GitHub Repositories & Implementations

26. [OLMoE - Allen Institute for AI](https://github.com/allenai/OLMoE) - Complete MoE implementation
27. [MoE in PyTorch](https://github.com/junfanz1/MoE-Mixture-of-Experts-in-PyTorch) - Clean MoE implementation
28. [Parameter-Efficient-MoE](https://github.com/wuhy68/Parameter-Efficient-MoE) - Upcycling implementation
29. [DeepSeek-MoE](https://github.com/deepseek-ai/DeepSeek-MoE) - Shared expert design
30. [MoE-LPR](https://github.com/NJUNLP/MoE-LPR) - Multilingual MoE with upcycling
31. [moe-reading](https://github.com/sorobedio/moe-reading) - Curated reading list
32. [Awesome-Efficient-MoE](https://github.com/pprp/Awesome-Efficient-MoE) - Efficient MoE papers

### Blogs & Tutorials

33. [HuggingFace: Mixture of Models Explained](https://huggingface.co/blog/moe) - December 2023
34. [nanoMoE: Building MoE from Scratch](https://cameronrwolfe.substack.com/p/nano-moe) - Detailed tutorial
35. [How MoE Models Actually Learn](https://medium.com/@chris.p.hughes10/how-moe-models-actually-learn-a-guide-to-auxiliary-losses-and-expert-balancing-293084e3f600) - Auxiliary losses
36. [A Visual Guide to Mixture of Experts](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-mixture-of-experts) - Visual explanations
37. [PyTorch: Training MoEs at Scale](https://pytorch.org/blog/training-moes/) - June 2024
38. [Beyond Vanilla MoE](https://medium.com/@chris.p.hughes10/beyond-vanilla-moe-fine-grained-experts-shared-experts-and-modern-architectural-innovations-f89dd62e433b) - Modern MoE designs

### Framework Documentation

39. [vLLM: OLMoE Documentation](https://docs.vllm.ai/en/v0.10.2/api/vllm/model_executor/models/olmoe.html)
40. [AWS Neuron: MoE Architecture Deep Dive](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/libraries/nxd-inference/developer_guides/moe-arch-deep-dive.html)
41. [ARM: Understand MoE for Edge](https://learn.arm.com/learning-paths/cross-platform/ernie_moe_v9/1_mixture_of_experts/)

### Specialized Topics

42. [SlimMoE: Structured Compression](https://arxiv.org/abs/2506.18349) - June 2025
43. [Efficiently Editing MoE Models](https://aclanthology.org/2025.findings-emnlp.381.pdf) - EMNLP 2025
44. [Theory of MoE for Mobile Edge Computing](https://www.researchgate.net/publication/387322077_Theory_of_Mixture-of-Experts_for_Mobile_Edge_Computing) - 2024
45. [CoMoE: Collaborative Optimization](https://arxiv.org/abs/2508.09208) - August 2025

---

## Appendix A: Quick Reference Cheat Sheet

### Optimal TinyMoE Configuration (600M-1B Base Models)

```
Expert Count: 8
- Routed experts: 6-7
- Shared experts: 1-2

Top-K: 1 (adaptive to 2 for hard prompts)

Capacity Factor: 1.0-1.2

Expert FFN Size: 50-75% of dense FFN

Router Learning Rate: 1e-3 (frozen experts)
                    1e-5 (fine-tuning all)

Aux Loss Weight: 0.01
Z Loss Weight: 0.001

Batch Size: 4-16 (training)
            1 (inference on mobile)
```

### Key Command-Line Arguments

```bash
# Training
python train_tinymoe.py \
    --base_model Qwen/Qwen3-0.6B \
    --num_experts 8 \
    --top_k 1 \
    --layers_to_convert 6,12,18,23 \
    --batch_size 8 \
    --lr 1e-3 \
    --aux_loss_weight 0.01 \
    --epochs 5

# Conversion
python convert_to_mlc.py \
    --model_path ./tinymoe-checkpoint \
    --output_path TinyMoE-Qwen-0.6B-8E-MLC \
    --quantization q4f32_1
```

---

## Appendix B: Troubleshooting

### Common Issues

1. **Expert Collapse**: Only 1-2 experts used
   - Solution: Increase aux_loss_weight to 0.05-0.1
   - Add stronger regularization (weight_decay=0.01)

2. **CUDA Out of Memory**:
   - Solution: Use gradient checkpointing
   - Reduce batch size to 2-4
   - Use capacity_factor=1.0

3. **Poor Accuracy After Upcycling**:
   - Solution: Train router longer (10-15 epochs)
   - Fine-tune all parameters with low LR (1e-5)
   - Add more training data

4. **Slow Inference on iOS**:
   - Solution: Reduce num_experts to 4
   - Use top-k=1 only
   - Implement aggressive expert caching

---

**End of Document**

Total References: 45+ sources
Last Updated: January 26, 2026
