# Task-Aware Routing: Experimental Protocol

## Phase 1: Task Classification & Dataset Preparation (Weeks 1-2)

### 1.1 Task Categories
Define 5 distinct task types based on prompt characteristics:

1. **Coding**: Code generation, debugging, explanation
2. **Math**: Arithmetic, word problems, reasoning
3. **Creative**: Stories, poems, creative writing
4. **Factual**: Science, history, trivia questions
5. **Instruction**: Recipes, tutorials, how-to guides

### 1.2 Dataset Creation
- **Total**: 1000 prompts (200 per task category)
- **Sources**: HuggingFace datasets, existing prompts, manual creation
- **Split**: 800 train (for routing policy), 200 test (for evaluation)

### 1.3 Difficulty Labeling
- **Automatic**: Perplexity score, token count, syntactic complexity
- **Manual**: Human annotation for subset (200 prompts)
- **Labels**: Easy, Medium, Hard

### 1.4 Deliverables
- `data/tasks_dataset.json` - Labeled prompts with task type and difficulty
- `data/task_embeddings.pt` - Pre-computed embeddings for fast classification
- `experiments/01_data_preparation.ipynb` - Data processing notebook

---

## Phase 2: Task Classifier Development (Week 3)

### 2.1 Baseline Classifiers
Compare multiple approaches:

1. **Keyword-based** (simple baseline)
   - Rule-based: "write code" → coding, "calculate" → math
   - Fast but brittle

2. **TF-IDF + SVM** (moderate baseline)
   - Traditional ML approach
   - Train on 800 prompts, test on 200

3. **Fine-tuned BERT** (strong baseline)
   - Fine-tune BERT-base on task classification
   - Expected accuracy: >90%

4. **Zero-shot LLM** (upper bound)
   - Use GPT-4 to classify tasks
   - Cost: ~$20 for 1000 prompts

### 2.2 Evaluation Metrics
- Accuracy per task type
- Confusion matrix (which tasks get confused?)
- Inference latency (must be <10ms for practical use)

### 2.3 Deliverables
- `models/task_classifier.pkl` - Trained classifier
- `experiments/02_task_classification.ipynb` - Evaluation notebook
- `results/classification_accuracy.json` - Metrics

---

## Phase 3: Difficulty Assessment (Week 3)

### 3.1 Automatic Metrics
Compute per prompt:

1. **Perplexity**: Use base Qwen model to compute PPL
   - Low PPL (<10) → Easy
   - Medium PPL (10-30) → Medium
   - High PPL (>30) → Hard

2. **Length**: Token count (longer = harder)
   - Short (<50 tokens) → Easy
   - Medium (50-150 tokens) → Medium
   - Long (>150 tokens) → Hard

3. **Syntactic Complexity**:
   - Number of clauses
   - Nested structures
   - Rare token frequency

### 3.2 Combined Score
```python
difficulty_score = 0.5 * normalized_ppl + 0.3 * normalized_length + 0.2 * syntactic_complexity
```

### 3.3 Human Annotation
- Manually label 200 prompts (40 per task)
- Use to validate automatic metrics
- Compute correlation: automatic vs. human labels

### 3.4 Deliverables
- `models/difficulty_assessor.pkl` - Scoring model
- `data/difficulty_labels.json` - Human annotations
- `experiments/03_difficulty_assessment.ipynb` - Analysis notebook

---

## Phase 4: Task-Aware Routing Algorithm (Weeks 4-5)

### 4.1 Algorithm Design

#### Input:
- `prompt`: User query
- `device_state`: {battery_level, thermal_state, available_memory}
- `task_type`: From classifier
- `difficulty`: From assessor

#### Output:
- `selected_experts`: List of expert IDs to activate

#### Routing Policy:
```python
def task_aware_routing(prompt, device_state, task_type, difficulty):
    """
    Novel routing algorithm that considers task + device state
    """
    # 1. Determine base k from device constraints
    if device_state.battery_level < 20:
        base_k = 1  # Power saving mode
    elif device_state.battery_level > 50 and device_state.thermal == "normal":
        base_k = 2  # Performance mode
    else:
        base_k = 1.5  # Balanced (sometimes 1, sometimes 2)

    # 2. Adjust based on task difficulty
    if difficulty == "hard" and device_state.battery_level > 30:
        k = min(2, base_k + 0.5)  # Can use 2 experts
    elif difficulty == "easy":
        k = max(1, base_k - 0.5)  # Save compute
    else:
        k = base_k  # Medium difficulty, use base

    # 3. Task-specific expert selection (if we have specialization data)
    # This is where we use expert specialization analysis!
    if task_type == "coding":
        # Pre-computed: coding tasks mostly use experts [0, 3]
        preferred_experts = [0, 3]
    elif task_type == "math":
        preferred_experts = [1, 2]
    elif task_type == "creative":
        preferred_experts = [2, 3]
    else:
        preferred_experts = None  # No preference, use standard routing

    # 4. Final selection
    if preferred_experts:
        # Use preferred experts if available
        selected_experts = preferred_experts[:int(k)]
    else:
        # Fall back to standard top-k routing
        selected_experts = standard_top_k_routing(prompt, k)

    return selected_experts
```

### 4.2 Implementation Steps

1. **Expert Specialization Analysis** (pre-computation)
   - Run inference on training set with standard top-2 routing
   - Track which experts activate for each task type
   - Build expert preference matrix: `[5 tasks × 4 experts]`
   - Save to `data/expert_preferences.json`

2. **Routing Policy Training**
   - Start with rule-based policy (above)
   - Optionally: Use RL to optimize (PPO)
   - Reward: `-0.7 * energy - 0.3 * accuracy_loss`

3. **Baselines to Compare**
   - **Static Top-1**: Always k=1
   - **Static Top-2**: Always k=2 (your current implementation)
   - **Ada-K** (ICLR 2025): Difficulty-aware only, no device awareness
   - **Oracle**: Perfect expert selection (upper bound)

### 4.3 Deliverables
- `models/task_aware_router.pkl` - Routing policy
- `data/expert_preferences.json` - Per-task expert usage statistics
- `experiments/04_routing_implementation.ipynb` - Development notebook

---

## Phase 5: Simulation & Evaluation (Week 6)

### 5.1 Evaluation Framework
```python
class RoutingEvaluator:
    def __init__(self, model, test_set):
        self.model = model
        self.test_set = test_set  # 200 labeled prompts

    def evaluate_routing_method(self, routing_method, device_states):
        """
        routing_method: function(prompt, device_state) -> expert_ids
        device_states: list of simulated device states
        """
        results = []
        for prompt in self.test_set:
            for device_state in device_states:
                # Get routing decision
                expert_ids = routing_method(prompt, device_state)

                # Run inference
                start_time = time.time()
                output = self.model.generate(prompt, expert_mask=expert_ids)
                latency_ms = (time.time() - start_time) * 1000

                # Compute metrics
                energy_joules = self.estimate_energy(expert_ids, latency_ms)
                accuracy = self.compute_accuracy(prompt, output)

                results.append({
                    "prompt": prompt,
                    "device_state": device_state,
                    "expert_ids": expert_ids,
                    "latency_ms": latency_ms,
                    "energy_joules": energy_joules,
                    "accuracy": accuracy
                })

        return pd.DataFrame(results)

    def estimate_energy(self, expert_ids, latency_ms):
        """
        Estimate energy consumption based on:
        - Number of experts activated
        - Inference time
        - Model size (600M params)
        """
        # Simplified model: E = P × t
        # Power per expert: ~1W (estimated for mobile CPU)
        power_watts = len(expert_ids) * 1.0
        energy_joules = power_watts * (latency_ms / 1000.0)
        return energy_joules
```

### 5.2 Device State Simulation
Create realistic device scenarios:

```python
device_states = [
    # Battery scenarios
    {"battery_level": 90, "thermal": "normal", "memory_mb": 4096},  # Full battery
    {"battery_level": 50, "thermal": "normal", "memory_mb": 4096},  # Half battery
    {"battery_level": 15, "thermal": "normal", "memory_mb": 4096},  # Low battery
    {"battery_level": 50, "thermal": "critical", "memory_mb": 4096},  # Thermal throttle
    {"battery_level": 50, "thermal": "normal", "memory_mb": 2048},  # Memory constrained
]
```

### 5.3 Metrics to Track

Per routing method:
- **Energy**: Joules per 100 prompts
- **Latency**: ms per prompt (P50, P95, P99)
- **Accuracy**: Task-specific accuracy
- **Expert Utilization**: % of time each expert is used
- **Load Balance**: Gini index of expert usage

### 5.4 Deliverables
- `experiments/05_simulation_evaluation.ipynb` - Evaluation notebook
- `results/simulation_results.json` - Raw metrics
- `results/comparison_table.csv` - Comparison across baselines

---

## Phase 6: Mobile Deployment (Weeks 7-10)

### 6.1 Model Conversion
Convert TinyMoE to mobile format:

```bash
# Option 1: MLC LLM (recommended)
python convert_to_mlc.py \
    --model ./tinymoe-qwen-0.6b \
    --quantization q4f32_1 \
    --output TinyMoE-Qwen-MLC

# Option 2: Core ML (iOS)
python convert_to_coreml.py \
    --model ./tinymoe-qwen-0.6b \
    --output TinyMoE-Qwen.mlmodelc
```

### 6.2 iOS App Development
Create simple test app:

**Features**:
- Text input for prompts
- Task classification display
- Routing decision display
- Real-time energy/latency metrics
- Comparison mode (static vs. adaptive routing)

**Tech Stack**:
- Swift 5.9
- SwiftUI for UI
- Core ML for inference
- iOS Energy Log for power measurement

### 6.3 Android App Development
Equivalent Android app:

**Features**: Same as iOS
**Tech Stack**:
- Kotlin
- Jetpack Compose for UI
- TensorFlow Lite for inference
- Android Battery Stats API

### 6.4 Real-Device Testing

**Devices**:
- iOS: iPhone 15 Pro (A17 Pro chip)
- Android: Samsung Galaxy S24 (Snapdragon 8 Gen 3)

**Testing Protocol**:
1. Fully charge device
2. Run 100 prompts per routing method
3. Measure:
   - Battery drain (%)
   - CPU usage (%)
   - Memory usage (MB)
   - Inference latency (ms)
   - User perception (quality)

### 6.5 Deliverables
- `mobile/ios/TinyMoEDemo/` - iOS app source code
- `mobile/android/TinyMoEDemo/` - Android app source code
- `experiments/06_mobile_deployment.ipynb` - Deployment notebook
- `results/mobile_energy_data.csv` - Real device measurements

---

## Phase 7: User Study (Weeks 11-12)

### 7.1 Study Design
- **Participants**: 50 users (mixed technical backgrounds)
- **Duration**: 2 weeks each
- **Tasks**: Real-world usage (code help, math homework, creative writing)

### 7.2 A/B Testing
- **Group A** (n=25): Static top-2 routing (baseline)
- **Group B** (n=25): Task-aware routing (our method)

### 7.3 Metrics Collected
- **Quantitative**:
  - Battery drain per session (%)
  - Average latency (ms)
  - App crash rate
  - Task completion rate

- **Qualitative**:
  - Satisfaction survey (Likert 1-5)
  - Quality perception (Is the model smart?)
  - Speed perception (Does it feel fast?)
  - Open feedback

### 7.4 Analysis
- Statistical tests: t-test for energy, latency
- Survey analysis: Mean satisfaction scores
- Correlation: Energy savings vs. satisfaction

### 7.5 Deliverables
- `experiments/07_user_study.ipynb` - Analysis notebook
- `results/user_survey_data.csv` - Survey responses
- `results/user_study_summary.pdf` - Statistical analysis

---

## Phase 8: Paper Writing (Weeks 11-12)

### 8.1 Target Venue
**MLSys 2026** (Machine Learning Systems)

### 8.2 Paper Structure

**Title**: "Task-Aware Routing for Tiny Mixture-of-Experts Models on Resource-Constrained Devices"

**Abstract** (250 words)
- Problem: Mobile deployment of LLMs
- Gap: No task-aware routing for tiny MoE
- Solution: Task + device aware routing
- Results: 32% energy savings, <2% accuracy loss

**Introduction** (2 pages)
- Motivation: Mobile AI boom, on-device LLMs
- Challenge: Energy consumption on mobile
- Gap: Existing routing ignores task + device state
- Contribution: First task-aware routing for sub-3B MoE

**Background** (1 page)
- MoE architecture
- Routing mechanisms (top-k, Ada-K)
- Resource-constrained inference

**Method** (3 pages)
- Task classifier (Section 3.1)
- Difficulty assessor (Section 3.2)
- Task-aware routing algorithm (Section 3.3)
- Expert specialization analysis (Section 3.4)

**Experiments** (3 pages)
- Setup: Model, datasets, baselines
- Simulation results (Section 4.1)
- Mobile deployment results (Section 4.2)
- User study results (Section 4.3)

**Discussion** (1 page)
- Why task-aware routing works
- Limitations
- Future work

**Conclusion** (0.5 pages)

### 8.3 Deliverables
- `paper/mlsys2026_tinymoe.tex` - LaTeX source
- `paper/mlsys2026_tinymoe.pdf` - Compiled PDF
- `paper/references.bib` - Bibliography
- `paper/figures/` - All figures (plots, tables)

---

## Summary Timeline

| Week | Phase | Deliverable |
|------|-------|-------------|
| 1-2 | Data Preparation | 1000 labeled prompts |
| 3 | Task Classifier | 90%+ accuracy classifier |
| 3 | Difficulty Assessor | Automatic scoring model |
| 4-5 | Routing Algorithm | Task-aware routing policy |
| 6 | Simulation | Comparison vs baselines |
| 7-10 | Mobile Deployment | iOS + Android apps |
| 11-12 | User Study | 50 participants, results |
| 11-12 | Paper Writing | MLSys 2026 submission |

---

## Dependencies

### Software
- Python 3.10+
- PyTorch 2.1+
- Transformers 4.35+
- scikit-learn (classifiers)
- Xcode 15+ (iOS development)
- Android Studio (Android development)

### Hardware
- NVIDIA GPU (for initial development)
- iPhone 15 Pro or newer (iOS testing)
- Samsung Galaxy S24 or equivalent (Android testing)
- Power meter (optional, for ground-truth energy)

### Datasets
- MBPP (coding)
- GSM8K (math)
- Alpaca (instruction following)
- SQuAD (factual)
- Custom creative writing prompts

---

## Risk Mitigation

| Risk | Probability | Impact | Mitigation |
|------|-------------|--------|------------|
| Task classifier low accuracy | Medium | High | Use ensemble, fallback to LLM |
| Energy measurement noise | High | Medium | Repeat measurements, use statistical tests |
| Mobile deployment issues | Medium | High | Start with simulation, fallback to proxy metrics |
| User study low participation | Low | Medium | Offer incentives, use internal testers first |
| Negative results (no savings) | Low | High | Still publish (null results are valuable!) |

---

## Success Criteria

✅ **Minimum Viable Paper**:
- Task classifier with >85% accuracy
- Simulation showing 20%+ energy savings
- At least one mobile deployment (iOS or Android)

✅ **Strong Paper**:
- Task classifier with >90% accuracy
- 30%+ energy savings in simulation
- Both iOS and Android deployment
- User study with 30+ participants

✅ **Best Case**:
- 35%+ energy savings
- Significant improvements in user satisfaction
- Industry interest (Apple, Google, etc.)
