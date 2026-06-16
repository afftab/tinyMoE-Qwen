# Task-Aware Routing for Tiny MoE on Resource-Constrained Devices

## Research Question
Can task-aware routing reduce energy consumption and latency for sub-3B MoE models on mobile devices while maintaining accuracy?

## Motivation
- **Gap**: No work on task-aware routing for tiny MoE (<3B parameters)
- **Novelty**: First routing framework that jointly optimizes for task complexity + device constraints
- **Impact**: Enables practical mobile deployment of MoE models with 20-30% energy savings

## Key Research Objectives

### 1. Develop Task-Aware Routing Algorithm
- Classify prompt difficulty (easy vs. hard)
- Map task types to expert subsets (coding → experts [0,3])
- Dynamic top-k selection based on task complexity

### 2. Device Resource Awareness
- Battery level adaptation (low battery → fewer experts)
- Thermal throttling detection (hot device → reduce compute)
- Memory constraints (expert swapping for limited RAM)

### 3. Real-Device Evaluation
- iOS deployment (iPhone 15 Pro)
- Android deployment (Samsung Galaxy S24)
- Energy profiling (mJ per 100 prompts)
- Latency measurement (ms per prompt)

## Expected Novel Findings
> "Task-aware routing achieves 32% energy reduction compared to static top-2 routing, with only 1.8% accuracy loss on reasoning tasks"

## Routing Algorithm (Concept)
```python
def task_aware_routing(prompt, device_state):
    # Classify task type
    task_type = classify_task(prompt)  # coding, math, creative, etc.

    # Assess difficulty
    difficulty = assess_complexity(prompt)  # easy, medium, hard

    # Check device constraints
    battery_level = device_state.battery
    thermal_state = device_state.thermal

    # Select experts
    if battery_level < 20% or thermal_state == "critical":
        k = 1  # Power saving mode
    elif difficulty == "hard" and battery_level > 30%:
        k = 2  # Full accuracy mode
    else:
        k = 1  # Balanced mode

    # Task-specific expert selection
    if task_type == "coding":
        selected_experts = [0, 3]  # Pre-determined coding experts
    elif task_type == "math":
        selected_experts = [1, 2]  # Pre-determined math experts
    else:
        selected_experts = top_k(prompt, k)  # Standard routing

    return selected_experts
```

## Datasets
- **Task Classification**: 1000 prompts across 5 categories
- **Difficulty Assessment**: Perplexity-based + human annotations
- **Energy Profiling**: Mobile devices with power APIs

## Evaluation Metrics
- **Energy**: Joules per 100 prompts (iOS Energy Log, Android Battery Stats)
- **Latency**: ms per prompt (end-to-end generation time)
- **Accuracy**: Task-specific benchmarks (MBPP for coding, GSM8K for math)
- **Expert Utilization**: % of experts activated per task
- **User Satisfaction**: Likert scale (1-5) in user study

## Baselines to Compare
1. **Static Top-1**: Always use 1 expert (baseline)
2. **Static Top-2**: Always use 2 experts (current SOTA)
3. **Ada-K Routing** (ICLR 2025): Complexity-aware but device-agnostic
4. **Oracle Routing**: Perfect expert selection (upper bound)
5. **Our Method**: Task + Device Aware Routing

## Publication Target
**MLSys 2026** (Systems focus) or **ICLR 2026 (Efficient ML Workshop)**

## Timeline: 12 weeks
- Week 1-2: Task classifier + difficulty assessment
- Week 3-4: Task-aware routing algorithm implementation
- Week 5-6: Device state monitoring infrastructure
- Week 7-8: Energy profiling on real devices
- Week 9-10: Mobile deployment (iOS + Android)
- Week 11-12: User study + paper writing

## Key Papers
1. Ada-K Routing (ICLR 2025) - Complexity-aware routing
2. Oracle-MoE (ICML 2025) - Memory-constrained inference
3. EdgeMoE (IEEE TC 2025) - Dynamic expert swapping
4. Upcycling LLMs to MoE (arXiv 2024)

## Why This Matters
- **Practical**: Enables real mobile MoE deployment (20-30% energy savings)
- **Novel**: First task + device aware routing for tiny MoE
- **Timely**: Mobile AI boom (Apple Intelligence, on-device LLMs)

## Challenges & Solutions
| Challenge | Solution |
|-----------|----------|
| Task classification overhead | Pre-compute task embeddings, cache routing decisions |
| Device state variability | Adaptive thresholds per device class |
| Expert load imbalance | Constrained optimization in routing policy |
| Energy measurement noise | Repeat measurements (n=100), statistical tests |

## Status
🔲 **Not Started** - Ready to begin when selected
