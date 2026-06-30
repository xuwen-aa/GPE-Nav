# GPE-Nav 实验安排所需代码文件清单

本文档用于梳理 GPE-Nav 在完成 Modules 1–9 后，为了真正支撑论文实验、消融实验、结果表格和可视化输出，还需要补充哪些工程代码文件。

当前状态：

```text
Module 1: Perception & Frontier Extraction
Module 2: Online Decision Graph Construction
Module 3: Low-Utility Region Modeling
Module 4: Progress-Based Oracle Label Generation
Module 5: Goal-Conditioned Frontier Ranking Model
Module 6: Training Pipeline
Module 7: Online Inference & Evaluation
Module 8: Shared Local Planner
Module 9: Experiment Logging & Visualization
```

接下来需要补的是 **实验编排层**，也就是把已有模块串成可重复运行的实验流程。

---

## 1. 实验工程总目标

实验代码需要支持以下任务：

```text
1. 生成 progress-supervised frontier ranking training samples
2. 训练 GNN+FiLM frontier ranker
3. 在 AI2-THOR iTHOR 上运行 GPE-Nav evaluation
4. 运行 ranker replacement ablation
5. 运行 component ablation
6. 运行 lightweight design analysis
7. 生成 SR / SPL / SSR / FSS / Time / Nodes / Edges / Memory 等统计
8. 导出论文表格和曲线
9. 选择并生成 case study
```

核心原则：

```text
方法模块不再大改；
实验层只负责配置、调度、记录、统计和导出。
```

---

## 2. 推荐新增目录结构

建议新增：

```text
experiments/
  __init__.py
  experiment_registry.py
  experiment_config.py
  scene_splits.py
  target_sets.py
  episode_sampler.py
  run_spec.py

baselines/
  __init__.py
  nearest_frontier.py
  progress_heuristic.py
  mlp_ranker.py
  gnn_no_film.py
  baseline_policy.py

ablation/
  __init__.py
  ranker_ablation.py
  component_ablation.py
  lightweight_analysis.py
  ablation_configs.py

metrics/
  __init__.py
  nav_metrics.py
  rank_metrics.py
  efficiency_metrics.py
  table_metrics.py

paper_outputs/
  __init__.py
  table_exporter.py
  figure_exporter.py
  case_selector.py

scripts/
  build_samples.py
  train_gpe_nav.py
  eval_gpe_nav.py
  run_ranker_ablation.py
  run_component_ablation.py
  run_lightweight_analysis.py
  export_paper_tables.py
  export_paper_figures.py
  select_case_studies.py
  run_all_smoke_experiments.py

configs/
  experiment.yaml
  scene_splits.yaml
  target_sets.yaml
  baselines.yaml
  ablations.yaml
  evaluation.yaml
  paper_outputs.yaml
```

---

## 3. P0：必须先补的代码文件

P0 是实验能不能跑起来的关键路径。

### 3.1 `experiments/scene_splits.py`

作用：统一管理 AI2-THOR iTHOR 的 train / val / test floorplans。

需要提供：

```python
def get_ithor_scene_splits() -> dict:
    ...

def get_scenes(split: str, room_type: str | None = None) -> list[str]:
    ...
```

推荐 split：

```text
Kitchen:      FloorPlan1-20 train, FloorPlan21-25 val, FloorPlan26-30 test
Living Room:  FloorPlan201-220 train, FloorPlan221-225 val, FloorPlan226-230 test
Bedroom:      FloorPlan301-320 train, FloorPlan321-325 val, FloorPlan326-330 test
Bathroom:     FloorPlan401-420 train, FloorPlan421-425 val, FloorPlan426-430 test
```

注意：最终以当前 AI2-THOR 版本可用场景为准。

---

### 3.2 `experiments/target_sets.py`

作用：统一管理每类房间的 target object categories。

需要提供：

```python
def get_target_categories(room_type: str | None = None) -> list[str]:
    ...

def is_valid_target(scene_name: str, target_category: str) -> bool:
    ...
```

可以先用保守 target set，后面根据 AI2-THOR metadata 自动过滤。

---

### 3.3 `experiments/episode_sampler.py`

作用：生成 evaluation / labeling episode spec。

需要定义：

```python
@dataclass
class EpisodeSpec:
    episode_id: str
    scene_name: str
    target_category: str
    initial_pose: Optional[dict] = None
    room_type: str = ""
    split: str = "test"
```

需要提供：

```python
def sample_episodes(
    split: str,
    num_episodes: int,
    seed: int,
    room_types: Optional[list[str]] = None,
    target_categories: Optional[list[str]] = None,
) -> list[EpisodeSpec]:
    ...
```

要求：

```text
1. deterministic seed
2. 支持按 split 采样
3. 支持按 room type 采样
4. 支持保存 episode list 到 json
5. 支持从 json 读取 episode list
```

---

### 3.4 `scripts/build_samples.py`

作用：离线生成 training samples。

调用链：

```text
ThorEnvAdapter
PerceptionPipeline
GraphUpdater
SharedLocalPlanner
Progress-based Oracle Labeler
SampleBuilder
sample_io.save_samples_pickle
```

CLI 示例：

```bash
python scripts/build_samples.py   --split train   --num-episodes 200   --out outputs/samples/train_samples.pkl   --stats outputs/samples/train_sample_stats.json   --seed 42
```

必须保存：

```text
outputs/samples/train_samples.pkl
outputs/samples/train_sample_stats.json
```

统计内容：

```json
{
  "num_episodes": 200,
  "num_decision_states": 1234,
  "num_samples": 980,
  "avg_frontiers": 4.7,
  "skip_single_frontier": true,
  "low_utility_ratio": 0.18
}
```

---

### 3.5 `scripts/train_gpe_nav.py`

作用：正式训练 GPE-Nav ranker。

它可以包装 Module 6 的 `training/train_ranker.py`，但需要增加实验记录。

CLI 示例：

```bash
python scripts/train_gpe_nav.py   --train-samples outputs/samples/train_samples.pkl   --val-samples outputs/samples/val_samples.pkl   --epochs 30   --checkpoint-dir outputs/checkpoints/gpe_nav   --log-dir outputs/logs/gpe_nav
```

必须保存：

```text
outputs/checkpoints/gpe_nav/frontier_ranker_last.pt
outputs/checkpoints/gpe_nav/frontier_ranker_best.pt
outputs/logs/gpe_nav/train_metrics.jsonl
outputs/logs/gpe_nav/val_metrics.jsonl
outputs/figures/training_curve.pdf
```

---

### 3.6 `scripts/eval_gpe_nav.py`

作用：正式评估 GPE-Nav。

调用链：

```text
EpisodeSampler
ThorEnvAdapter
PerceptionPipeline
GraphUpdater
SharedLocalPlanner
RankerPolicy
GPENavOnlineAgent
EpisodeRecorder
ResultSummarizer
```

CLI 示例：

```bash
python scripts/eval_gpe_nav.py   --split test   --checkpoint outputs/checkpoints/gpe_nav/frontier_ranker_best.pt   --num-episodes 200   --out-dir outputs/eval/gpe_nav   --save-traces
```

必须保存：

```text
outputs/eval/gpe_nav/episodes.jsonl
outputs/eval/gpe_nav/summary.json
outputs/eval/gpe_nav/per_room_summary.csv
outputs/eval/gpe_nav/per_target_summary.csv
outputs/traces/gpe_nav/*.json
```

---

## 4. P1：消融实验相关代码

P1 是论文 ablation 表格需要的实验代码。

---

### 4.1 `baselines/nearest_frontier.py`

对应 Ranker Ablation 的 R1。

逻辑：

```text
选择离 agent 当前 pose 最近的 frontier。
```

提供统一接口：

```python
class NearestFrontierPolicy:
    def select_frontier(self, graph, frontier_ids, target_category):
        ...
```

返回格式应兼容 Module 7：

```python
FrontierSelection(
    selected_frontier_id=...,
    scores={...},
    reason="nearest_frontier"
)
```

---

### 4.2 `baselines/progress_heuristic.py`

对应 Ranker Ablation 的 R2。

逻辑：

```text
根据 frontier scale / unknown ratio / low-utility flag 等启发式打分。
```

注意：不要使用 target object location。

接口：

```python
class ProgressHeuristicPolicy:
    def select_frontier(self, graph, frontier_ids, target_category):
        ...
```

---

### 4.3 `baselines/mlp_ranker.py`

对应 Ranker Ablation 的 R3。

逻辑：

```text
不使用 graph message passing，只对 frontier feature 单独打分。
```

可以复用 `models/graph_tensor.py` 的 node feature，但不走 GNN。

建议文件：

```text
baselines/mlp_ranker.py
models/mlp_frontier_ranker.py
```

---

### 4.4 `baselines/gnn_no_film.py`

对应 Ranker Ablation 的 R4。

逻辑：

```text
保留 GNN graph encoder，但移除 FiLM goal conditioning。
```

建议文件：

```text
models/gnn_ranker_no_film.py
```

---

### 4.5 `scripts/run_ranker_ablation.py`

作用：统一跑 R1–R5。

CLI 示例：

```bash
python scripts/run_ranker_ablation.py   --split test   --episodes configs/episodes/test_episodes.json   --checkpoint outputs/checkpoints/gpe_nav/frontier_ranker_best.pt   --out-dir outputs/eval/ranker_ablation
```

输出：

```text
outputs/eval/ranker_ablation/R1_nearest/summary.json
outputs/eval/ranker_ablation/R2_progress_heuristic/summary.json
outputs/eval/ranker_ablation/R3_mlp/summary.json
outputs/eval/ranker_ablation/R4_gnn_no_film/summary.json
outputs/eval/ranker_ablation/R5_gnn_film/summary.json
outputs/eval/ranker_ablation/table_ranker_ablation.csv
```

---

## 5. P1：Component Ablation 代码

论文里的 Component Ablation：

```text
C0 full model
C1 w/o topological memory
C2 w/o FiLM
C3 w/o GNN message passing
C4 w/o failure-association edges
```

建议文件：

```text
ablation/component_ablation.py
scripts/run_component_ablation.py
```

每个 variant 的实现策略：

```text
C0: 正常 GPE-Nav
C1: 每步只用当前 frontier，不保留历史 graph context
C2: 使用 GNN no FiLM
C3: 使用 MLP ranker
C4: GraphUpdater 不加入 fail_edges / low-utility association
```

输出：

```text
outputs/eval/component_ablation/C0_full/summary.json
outputs/eval/component_ablation/C1_no_memory/summary.json
outputs/eval/component_ablation/C2_no_film/summary.json
outputs/eval/component_ablation/C3_no_gnn/summary.json
outputs/eval/component_ablation/C4_no_fail_edges/summary.json
outputs/eval/component_ablation/table_component_ablation.csv
```

注意：

```text
Component ablation 最好每个 variant 单独训练对应 checkpoint。
如果来不及，可以先做 inference-time ablation，但论文里要如实描述。
```

---

## 6. P1：Lightweight Design Analysis 代码

论文里的 Lightweight Design Analysis：

```text
L1 full GPE-Nav
L2 adds explicit path-cost scoring
L3 dense grid memory
L4 dense semantic map memory
```

这部分容易工程量过大，建议务实处理。

### 6.1 推荐实现方式

先真实实现：

```text
L1 full GPE-Nav
L2 GPE-Nav + explicit path-cost penalty
```

对于 L3 / L4：

```text
如果没有真实 dense grid / dense semantic map baseline，
不要伪造。
可以改成 complexity analysis，而不是完整 navigation baseline。
```

建议文件：

```text
ablation/lightweight_analysis.py
metrics/efficiency_metrics.py
scripts/run_lightweight_analysis.py
```

需要统计：

```text
Time per decision
Number of graph nodes
Number of graph edges
Memory estimate
Number of frontier candidates
```

输出：

```text
outputs/eval/lightweight/L1_full/summary.json
outputs/eval/lightweight/L2_path_cost/summary.json
outputs/eval/lightweight/table_lightweight.csv
```

如果做 complexity-only：

```text
outputs/eval/lightweight/complexity_stats.csv
```

---

## 7. P0/P1：Metrics 代码

建议新增 `metrics/`，不要把所有指标都塞进 evaluation。

---

### 7.1 `metrics/nav_metrics.py`

负责导航指标：

```python
def compute_sr(records): ...
def compute_spl(records): ...
def compute_ssr(records): ...
def compute_fss(records): ...
def compute_revisit_rate(records): ...
```

其中：

```text
SR: success rate
SPL: success weighted by path length
SSR: search success rate / target-visible stage success
FSS: first-seen steps
```

---

### 7.2 `metrics/rank_metrics.py`

负责 ranking 指标：

```python
def acc_at_1(predicted_scores, target_ranking): ...
def ndcg_at_k(predicted_scores, target_scores, k=5): ...
def kendall_tau(predicted_order, target_order): ...
```

Ranker Ablation 里的 Acc@1 就来自这里。

---

### 7.3 `metrics/efficiency_metrics.py`

负责轻量分析：

```python
def estimate_graph_memory(num_nodes, num_edges, feature_dim): ...
def summarize_decision_time(trace_records): ...
def summarize_graph_size(trace_records): ...
```

输出给 Lightweight Design Analysis。

---

## 8. P1：论文输出导出代码

### 8.1 `paper_outputs/table_exporter.py`

作用：把 json/csv 结果导出成 LaTeX 表格片段。

需要支持：

```python
export_sota_table(...)
export_ranker_ablation_table(...)
export_component_ablation_table(...)
export_lightweight_table(...)
export_per_room_table(...)
```

输出：

```text
outputs/paper_tables/table_sota.tex
outputs/paper_tables/table_ranker_ablation.tex
outputs/paper_tables/table_component_ablation.tex
outputs/paper_tables/table_lightweight.tex
outputs/paper_tables/table_per_room.tex
```

---

### 8.2 `paper_outputs/case_selector.py`

作用：自动挑选 case study。

选择标准：

```text
1. GPE-Nav success
2. Nearest Frontier failure or FSS much larger
3. 有至少 3 个 decision steps
4. 有 low-utility / failed region 记录
5. trajectory 图清楚，不太短也不太长
```

输出：

```text
outputs/case_studies/selected_cases.json
```

---

### 8.3 `paper_outputs/figure_exporter.py`

作用：统一生成论文图。

包括：

```text
training_curve.pdf
case_study_compact.pdf
per_room_sr.pdf
lightweight_bar.pdf
```

---

## 9. 推荐配置文件

### 9.1 `configs/experiment.yaml`

```yaml
seed: 42
device: "auto"

episode:
  max_steps: 500
  num_train_episodes: 1000
  num_val_episodes: 200
  num_test_episodes: 200

evaluation:
  save_traces: true
  save_keyframes: false
  success_distance: 1.5
```

---

### 9.2 `configs/ablations.yaml`

```yaml
ranker_ablation:
  enabled: true
  variants:
    - R1_nearest_frontier
    - R2_progress_heuristic
    - R3_mlp_ranker
    - R4_gnn_no_film
    - R5_gnn_film

component_ablation:
  enabled: true
  variants:
    - C0_full
    - C1_no_memory
    - C2_no_film
    - C3_no_gnn
    - C4_no_fail_edges

lightweight_analysis:
  enabled: true
  variants:
    - L1_full
    - L2_path_cost
```

---

### 9.3 `configs/paper_outputs.yaml`

```yaml
tables:
  sota: true
  ranker_ablation: true
  component_ablation: true
  lightweight: true
  per_room: true

figures:
  training_curve: true
  case_study: true
  per_room_sr: true
  lightweight_bar: true
```

---

## 10. 推荐实验运行顺序

### Step 1：小规模 label 验证

```bash
python scripts/build_samples.py   --split train   --num-episodes 20   --out outputs/samples/debug_train_samples.pkl   --stats outputs/samples/debug_train_sample_stats.json   --seed 42
```

检查：

```text
样本数是否 > 0
平均 frontier 数是否合理
low-utility 比例是否合理
ranking 是否不是全 tie
```

---

### Step 2：小规模训练

```bash
python scripts/train_gpe_nav.py   --train-samples outputs/samples/debug_train_samples.pkl   --val-samples outputs/samples/debug_train_samples.pkl   --epochs 3   --checkpoint-dir outputs/checkpoints/debug   --log-dir outputs/logs/debug
```

检查：

```text
loss 能下降
val_acc1 不是 NaN
checkpoint 能保存
training_curve 能生成
```

---

### Step 3：小规模 evaluation

```bash
python scripts/eval_gpe_nav.py   --split test   --checkpoint outputs/checkpoints/debug/frontier_ranker_last.pt   --num-episodes 10   --out-dir outputs/eval/debug   --save-traces
```

检查：

```text
summary.json 存在
episodes.jsonl 存在
trace json 存在
topdown case study 能生成
```

---

### Step 4：正式生成训练集

```bash
python scripts/build_samples.py   --split train   --num-episodes 1000   --out outputs/samples/train_samples.pkl   --stats outputs/samples/train_sample_stats.json   --seed 42
```

---

### Step 5：正式训练

```bash
python scripts/train_gpe_nav.py   --train-samples outputs/samples/train_samples.pkl   --val-samples outputs/samples/val_samples.pkl   --epochs 30   --checkpoint-dir outputs/checkpoints/gpe_nav   --log-dir outputs/logs/gpe_nav
```

---

### Step 6：正式测试

```bash
python scripts/eval_gpe_nav.py   --split test   --checkpoint outputs/checkpoints/gpe_nav/frontier_ranker_best.pt   --num-episodes 200   --out-dir outputs/eval/gpe_nav   --save-traces
```

---

### Step 7：消融实验

```bash
python scripts/run_ranker_ablation.py   --split test   --episodes outputs/eval/test_episodes.json   --out-dir outputs/eval/ranker_ablation

python scripts/run_component_ablation.py   --split test   --episodes outputs/eval/test_episodes.json   --out-dir outputs/eval/component_ablation

python scripts/run_lightweight_analysis.py   --split test   --episodes outputs/eval/test_episodes.json   --out-dir outputs/eval/lightweight
```

---

### Step 8：导出论文表格和图片

```bash
python scripts/export_paper_tables.py   --result-root outputs/eval   --out-dir outputs/paper_tables

python scripts/export_paper_figures.py   --result-root outputs   --out-dir outputs/paper_figures
```

---

## 11. 最小可行实验版本

如果时间紧，最小可行版本只做这些文件：

```text
experiments/scene_splits.py
experiments/target_sets.py
experiments/episode_sampler.py

scripts/build_samples.py
scripts/train_gpe_nav.py
scripts/eval_gpe_nav.py
scripts/run_ranker_ablation.py
scripts/export_paper_tables.py

baselines/nearest_frontier.py
baselines/progress_heuristic.py

metrics/nav_metrics.py
metrics/rank_metrics.py
metrics/efficiency_metrics.py
```

最小可行论文实验：

```text
1. GPE-Nav main result
2. Ranker Replacement Ablation
3. Component Ablation 简化版
4. Lightweight statistics
5. Training curve
6. One case study
```

---

## 12. 不建议现在做的内容

以下内容暂时不要作为主线：

```text
1. 第三人称视频生成
2. dense semantic map baseline 的完整复现
3. 所有 SOTA 的统一复现
4. geodesic supervision ablation
5. 复杂 open-vocabulary object categories
6. Habitat / HM3D 迁移实验
```

这些会显著增加工程量，不适合作为当前 AAAI 初稿的必要实验。

---

## 13. 总结

接下来真正需要补的是：

```text
实验配置层：experiments/
baseline/ablation 层：baselines/ + ablation/
指标统计层：metrics/
论文导出层：paper_outputs/
脚本入口层：scripts/
```

优先级：

```text
P0：build_samples.py / train_gpe_nav.py / eval_gpe_nav.py
P1：ranker_ablation.py / component_ablation.py / metrics
P2：paper table exporter / case selector / lightweight analysis
P3：video / third-person camera / extra demo
```

核心原则：

```text
先保证能稳定生成 samples、训练 checkpoint、跑 eval summary。
再做消融和论文图表。
最后才做视频和展示材料。
```
