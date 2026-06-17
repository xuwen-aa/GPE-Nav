# GPE-Nav 实验工程 README

## 1. 项目定位

GPE-Nav 是一个面向 **Object Goal Navigation（ObjectNav）** 的实验系统。任务目标是：智能体在未知室内环境中，根据给定目标物体类别进行探索，并最终找到目标物体。

GPE-Nav 的核心是学习：

> **Goal-conditioned Frontier Ranking over Online Topological Memory**

也就是说，在目标尚不可见时，智能体面对多个候选 frontier，模型需要学习判断：

> 当前哪个 frontier 最值得探索？

形式化地，在高层决策时刻 $t$，模型选择：

\[
f_t^*
=
\arg\max_{f_k \in \mathcal{F}_t}
\hat{V}_\theta(f_k \mid \mathcal{G}_t, c)
\]

其中：

- $\mathcal{F}_t$：当前候选 frontier 集合；
- $f_k$：第 $k$ 个候选 frontier；
- $\mathcal{G}_t$：Online Decision Graph；
- $c$：目标物体类别；
- $\hat{V}_\theta$：学习得到的 frontier value predictor。

---

## 2. 方法核心

GPE-Nav 将 ObjectNav 中目标不可见阶段的探索问题，转化为一个 **frontier ranking learning problem**。

整体思想如下：

```text
RGB-D observation + pose
        ↓
lightweight occupancy / explored mask
        ↓
frontier extraction
        ↓
Online Decision Graph update
        ↓
GNN + goal conditioning
        ↓
frontier value prediction
        ↓
select best frontier
        ↓
local planner execution
```

其中，学习目标来自离线构造的 progress-based oracle labels，而不是 shortest-path imitation。

---

## 3. 关键设计原则

### 3.1 不是 dense semantic map

GPE-Nav 不维护 dense semantic map 作为决策表示。

但系统仍然维护一个轻量的 occupancy / explored mask，用于：

- frontier detection；
- local planning；
- $\Delta A$ 计算；
- counterfactual rollout label generation。

正确理解是：

> No dense semantic map for decision representation; lightweight occupancy mask for frontier extraction and planning.

---

### 3.2 不是 end-to-end action policy

GPE-Nav 不直接从 RGB-D 输入预测 MoveAhead / RotateRight / Stop 等低层动作。

模型学习的是高层选择：

```text
which frontier should be explored next?
```

低层导航由共享的 deterministic local planner 执行。

---

### 3.3 不是 shortest-path oracle imitation

GPE-Nav 的主监督信号不是：

\[
-d_{\text{sp}}(f_k, \mathcal{R}_g)
\]

而是通过 counterfactual rollout 得到的 progress-based utility：

\[
U(f_k)
=
\alpha I_{\text{goal}}(f_k)
+
\beta \widetilde{\Delta A}(f_k)
+
\gamma \widetilde{\Delta F}(f_k)
-
\eta \widetilde{C}(f_k)
-
\lambda I_{\text{low}}(f_k)
\]

该 utility 衡量的是选择某个 frontier 后实际带来的探索进展，而不是它在全局 oracle 地图中距离目标有多近。

---

## 4. 实验模块

整个实验工程分为七个模块。

```text
Module 1: Perception & Frontier Extraction
Module 2: Online Decision Graph Construction
Module 3: Low-Utility Region Modeling
Module 4: Progress-Based Oracle Label Generation
Module 5: Goal-Conditioned Frontier Ranking Model
Module 6: Training Pipeline
Module 7: Online Inference & Evaluation
```

### Module 1: Perception & Frontier Extraction

输入：

```text
RGB-D observation
agent pose
```

输出：

```text
OccupancyMap
FrontierFeatures
```

功能包括：

- depth back-projection；
- scene-level fixed-size occupancy grid update；
- frontier cell detection；
- frontier clustering；
- frontier feature extraction；
- deterministic K_max frontier prefiltering。

---

### Module 2: Online Decision Graph Construction

维护在线拓扑记忆：

\[
\mathcal{G}_t=(\mathcal{V}_t,\mathcal{E}_t)
\]

节点类型：

```text
DecisionNode
FrontierFeatures
LowUtilityNode
```

边类型：

```text
TrajEdge
SpatialEdge
AffiliationEdge
FailEdge
```

Online Decision Graph 是模型的结构化输入，用于记录智能体的探索历史、候选 frontier、低收益区域和不同节点之间的拓扑关系。

---

### Module 3: Low-Utility Region Modeling

当某次探索满足以下条件时，将其标记为 low-utility：

\[
I_{\text{low}}(f_k)
=
\mathbb{1}
[
\Delta A(f_k)<\tau_A
\land
\Delta F(f_k)=0
\land
I_{\text{goal}}(f_k)=0
]
\]

该规则只使用 observable progress，不使用 oracle distance。

---

### Module 4: Progress-Based Oracle Label Generation

Module 4 是 learning 监督信号的来源。

对于每个 target-invisible decision state：

\[
s_t=(\mathcal{G}_t,\mathcal{F}_t,c,p_t,M_t)
\]

对每个候选 frontier $f_k$ 执行 counterfactual rollout：

```text
restore decision state
        ↓
plan to frontier using shared local planner
        ↓
execute fixed observation routine
        ↓
update occupancy and frontiers
        ↓
compute I_goal, ΔA, ΔF, C, I_low
        ↓
compute U(f_k)
```

所有候选 frontier 的 utility 被转化为：

- listwise ranking label $\pi^*$；
- soft label $q$。

当 $|\mathcal{F}_t|<2$ 时，该 state 不参与 ranking-loss 训练。

---

### Module 5: Goal-Conditioned Frontier Ranking Model

模型输入：

```text
DecisionGraph
frontier_ids
target_category
```

模型输出：

```text
frontier_id -> predicted value
```

推荐结构：

```text
multi-relation GNN encoder
        ↓
goal conditioning / FiLM
        ↓
frontier value head
```

模型不得访问：

```text
RolloutResult
FrontierUtility
TrainingSample utilities
oracle shortest path
target position
```

---

### Module 6: Training Pipeline

训练样本为：

\[
(\mathcal{G}_t,\mathcal{F}_t,c,\pi^*,q)
\]

主损失建议使用：

\[
\mathcal{L}_{\text{ListMLE@m}}
\]

其中 $m=3$ 可作为默认设置。

训练阶段模型输入只能是：

```text
graph
frontier_ids
target_category
```

ranking、soft label、utilities 只能作为 supervision target。

---

### Module 7: Online Inference & Evaluation

推理时流程为：

```text
receive RGB-D observation
        ↓
update occupancy
        ↓
detect frontiers
        ↓
prefilter frontiers
        ↓
update decision graph
        ↓
score frontiers using GPE-Nav model
        ↓
select argmax frontier
        ↓
execute shared local planner
```

推理阶段禁止：

```text
online LLM/VLM calls
target position
oracle shortest path to target
full navigation oracle
dense semantic map as decision representation
```

---

## 5. 共享代码路径要求

实验工程中最重要的原则是：

> labeling 和 inference 必须共享 perception / graph / frontier prefilter / local planner。

必须共享的模块包括：

```text
perception.update_occupancy
perception.detect_frontiers
perception.extract_features
perception.prefilter_frontiers
graph.update_graph
graph.mark_low_utility
planner.plan_to_frontier
planner.observation_routine
```

不能出现：

```text
labeling-specific planner
inference-specific planner
labeling-specific frontier detector
inference-specific frontier detector
```

否则训练标签和部署环境不一致，实验结论不成立。

---

## 6. OccupancyMap 设计

GPE-Nav 使用 **scene-level fixed-size occupancy grid**。

推荐字段：

```python
grid: np.ndarray
resolution: float
origin: Tuple[float, float]
scene_id: str
padding: float
fixed_size: bool = True
```

选择固定网格的原因：

- world-to-grid 映射稳定；
- counterfactual rollout restore 更可靠；
- $\Delta A$ 计算一致；
- cache key 更容易定义；
- labeling 和 inference 更容易保持一致。

允许在初始化阶段使用 scene bounds 或 reachable positions 辅助确定 grid 范围，但 planner 不能使用 reachable positions 进行规划。

---

## 7. Feature Dimension Contract

默认特征维度建议固定为：

```yaml
feature_dims:
  frontier_position_dim: 3
  frontier_normal_dim: 2
  frontier_scale_dim: 1
  frontier_visual_dim: 128
  frontier_semantic_dim: 32
  decision_pano_dim: 128
```

说明：

- `frontier_visual_dim`：frontier 局部视觉特征维度；
- `frontier_semantic_dim`：局部语义直方图维度；
- `decision_pano_dim`：decision node panorama feature 维度。

如果 raw visual encoder 输出 512 维，可以在进入图模型前投影到 128 维。

---

## 8. 推荐项目结构

```text
gpe_nav/
├── configs/
│   ├── env.yaml
│   ├── data.yaml
│   ├── rollout.yaml
│   ├── graph.yaml
│   ├── model.yaml
│   ├── training.yaml
│   └── eval.yaml
│
├── envs/
│   ├── thor_env.py
│   └── state_manager.py
│
├── perception/
│   ├── occupancy.py
│   ├── frontier_detection.py
│   ├── frontier_features.py
│   └── frontier_prefilter.py
│
├── graph/
│   ├── decision_graph.py
│   ├── graph_update.py
│   └── low_utility.py
│
├── planner/
│   └── local_planner.py
│
├── data/
│   ├── collectors/
│   ├── snapshots/
│   └── label_dataset.py
│
├── labeling/
│   ├── decision_state.py
│   ├── rollout.py
│   ├── progress_metrics.py
│   ├── utility.py
│   └── dataset_builder.py
│
├── models/
│   ├── gnn_encoder.py
│   ├── goal_conditioning.py
│   ├── value_head.py
│   └── gpe_nav_model.py
│
├── training/
│   ├── dataset.py
│   ├── losses.py
│   ├── trainer.py
│   └── train.py
│
├── inference/
│   └── agent.py
│
├── evaluation/
│   ├── metrics.py
│   ├── baselines.py
│   └── run_eval.py
│
├── tests/
│   ├── test_restore_consistency.py
│   ├── test_label_determinism.py
│   ├── test_prefilter_consistency.py
│   ├── test_planner_shared_path.py
│   └── test_train_inference_consistency.py
│
└── scripts/
    ├── collect_snapshots.py
    ├── build_labels.py
    ├── train_model.py
    └── evaluate.py
```

---

## 9. 核心数据类型

### Pose

表示 AI2-THOR 中可恢复的 agent pose：

```python
Pose(
    x: float,
    y: float,
    z: float,
    rotation_y: float,
    horizon: float,
    standing: bool
)
```

---

### Observation

表示 RGB-D 观测：

```python
Observation(
    rgb: np.ndarray,
    depth: np.ndarray,
    segmentation: Optional[np.ndarray],
    pose: Optional[Pose],
    step_index: int,
    raw_metadata: Optional[dict]
)
```

`raw_metadata` 可用于 target visibility check，但不能作为模型输入。

---

### FrontierFeatures

表示候选 frontier：

```python
FrontierFeatures(
    frontier_id: str,
    position: np.ndarray,
    normal: np.ndarray,
    scale: float,
    visual_feature: np.ndarray,
    semantic_feature: np.ndarray,
    status: FrontierStatus,
    discovered_by: Optional[str]
)
```

对应方法中的：

\[
x_k,\ n_k,\ s_k,\ v_k^{vis},\ v_k^{sem}
\]

---

### DecisionGraph

表示在线拓扑记忆：

```python
DecisionGraph(
    decision_nodes,
    frontier_nodes,
    low_utility_nodes,
    traj_edges,
    spatial_edges,
    affiliation_edges,
    fail_edges,
    metadata
)
```

---

### DecisionState

表示 Module 4 使用的 snapshot：

```python
DecisionState(
    graph,
    occupancy,
    frontier_set,
    target_category,
    pose,
    step_index,
    visited_decision_ids,
    scene_name,
    episode_id,
    decision_id
)
```

其中：

```python
DecisionState.is_valid_for_ranking()
```

应检查 active frontiers 数量是否不少于 2。

---

### PlannerResult

local planner 的统一返回类型：

```python
PlannerResult(
    frontier_id: str,
    actions: List[str],
    reached: bool,
    cost: int,
    failure_reason: str
)
```

`PlannerResult` 必须同时被 Module 4 labeling 和 Module 7 inference 使用。

---

### TrainingSample

训练样本类型：

```python
TrainingSample(
    graph,
    frontier_ids,
    target_category,
    ranking,
    soft_label,
    utilities,
    low_utility_flags,
    scene_name,
    episode_id,
    decision_id,
    step_index,
    config_hash,
    code_version
)
```

注意：

```text
ranking / soft_label / utilities / low_utility_flags
```

是监督信息，不能进入模型 forward。

---

## 10. 核心接口

### EnvInterface

AI2-THOR wrapper：

```python
reset(scene_name)
step(action, **kwargs)
get_pose()
get_metadata()
get_reachable_positions()
teleport(pose)
```

其中 `get_reachable_positions()` 只允许用于：

```text
episode sampling
scene-level occupancy grid initialization
sanity check
```

不能用于 planner。

---

### StateManagerInterface

用于 snapshot / restore / branch：

```python
snapshot(...)
restore(env, state) -> DecisionState
branch(env, state) -> ContextManager[DecisionState]
```

推荐使用方式：

```python
with state_manager.branch(env, state) as branch_state:
    result = rollout(env, branch_state, frontier)
```

这样可以避免 side branch 污染主轨迹。

---

### PerceptionInterface

```python
initialize_occupancy_map(scene_name, resolution, padding)
update_occupancy(occupancy, obs)
detect_frontiers(occupancy, pose)
extract_features(occupancy, obs, frontier_cells)
prefilter_frontiers(frontiers, pose, k_max)
```

`prefilter_frontiers()` 必须 deterministic，并且 labeling / inference 共用。

---

### GraphInterface

```python
update_graph(graph, obs, pose, frontiers, step_index)
mark_low_utility(graph, source_decision_id, delta_area, delta_frontiers, i_goal, tau_area, step_index)
```

---

### PlannerInterface

```python
plan_to_frontier(occupancy, pose, frontier, h_nav_max) -> PlannerResult
observation_routine(h_obs) -> List[str]
```

planner 禁止使用：

```text
target position
oracle shortest path
EnvInterface.get_reachable_positions()
full navmesh for planning
```

---

### LabelingInterface

```python
rollout(env, state_manager, perception, graph_mod, planner, state, frontier, config)
compute_utility(results, config)
build_training_sample(state, utilities, tau)
```

---

### ModelInterface

```python
forward(graph, frontier_ids, category) -> Dict[str, float]
```

模型输入只能是：

```text
DecisionGraph
frontier_ids
target category
```

---

## 11. 实验运行流程

### 11.1 收集 decision state snapshots

```bash
python scripts/collect_snapshots.py --config configs/data.yaml
```

输出：

```text
outputs/snapshots/
```

---

### 11.2 构建 progress-based labels

```bash
python scripts/build_labels.py --config configs/rollout.yaml
```

输出：

```text
outputs/label_dataset/
```

---

### 11.3 训练模型

```bash
python scripts/train_model.py --config configs/training.yaml
```

输出：

```text
outputs/checkpoints/
```

---

### 11.4 在线评估

```bash
python scripts/evaluate.py --config configs/eval.yaml
```

输出：

```text
outputs/eval/
```

---

## 12. 评价指标

### ObjectNav 指标

```text
Success Rate (SR)
SPL
Average Steps
Average Path Length
```

### Ranking 指标

```text
Rank Acc@1
Rank Acc@3
NDCG@K
```

### Efficiency 指标

```text
average graph nodes
average graph edges
inference time per high-level decision
number of frontier switches
labeling cost per sample
```

---

## 13. Baselines

### Heuristic Frontier Baselines

```text
Random Frontier
Nearest Frontier
Max-Area Frontier
Information-Gain Frontier
```

### Dense Semantic Mapping Baselines

```text
SemExp-style baseline
Active Neural SLAM-style baseline
```

### End-to-End Policy Baselines

```text
DD-PPO-style policy
NaviFormer-style policy
```

### Foundation Model Baselines

```text
VLM/LLM-based frontier selection
SG-Nav / NavGPT style baselines
```

具体是否实现，取决于实验资源和复现成本。

---

## 14. Ablation Studies

推荐消融：

```text
GPE-Nav w/o graph memory
GPE-Nav w/o goal conditioning
GPE-Nav w/o low-utility nodes
GPE-Nav w/o failure edges
GPE-Nav w/o multi-relation edges
GPE-Nav with pairwise loss
GPE-Nav with shortest-path label
GPE-Nav with progress-based label
heuristic frontier vs learned frontier ranking
```

重点验证：

```text
progress-based learning target 是否有效；
Online Decision Graph 是否有效；
goal conditioning 是否有效；
low-utility memory 是否有效。
```

---

## 15. 必须通过的测试

在大规模数据生成前，必须先通过：

```text
test_restore_consistency.py
test_label_determinism.py
test_prefilter_consistency.py
test_planner_shared_path.py
test_train_inference_consistency.py
```

### Restore consistency

同一个 snapshot + 同一个 frontier 重复 rollout，以下结果必须一致：

```text
I_goal
Delta_A
Delta_F
C
I_low
```

不比较 raw RGB 像素，只比较 occupancy / frontier / progress 层结果。

### Prefilter consistency

labeling 和 inference 必须调用同一个 frontier prefilter。

### Planner shared path

labeling rollout 和 online inference 必须调用同一个 planner 实现。

---

## 16. Cache 规则

counterfactual rollout 成本较高，因此可以缓存 rollout 结果。

cache key 必须包含：

```text
scene_name
episode_id
decision_id
frontier_id
config_hash
planner_version
perception_version
graph_version
code_version
```

如果 planner / perception / graph 代码变化，旧 cache 必须失效。

---

## 17. 推荐实现顺序

推荐按以下顺序实现：

```text
1. types.py / interfaces.py
2. configs/*.yaml
3. envs/thor_env.py
4. envs/state_manager.py
5. perception/occupancy.py
6. perception/frontier_detection.py
7. perception/frontier_prefilter.py
8. planner/local_planner.py
9. graph/decision_graph.py / graph_update.py
10. labeling/rollout.py
11. labeling/utility.py
12. tests for restore / determinism / prefilter / planner
13. data collection
14. model + training
15. online inference + evaluation
```

不要先写 GNN。  
先保证 snapshot、restore、frontier、planner、label 都稳定。

---

## 18. 当前工程状态

当前阶段目标是：

```text
锁定实验接口；
固定数据结构；
统一 labeling 与 inference 的共享模块；
准备实现 AI2-THOR 最小闭环。
```

下一阶段建议先实现：

```text
EnvInterface
StateManagerInterface
OccupancyMap initialization
Frontier detection
LocalPlanner
Counterfactual rollout labeler
```

完成后先用一个 scene、少量 episode 验证：

```text
restore 是否稳定；
label 是否可复现；
rollout 成本是否可接受；
Ranking labels 是否合理。
```
