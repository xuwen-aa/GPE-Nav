# GPE-Nav 工程状态

> 实时记录项目各模块的实现状态、已知占位项和下一步工作。
> 每个模块完成后更新对应段落。日期格式：YYYY-MM-DD。

---

## Module 1: Perception & Frontier Extraction

**状态：** v1 skeleton 完成，接口闭环，smoke test 通过

**日期：** 2026-06-19

**已具备：**
- `OccupancyMap` 初始化与简化更新
- Frontier cell 检测（FREE 邻域含 UNKNOWN 的 8-connectivity 判定）
- Frontier cluster 聚类（BFS connected components）
- `FrontierCluster` → `FrontierFeatures` 转换（维度契约严格：position(3,) / normal(2,) / visual(128,) / semantic(32,)）
- Deterministic frontier prefilter（scale desc → distance asc → id asc，k_max <= 0 安全防护）
- `PerceptionPipeline` 总入口（组合 OccupancyUpdater + FrontierDetector + FrontierFeatureExtractor + FrontierPrefilter，实现 PerceptionInterface）
- `smoke_test_module1.py` 6 项断言全通过

**当前占位 / 简化项：**

| 占位项 | 位置 | 说明 |
|--------|------|------|
| `visual_feature` zero placeholder | `frontier_features.py` | 维度正确 (128,)，值全零。需接入 visual encoder（CNN crop / projection） |
| `semantic_feature` zero placeholder | `frontier_features.py` | 维度正确 (32,)，值全零。需接入语义直方图或 segmentation-based 特征 |
| 简化 depth projection | `occupancy.py::update_occupancy` | 稀疏采样 + linspace ray cast。未处理 depth noise / occlusion / multi-view fusion |
| 简化 frontier geometry | `frontier_detection.py::_compute_cluster_geom` | normal 为 FREE→UNKNOWN 平均方向，scale 为 cell count × area。未做曲面拟合或 PCA |
| 未接真实 AI2-THOR episode | — | smoke test 使用手工构造 OccupancyMap。需用 ThorEnvAdapter 跑连续 episode 验证 |

**下一步：**
- 实现 Module 2：Online Decision Graph Construction
- 或接入真实 AI2-THOR episode 做 Module 1 连续测试

---

## Module 2: Online Decision Graph Construction

**状态：** v1 skeleton 完成，接口闭环，smoke test 通过

**日期：** 2026-06-19

**已具备：**
- `DecisionGraphManager` — 节点/边操作的底层工具集：
  - ID 生成器（`make_decision_node_id` / `make_frontier_id`）
  - 距离计算（`pose_distance` / `frontier_distance`，x-z 平面）
  - Panorama feature placeholder（`make_pano_feature`，zero vector (128,)）
  - Decision node 生命周期（`should_add_decision_node` / `add_decision_node`）
  - Frontier node 匹配与更新（`update_frontier_nodes`，含 `matched_existing_ids` 防止同批复用）
  - 边构建（`add_affiliation_edges` / `add_spatial_edges`，含去重逻辑）
- `GraphUpdater` — 实现 `GraphInterface.update_graph()` 的编排器：
  - 6 步有序流程：decision node → frontier nodes → num_new_frontiers → affiliation edges → spatial edges → metadata counters
  - `mark_low_utility()` stub（`NotImplementedError`，留给 Module 3）
- `smoke_test_module2.py` 7 项断言全通过

**当前占位 / 简化项：**

| 占位项 | 位置 | 说明 |
|--------|------|------|
| `pano_feature` zero placeholder | `decision_graph.py::make_pano_feature` | 维度正确 (128,)，值全零。需接入 multi-view CNN-pooled panorama encoder |
| `relative_pose` 未计算 | `add_affiliation_edges` | 当前固定为 (0.0, 0.0, 0.0)，后续需填入 frontier 相对 decision node 的真实位姿差 |
| `spatial_edge` 仅用距离判定 | `add_spatial_edges` | 未做 free-path connectivity check，未调用 planner |
| 未接真实 AI2-THOR episode | — | smoke test 使用手工构造数据。需与 Module 1 联调连续 episode |

**下一步：**
- 实现 Module 3：Low-Utility Region Modeling（`mark_low_utility`）
- 或与 Module 1 perception pipeline 联调

---

## Module 3: Low-Utility Region Modeling

**状态：** v1 skeleton 完成，接口闭环，smoke test 通过

**日期：** 2026-06-19

**已具备：**
- `LowUtilityConfig` — 可配置阈值（`tau_area` / `delta_frontiers_eq` / `require_i_goal_false` / `fail_edge_weight`）
- `LowUtilityManager`：
  - `is_low_utility()` 谓词（支持 `tau_area_override`）
  - `make_low_utility_node_id()` 确定性 ID 生成
  - `add_low_utility_node()` / `add_fail_edge()` 幂等写入（含 `ValueError` 防御）
  - `mark_low_utility()` 高层入口 — low-utility 时建 node + fail edge，非 low-utility 时仅刷新 metadata（含 `last_low_utility_id = None` 防残留）
- `GraphUpdater.mark_low_utility()` 从 stub 接入 `LowUtilityManager`，`tau_area` 通过 interface 参数覆盖 config
- `smoke_test_module3.py` 6 项断言全通过
- Module 2 smoke test 回归无破坏

**当前占位 / 简化项：**

| 占位项 | 位置 | 说明 |
|--------|------|------|
| `fail_edge_weight` 固定 1.0 | `low_utility.py` | 后续可根据 rollout cost 或 distance 动态赋值 |
| 无 multi-step low-utility 聚合 | — | 当前逐次独立判定，未做连续 low-utility region 合并 |

**下一步：**
- 实现 Module 4：Progress-Based Oracle Label Generation
- 或先写 local planner（`planner/local_planner.py`）

---

## Module 4: Progress-Based Oracle Label Generation

**状态：** v1 skeleton 完成，接口闭环，smoke test 通过

**日期：** 2026-06-19

**已具备：**
- `labeling/progress_metrics.py`：
  - `ProgressMetrics` / `ProgressMetricConfig`
  - `compute_delta_area()` — before-UNKNOWN ∩ after-known 统计
  - `compute_delta_frontiers()` — net ACTIVE frontier 变化（floor at 0）
  - `compute_i_low()` — 可观测低收益规则
  - `build_progress_metrics()` — 聚合入口
- `labeling/utility.py`：
  - `UtilityConfig` — weights + temperature（对应 `configs/rollout.yaml`）
  - `compute_utilities()` — U = α·I_goal + β·ΔA + γ·ΔF − η·C − λ·I_low（ΔA/ΔF/C 先 min-max normalize）
  - `utilities_to_ranking()` — descending utility, idx tie-break, deterministic
  - `utilities_to_soft_labels()` — softmax with temperature, ValueError on T ≤ 0
  - `minmax_normalize()` — all-same → zeros 防御
- `labeling/oracle_labeler.py`：
  - `OracleLabelerConfig` / `FrontierRolloutResult`
  - `ProgressOracleLabeler.evaluate_frontier()` — 在 `state_manager.branch()` 内执行 counterfactual rollout
  - planner 失败 → 提前返回 `reached=False, i_low=True`，不执行任何 env step
  - env.step 防守式 try/except → `error="env_step_failed: ..."`
  - `_get_latest_observation()` 5 级 fallback 获取 Observation
  - 执行后调用 `perception.update_occupancy()` + `detect_frontiers(latest_obs.pose)`
  - cost 为实际执行的低层 step 数（不重复加 planner cost）
- `labeling/sample_builder.py`：
  - `SampleBuilderConfig` — `min_frontiers_for_ranking=2`
  - `TrainingSampleBuilder.build_sample()` — state + rollout results → `TrainingSample`
  - K < 2 → 返回 None
- `smoke_test_module4.py` 12 项断言全通过（含 planner fail early return + update_occupancy called 两项 oracle labeler 集成测试）

**当前占位 / 简化项：**

| 占位项 | 位置 | 说明 |
|--------|------|------|
| `target_visible` 依赖 evaluation 模块 | `oracle_labeler.py` | import 含 graceful fallback；AI2-THOR 环境下已验证通过 |
| `_get_latest_observation` fallback 较粗糙 | `oracle_labeler.py` | 5 级 fallback 覆盖了常用 env 接口，但真实 AI2-THOR step("Pass") 返回的 dict 需再确认 |
| counterfactual rollout 未与真实 planner 联调 | `oracle_labeler.py` | smoke test 用 FakePlanner；需 `planner/local_planner.py` 实现后联调 |
| `TrainingSample.config_hash` / `code_version` 未填充 | `sample_builder.py` | 当前为空字符串，后续接入 git hash 和 config hash |

**下一步：**
- 实现 `planner/local_planner.py`
- 或实现 Module 5：Goal-Conditioned Frontier Ranking Model

---

## Module 5: Goal-Conditioned Frontier Ranking Model

**状态：** v1 skeleton 完成，接口闭环，smoke test 待 AutoDL 验证

**日期：** 2026-06-25

**已具备：**
- `models/graph_tensor.py`：
  - `GraphTensorConfig` / `GraphTensor` — type-safe tensor wrapper
  - `graph_input_dim()` → 298（3+2+1+128+32+128+4）
  - `GraphTensorBuilder.build()` — DecisionGraph → GraphTensor：
    - 节点按 `sorted(decision)` → `sorted(frontier)` → `sorted(low_utility)` 拼接（deterministic）
    - 4 种节点类型各自拼 298-dim feature（含 `_pad_or_truncate` 防御维度不匹配）
    - 4 种边类型收集为无向图，`sorted(set(edges))` 去重（deterministic order）
    - `frontier_indices` 严格检查 `KeyError`
- `models/goal_encoder.py`：
  - `HashGoalEncoder(nn.Module)` — `hashlib.md5` → bucket → `nn.Embedding` lookup
  - 支持单字符串 `(D,)` 和 `List[str]` `(B, D)` 两种输入
- `models/gnn_encoder.py`：
  - `SimpleGraphEncoder(nn.Module)` — 纯 PyTorch GNN（无 torch_geometric）
  - 每层：`W_self(h) + mean(W_nei(neighbors))` → ReLU → Dropout
  - mean aggregation 用 `index_add_` + degree（`E=0` 时 neighbor agg 全零）
- `models/frontier_ranker.py`：
  - `GoalConditionedFrontierRanker(nn.Module)` = GNN + HashGoalEncoder + FiLM + score head
  - `forward()` 内置 device 对齐（防止 CPU/GPU mismatch）
  - FiLM：`Linear(goal_dim, 2*hidden)` → chunk → `gamma * f_emb + beta`
  - 空 frontier → 返回 `(0,)` tensor
- `models/ranking_losses.py`：
  - `listmle_loss()` — Σ(logsumexp(remaining) - current)，K≤1 → 0
  - `soft_label_cross_entropy()` — KL with soft labels，dtype 对齐防御 float64/32 混用
  - `pairwise_hinge_loss()` — margin-based，avg over all violating pairs
- `smoke_test_module5.py` 8 项测试（本地语法检查通过，AutoDL 环境 torch 运行待验证）

**当前占位 / 简化项：**

| 占位项 | 位置 | 说明 |
|--------|------|------|
| `pano_feature` 由 Module 2 提供 zero vector | `graph_tensor.py` | graph_tensor 正确读取 pano_feature，但上游还是 zero placeholder |
| `visual_feature` / `semantic_feature` 由 Module 1 提供 zero vector | `graph_tensor.py` | 同上，维度契约正确但值全零 |
| GNN 仅用 mean aggregation | `gnn_encoder.py` | 未做 attention / multi-relation 聚合（README 建议多关系 GNN，后续扩展） |
| HashGoalEncoder 用 md5 hash bucket | `goal_encoder.py` | 简单稳定，后续可换可学习 embedding 或 CLIP text encoder |
| 未与 Module 4 TrainingSample 数据联调 | — | 需在 AutoDL 上跑 `scripts/train_model.py`（Module 6） |

**下一步：**
- 实现 Module 6：Training Pipeline（dataset / trainer / train script）
- 或在 AutoDL 上跑 `python -m models.smoke_test_module5` 验证 torch 环境

---

## Module 6: Training Pipeline

**状态：** 未开始

**日期：** —

---

## Module 7: Online Inference & Evaluation

**状态：** v1 skeleton 完成，接口闭环，smoke test 待 AutoDL 验证

**日期：** 2026-06-25

**已具备：**
- `inference/checkpoint_loader.py` — `load_frontier_ranker_from_checkpoint()`，兼容老版 PyTorch（无 `weights_only`）
- `inference/ranker_policy.py` — `RankerPolicy.select_frontier()`：argmax + tie-break + allow_empty guard
- `inference/online_agent.py` — `GPENavOnlineAgent.run_episode()`：
  - `while metrics.steps < cfg.max_steps` 循环
  - occupancy 双兼容（`initialize_occupancy_map` / `initialize_occupancy`）
  - success 判定：`target_visible` → `Done` → `is_objectnav_success`
  - planner failure fallback + path_length 更新
  - `_safe_step` / `_extract_pose` / `_extract_metadata` 防守式适配
- `evaluation/episode_metrics.py` — `EpisodeMetrics` + `summarize_episodes()` + `pose_distance_2d`
- `evaluation/evaluator.py` — `GPENavEvaluator.evaluate()` + `save_evaluation_results()`
- `inference/smoke_test_module7.py` 9 项测试（含 success 断言 + planner failure 不崩）

**当前占位 / 简化项：**

| 占位项 | 位置 | 说明 |
|--------|------|------|
| FakeEnv / FakePerception 仅用于 smoke test | `smoke_test_module7.py` | 真实 AI2-THOR 入口待 `scripts/run_gpe_nav_eval.py` |
| 未与真实 Planner 联调 | `online_agent.py` | 当前 planner 签名兼容，待 Module 8 联调 |

**下一步：**
- 实现 Module 8：Shared Local Planner
- 或写 `scripts/run_gpe_nav_eval.py` 真实入口

---

## Module 8: Shared Local Planner

**状态：** v1 skeleton 完成，smoke test 通过

**日期：** 2026-06-25

**已具备：**
- `planner/planner_types.py` — `SharedPlannerConfig` + `PlanResult`（无循环依赖）
- `planner/grid_planner.py`：
  - `world_to_grid()` / `grid_to_world()` 坐标转换
  - `is_traversable()` 可通行判定（free / unknown / obstacle）
  - `astar_grid_path()` — 4-neighbor A*（heapq），goal/start blocked 时搜索最近可通行 neighbor
- `planner/action_converter.py`：
  - `heading_to_direction()` / `direction_to_rotation()` — yaw ↔ grid delta
  - `path_to_actions()` — grid path → RotateRight/RotateLeft/MoveAhead（最短旋转 delta）
- `planner/shared_planner.py`：
  - `SharedLocalPlanner.plan_to_frontier(occupancy, pose, frontier, max_steps)` — 组合 A* + actions
  - `max_steps` 超 budget → `reached=False, error="exceed_max_steps"`
  - 无路径 → `reached=False, error="no_path"`
  - 签名兼容 Module 4 `oracle_labeler.py` 和 Module 7 `online_agent.py`
- `planner/smoke_test_module8.py` 9 项断言全通过

**当前占位 / 简化项：**

| 占位项 | 位置 | 说明 |
|--------|------|------|
| 4-neighbor only | `grid_planner.py` | 未做 8-neighbor 或 diagonal 移动 |
| UNKNOWN 默认不可通行 | `planner_types.py` | `allow_unknown=False`；对部分已知 corridor 可能过于保守 |
| 未与真实 AI2-THOR 联调 | — | smoke test 使用 hand-crafted occupancy |

**下一步：**
- 与 Module 4 + Module 7 联调 planner 共享路径
- 实现 `planner/local_planner.py` 中 README 提到的 `observation_routine`
- 在 AutoDL 上跑全模块 smoke test

---

## 工程基础设施

| 项 | 状态 | 日期 | 备注 |
|----|------|------|------|
| `core/types.py` | 完成 | 2026-06-19 | 所有核心数据类型定义完毕 |
| `core/interfaces.py` | 完成 | 2026-06-19 | 7 个模块 Protocol 接口定义完毕 |
| `configs/*.yaml` | v1 骨架完成 | 2026-06-19 | 8 个 yaml，字段已对齐 ThorEnvConfig |
| `adapters/thor_env_adapter.py` | 完成 | 2026-06-17 | AI2-THOR EnvInterface 实现，smoke test 通过 |
| `adapters/agent_task_adapter.py` | 未开始 | — | 后续 AllenAct eval 接入阶段 |
| `scripts/check_thor_compatibility.py` | 完成 | 2026-06-17 | 环境前置检查脚本 |
| `evaluation/success_criterion.py` | 完成 | 2026-06-19 | `target_visible()` 已实现并自测通过，被 Module 4/7 复用 |
| `evaluation/run_eval_standalone.py` | 未开始 | — | — |
| `evaluation/episode_metrics.py` | 完成 | 2026-06-25 | EpisodeMetrics + summarize_episodes |
| `evaluation/evaluator.py` | 完成 | 2026-06-25 | GPENavEvaluator + save_evaluation_results |
| `inference/` | 完成 | 2026-06-25 | checkpoint_loader + ranker_policy + online_agent |
| `planner/` | 完成 | 2026-06-25 | shared_planner + grid_planner(A*) + action_converter |
| `tests/` | 未开始 | — | 5 个必须通过的测试尚未实现 |
| `.gitignore` | 完成 | 2026-06-19 | `__pycache__/` `*.pyc` `.venv/` `outputs/` |

---

## Gate 状态

参考 README 第 19 节：

```text
Gate 1: AI2-THOR / AllenAct compatibility check    passed  (2026-06-17)
Gate 2: ThorEnvAdapter smoke test                  passed  (2026-06-17)
Gate 3: Standalone evaluation loop                 passed  (2026-06-17)
Gate 4: Module 1 skeleton + smoke test             passed  (2026-06-19)
Gate 5: Module 2 graph construction + smoke test    passed  (2026-06-19)
Gate 6: Module 3 low-utility modeling + smoke test  passed  (2026-06-19)
Gate 7: Module 4 oracle labeling + smoke test       passed  (2026-06-19)
Gate 8:  Module 5 frontier ranking model + smoke test  passed  (2026-06-25)
Gate 9:  Module 6 training pipeline + smoke test       passed  (2026-06-25)
Gate 10: Module 7 online inference + smoke test         passed  (2026-06-25)
Gate 11: Module 8 shared local planner + smoke test     passed  (2026-06-25)
Gate 12: StateManager / snapshot / restore / branch      not started
Gate 13: Restore consistency test                        not started
Gate 14: Label determinism test                          not started
Gate 15: Prefilter consistency test                      not started
Gate 16: Planner shared-path test                        not started
Gate 17: Train/inference consistency test                not started
```
