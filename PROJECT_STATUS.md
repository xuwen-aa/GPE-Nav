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

**状态：** 未开始

**日期：** —

---

## Module 4: Progress-Based Oracle Label Generation

**状态：** 未开始

**日期：** —

---

## Module 5: Goal-Conditioned Frontier Ranking Model

**状态：** 未开始

**日期：** —

---

## Module 6: Training Pipeline

**状态：** 未开始

**日期：** —

---

## Module 7: Online Inference & Evaluation

**状态：** 未开始

**日期：** —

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
| `evaluation/success_criterion.py` | 未开始 | — | — |
| `evaluation/run_eval_standalone.py` | 未开始 | — | — |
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
Gate 5: StateManager / snapshot / restore / branch  not started
Gate 6: Restore consistency test                    not started
Gate 7: Label determinism test                      not started
Gate 8: Prefilter consistency test                  not started
Gate 9: Planner shared-path test                    not started
Gate 10: Train/inference consistency test           not started
```
