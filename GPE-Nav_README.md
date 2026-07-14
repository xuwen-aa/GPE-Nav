# GPE-Nav

GPE-Nav is an exploration framework for Object Goal Navigation (ObjectNav) in unknown indoor environments. It focuses on the target-invisible stage, in which the target object has not yet appeared in the agent's field of view.

Instead of directly predicting low-level actions or continuously maintaining a dense semantic map, GPE-Nav formulates target-invisible exploration as a **goal-conditioned frontier-ranking problem**. From online RGB-D observations, the agent builds a lightweight topological decision graph and ranks the currently available frontiers according to how likely they are to lead toward the target category.

## Motivation

In ObjectNav, an agent is given a target category and first-person observations but does not know the target's location. Before the target becomes visible, successful navigation depends not only on collision avoidance and local path planning, but also on deciding which part of the unknown environment should be explored next.

Conventional nearest-frontier or largest-frontier strategies rely primarily on geometry and cannot fully exploit target semantics, exploration history, or scene context. Dense semantic maps preserve richer information, but they may introduce substantial storage, update, and error-accumulation costs. GPE-Nav instead retains compact information that is directly relevant to exploration decisions and learns a target-conditioned priority over candidate frontiers.

## Method Overview

The online decision process of GPE-Nav consists of four main components:

1. **Online perception and frontier extraction:** RGB-D observations are used to update local occupancy information and detect candidate boundaries between explored and unknown space.
2. **Topological decision memory:** A lightweight graph records previous decision locations, candidate frontiers, trajectory relations, and regions associated with inefficient exploration.
3. **Goal-conditioned frontier ranking:** A graph neural network jointly encodes the target category, graph structure, and frontier features to score the current candidates.
4. **Shared local execution:** The highest-ranked frontier is selected as an intermediate exploration goal and executed by a local planner. Once the target becomes visible, control switches to target-approach behavior.

This separation between high-level exploration and low-level motion execution allows GPE-Nav to serve as a plug-and-play exploration module for different ObjectNav control systems.

## Topological Decision Graph

The topological decision graph stores only information that is directly useful for exploration, including:

- previous decision nodes and agent poses;
- current and historical frontier candidates;
- trajectory connections between decision nodes;
- visited regions with low exploration utility;
- visual and structural features conditioned on the target category.

Compared with a dense semantic map, this representation emphasizes the relationships among decision history, explored regions, and candidate directions.

## Project Structure

```text
GPE-Nav/
|-- adapters/            # Environment and observation adapters
|-- configs/             # Model, training, and evaluation configurations
|-- core/                # Core data structures and shared interfaces
|-- evaluation/          # ObjectNav success criteria and metrics
|-- experiment_logging/  # Experiment records and result summaries
|-- graph/               # Topological decision-graph construction and updates
|-- inference/           # Online exploration, frontier ranking, and policy switching
|-- labeling/            # Frontier supervision and training-sample construction
|-- models/              # Goal-conditioned graph-ranking models
|-- perception/          # Occupancy updates, frontier detection, and prefiltering
|-- planner/             # Shared local planning and action conversion
|-- training/            # Ranker training pipeline
`-- tests/               # Tests for core components
```

## Research Scope

GPE-Nav studies exploration decisions during the target-invisible stage rather than replacing the complete ObjectNav pipeline with a new end-to-end action policy. Its central research question is:

> How can an agent combine the target category, online topological memory, and past exploration feedback to rank candidate frontiers in an unknown environment?

This repository contains the research implementation used to develop and evaluate GPE-Nav. Final experimental settings, model weights, and quantitative results should be taken from the corresponding official release.
