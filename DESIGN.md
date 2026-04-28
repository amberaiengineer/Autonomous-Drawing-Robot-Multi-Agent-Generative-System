## Do not edit
# BrushStroke Cocreator System

1. Actor Theatre Framework: Ray 
2. Meta Agent : Reflection Agents Type
3. Environment: 
4. Tool: Stroke System (NVida) https://github.com/amberaiengineer/brushstroke_engine
(Sematic Tool Selection: Access Github)

5. Knowlege and Memory: Knowlege Graph, Users' photo album
6. Goal: demonstrate that agents can create a sketchbook of human based on photoalbum of the user

# Langgraph

LangGraph → “systems that think over time”

“Demonstrate evolving human representation via iterative artistic cognition”
That requires:
loops
memory
reflection
state evolution


## Actor Theatre Framework: Ray

LangGraph nodes can map naturally to Ray actors:
Component	Mapping
Agent node	Ray actor
Tool call	remote function
Graph execution	orchestrated DAG + loops

## Recommended Architecture (clean version)
Core stack
Orchestration: LangGraph
Execution: Ray
Environment: Brushstroke Engine
Memory:
Vector DB (photo embeddings)
Knowledge Graph (identity abstraction)

Photos
  ↓
Perception → Identity KG
  ↓
Sketch → Critic → Reflection
                ↑       ↓
                └── loop ──┘
  ↓
Curator → Sketchbook

| Space         | Role                 |
| ------------- | -------------------- |
| Embedding     | identity grounding   |
| Symbolic (KG) | interpretability     |
| Stroke space  | actionable rendering |
