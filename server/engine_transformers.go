package main

// engine_transformers.go — control-plane support for the HF transformers
// pipeline-parallel engine (python worker; see python/gpunet_engine_transformers).
//
// We deliberately do NOT reuse planPipeline() — that planner is GGUF-specific
// (it mints per-stage .gguf shard URLs and slices by llama.cpp layer counts).
// The transformers worker loads HF safetensors by model-id directly, so its
// plan is just "pick rigs, assign each a contiguous decoder-layer range, no
// shards."  The plan rides the SAME pp_route control frame + ppPeer relay +
// SSE stream as the GGUF path; the node sees the "engine" field and launches
// `python -m gpunet_runtime --engine transformers` per stage, relaying frames.
//
// Stage roles are implicit in the layer range: the worker treats lo==0 as the
// first stage (embeds tokens) and hi>=n_layers as the last stage (final norm +
// lm_head + sampling).  A single stage spanning the whole model is the N=1 case.

import (
	"fmt"
	"sort"
)

// maxTransformerStages caps pipeline depth regardless of pool size.
const maxTransformerStages = 8

// planTransformers builds an N-stage plan for the transformers engine, splitting
// nLayers into contiguous ranges across the highest-scoring online rigs.  With
// nLayers<=0 (unknown layer count) or a single rig it falls back to one
// whole-model stage on the best rig.
func (s *server) planTransformers(poolID int64, reqID uint32, model string, nLayers int) (*PipelinePlan, error) {
	if model == "" {
		return nil, fmt.Errorf("transformers engine requires a model id")
	}
	costs, err := s.rigCostsForPool(poolID)
	if err != nil {
		return nil, err
	}
	if len(costs) == 0 {
		return nil, fmt.Errorf("no online rigs in pool %d", poolID)
	}
	sort.Slice(costs, func(i, j int) bool { return costs[i].score() > costs[j].score() })

	nStages := len(costs)
	if nStages > maxTransformerStages {
		nStages = maxTransformerStages
	}
	if nLayers <= 0 || nStages <= 1 {
		// Whole model on the best rig (block range -1 ⇒ worker runs all layers).
		best := costs[0].info
		return &PipelinePlan{
			ReqID: reqID, PoolID: poolID, ModelName: model, NLayers: nLayers,
			Parallelism: "transformers",
			Stages: []StageAssignment{{
				StageIdx: 0, LayerLo: 0, LayerHi: 0,
				UserID: best.userID, AgentID: best.agentID, Hostname: best.hostname,
				TPSize: 1, TransportHint: "ws", TPGroupID: -1,
			}},
		}, nil
	}

	// Contiguous near-equal split of [0, nLayers) across nStages rigs.  First
	// stage gets lo==0 (embeds); last stage gets hi==nLayers (norm+head).
	stages := make([]StageAssignment, 0, nStages)
	base, rem, lo := nLayers/nStages, nLayers%nStages, 0
	for i := 0; i < nStages; i++ {
		cnt := base
		if i < rem {
			cnt++
		}
		hi := lo + cnt
		stages = append(stages, StageAssignment{
			StageIdx: i, LayerLo: lo, LayerHi: hi,
			UserID: costs[i].info.userID, AgentID: costs[i].info.agentID,
			Hostname: costs[i].info.hostname, TPSize: 1, TransportHint: "ws", TPGroupID: -1,
		})
		lo = hi
	}
	return &PipelinePlan{
		ReqID: reqID, PoolID: poolID, ModelName: model, NLayers: nLayers,
		Parallelism: "transformers", Stages: stages,
	}, nil
}
