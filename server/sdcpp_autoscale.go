package main

// sdcpp_autoscale.go — Auto-N: let the system decide how many rigs to split a
// stable-diffusion UNet across, instead of asking the user to pick a number.
//
// Product principle: a "distribute across N rigs" slider exposes our
// implementation to a layman who has no way to know whether 3 is better than
// 5. The scheduler should answer that from live fleet data; the UI just shows
// the chosen number. Studio sends unet_stages = sdcppStagesAuto and the job
// path resolves it at run time, so the decision reflects the fleet *now*, not
// when the page loaded.

import (
	"context"
	"fmt"
	"net/http"
)

// sdcppStagesAuto is the sentinel the UI sends in unet_stages to mean "you
// pick". Negative so it can never collide with an explicit stage count (and
// 0 keeps its legacy meaning: classic single-rig path, no split).
const sdcppStagesAuto = -1

// sdcppMaxStages caps how far we'll split regardless of fleet size. Past a
// handful of stages the per-hop carry-state shipping dominates the compute
// saved, so more rigs stop helping.
const sdcppMaxStages = 6

// stageRecommendation is the Auto-N answer surfaced to the UI and consumed by
// the job path.
type stageRecommendation struct {
	Stages    int    `json:"stages"`    // how many ways to split (1 = no distribution)
	Max       int    `json:"max"`       // ceiling we'd allow right now
	Available int    `json:"available"` // healthy unet_blocks helper rigs online
	HostReady bool   `json:"host_ready"`// is there a rig that can run the sampler/VAE host
	Reason    string `json:"reason"`    // human-readable, shown in Studio
}

// sdcppOnlineByRole returns the online rigs that advertise the given sd.cpp
// role (ok=1), owner's own rigs first. Unlike the planners it filters to
// currently-connected agents, since Auto-N is about what can run *now*.
func (s *server) sdcppOnlineByRole(ctx context.Context, ownerUID int64, role string) []sdcppRoleAgent {
	rows, err := s.dbQueryCtx(ctx,
		`SELECT user_id, agent_id, worker, backend
		   FROM sdcpp_caps
		  WHERE role = ? AND ok = 1
		  ORDER BY (user_id = ?) DESC, updated_at DESC`,
		role, ownerUID)
	if err != nil {
		return nil
	}
	defer rows.Close()
	var out []sdcppRoleAgent
	for rows.Next() {
		var a sdcppRoleAgent
		a.Role = role
		if err := rows.Scan(&a.UserID, &a.AgentID, &a.Worker, &a.Backend); err != nil {
			continue
		}
		if !s.hub.agentOnline(a.UserID, a.AgentID) {
			continue
		}
		out = append(out, a)
	}
	return out
}

// rigHealthy reports whether a rig is online and not already saturated — same
// shape as the dashboard's health classifier, but as a routing gate. A
// saturated rig (no free inference slot, or VRAM nearly exhausted) shouldn't
// be counted toward a fresh split.
func (s *server) rigHealthy(uid int64, agentID string) bool {
	ac, ok := s.hub.findAgent(uid, agentID)
	if !ok {
		return false
	}
	st := ac.snapshotStatus()
	if st.MaxConcurrent > 0 && st.Inflight >= st.MaxConcurrent {
		return false
	}
	if st.VRAMTotal > 0 && st.VRAMFree > 0 && st.VRAMFree*10 < st.VRAMTotal {
		return false
	}
	return true
}

// sdcppBlockBudget is a per-family soft cap on stage count, so we never carve
// a model into more slices than it has meaningful work for. The real block
// count only arrives at run time from the host's need_denoise frame; this is
// just a sane ceiling for the recommendation.
func sdcppBlockBudget(model string) int {
	switch sdcppFamilyForModel(model) {
	case "sdxl", "sd3", "sd3.5", "flux", "flux2":
		return sdcppMaxStages // big backbones — let the rig cap dominate
	case "":
		return 4 // unknown family: stay conservative
	default:
		return 5 // sd1/sd2 (~25 linearized blocks): keep stages chunky
	}
}

// recommendSdcppStages decides how many ways to split, from the live fleet.
// Returns Stages=1 (no distribution) whenever a real split isn't possible —
// fewer than 2 healthy helper rigs, or no host rig to run the sampler.
func (s *server) recommendSdcppStages(ctx context.Context, ownerUID int64, model string) stageRecommendation {
	helpers := s.sdcppOnlineByRole(ctx, ownerUID, "unet_blocks")
	healthy := 0
	for _, h := range helpers {
		if s.rigHealthy(h.UserID, h.AgentID) {
			healthy++
		}
	}
	hostReady := len(s.sdcppOnlineByRole(ctx, ownerUID, "full")) > 0

	max := healthy
	if budget := sdcppBlockBudget(model); max > budget {
		max = budget
	}
	if max > sdcppMaxStages {
		max = sdcppMaxStages
	}

	rec := stageRecommendation{Available: healthy, Max: max, HostReady: hostReady}
	switch {
	case !hostReady:
		rec.Stages = 1
		rec.Reason = "no host rig online yet — running on a single rig"
	case healthy < 2 || max < 2:
		rec.Stages = 1
		if healthy == 0 {
			rec.Reason = "no helper GPUs online — running on a single rig"
		} else {
			rec.Reason = "only one helper GPU online — running on a single rig"
		}
	default:
		rec.Stages = max
		rec.Reason = fmt.Sprintf("splitting the model across %d of %d helper GPUs", rec.Stages, healthy)
	}
	return rec
}

// GET /api/sdcpp/recommend?model=<name>
// Lets Studio show the number Auto-N would pick *right now*, before the user
// hits Generate. The job path re-resolves at run time, so this is advisory.
func (s *server) handleSdcppRecommend(w http.ResponseWriter, r *http.Request) {
	u, ok := s.userFromRequest(r)
	if !ok {
		writeErr(w, 401, "not logged in")
		return
	}
	rec := s.recommendSdcppStages(r.Context(), u.ID, r.URL.Query().Get("model"))
	writeJSON(w, 200, rec)
}
