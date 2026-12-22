package main

// doctor.go — `gpunet doctor`: a one-shot health check for a rig owner who
// "just wants their GPU to earn." It answers the only questions a lender has —
// is my GPU seen, am I paired, can I reach the network, can I actually run the
// image/text workers — and prints copy-paste fixes for anything red. The whole
// point is to turn the per-rig dependency maze into a single legible report
// instead of a support ticket.

import (
	"context"
	"flag"
	"fmt"
	"net/http"
	"os"
	"os/exec"
	"runtime"
	"strings"
	"time"
)

type checkResult struct {
	name   string
	status string // "ok" | "warn" | "fail"
	detail string
	fix    string // copy-paste remedy, shown when not ok
}

func (c checkResult) icon() string {
	switch c.status {
	case "ok":
		return "✓"
	case "warn":
		return "⚠"
	default:
		return "✗"
	}
}

// cmdDoctor runs the checks and prints a report. Exit code is non-zero only
// when a *critical* check fails (GPU/binary/pairing/reachability) so it's
// usable in scripts; warnings (e.g. image deps missing) don't fail the run.
func cmdDoctor(args []string) error {
	fs := flag.NewFlagSet("doctor", flag.ExitOnError)
	fix := fs.Bool("fix", false, "attempt safe automatic repairs (create config dir, etc.)")
	nodeBin := fs.String("gpunet-node", "gpunet-node", "path to the gpunet-node binary")
	fs.Parse(args)

	var results []checkResult
	add := func(c checkResult) { results = append(results, c) }

	// 1. GPU / accelerator.
	add(checkGPU())

	// 2. The worker binary that actually serves jobs.
	add(checkBinary(*nodeBin))

	// 3. Credentials — are we paired?
	creds, credErr := loadCreds()
	add(checkCreds(creds, credErr, *fix))

	// 4. Can we reach the control plane?
	add(checkReachable(creds))

	// 5. Image-gen worker deps (Python). A warning, not fatal — a rig can
	//    still serve text/llama work with no Python at all.
	results = append(results, checkImageDeps()...)

	// ── Report ──────────────────────────────────────────────────────────
	fmt.Println()
	fmt.Println("  gpunet doctor")
	fmt.Println("  ─────────────")
	critical := false
	for _, c := range results {
		fmt.Printf("  %s  %-22s %s\n", c.icon(), c.name, c.detail)
		if c.status == "fail" {
			if isCritical(c.name) {
				critical = true
			}
			if c.fix != "" {
				fmt.Printf("        ↳ fix: %s\n", c.fix)
			}
		} else if c.status == "warn" && c.fix != "" {
			fmt.Printf("        ↳ %s\n", c.fix)
		}
	}
	fmt.Println()
	if critical {
		fmt.Println("  Some critical checks failed — your rig won't come online until they're green.")
		return fmt.Errorf("doctor: critical checks failed")
	}
	fmt.Println("  ✓ Ready. Run `gpunet connect` to bring your GPU online.")
	return nil
}

func isCritical(name string) bool {
	switch name {
	case "GPU", "worker binary", "pairing", "network":
		return true
	}
	return false
}

// ── individual checks ──────────────────────────────────────────────────────

func checkGPU() checkResult {
	c := checkResult{name: "GPU"}
	// Try the common vendor tools in the same order build.sh's accel detect does.
	if out, err := runShort("nvidia-smi", "--query-gpu=name,memory.free", "--format=csv,noheader"); err == nil && strings.TrimSpace(out) != "" {
		c.status, c.detail = "ok", "NVIDIA — "+firstLine(out)
		return c
	}
	if _, err := exec.LookPath("rocminfo"); err == nil {
		c.status, c.detail = "ok", "AMD ROCm detected"
		return c
	}
	if runtime.GOOS == "darwin" && runtime.GOARCH == "arm64" {
		c.status, c.detail = "ok", "Apple Silicon (Metal)"
		return c
	}
	if _, err := exec.LookPath("vulkaninfo"); err == nil {
		c.status, c.detail = "warn", "Vulkan only (no CUDA/ROCm) — will run, slower"
		return c
	}
	c.status, c.detail = "fail", "no GPU detected — CPU-only is too slow to earn"
	c.fix = "install your GPU driver (NVIDIA: nvidia-smi should work), then re-run"
	return c
}

func checkBinary(nodeBin string) checkResult {
	c := checkResult{name: "worker binary"}
	if p, err := exec.LookPath(nodeBin); err == nil {
		c.status, c.detail = "ok", p
		return c
	}
	// Maybe it sits next to this CLI (install layout).
	if self, err := os.Executable(); err == nil {
		cand := strings.TrimSuffix(self, "gpunet") + "gpunet-node"
		if _, err := os.Stat(cand); err == nil {
			c.status, c.detail = "ok", cand
			return c
		}
	}
	c.status, c.detail = "fail", "gpunet-node not found in PATH"
	c.fix = "re-run the installer, or pass --gpunet-node=/path/to/gpunet-node"
	return c
}

func checkCreds(creds *credentials, err error, doFix bool) checkResult {
	c := checkResult{name: "pairing"}
	if doFix {
		// Safe repair: make sure the config dir exists so a later login can write.
		_ = os.MkdirAll(dirOf(credsPath()), 0o700)
	}
	if err != nil || creds == nil || creds.AgentKey == "" {
		c.status, c.detail = "fail", "not paired (no credentials at "+credsPath()+")"
		c.fix = "gpunet login   (or run the install one-liner from the dashboard)"
		return c
	}
	c.status, c.detail = "ok", "paired as "+creds.AgentID
	return c
}

func checkReachable(creds *credentials) checkResult {
	c := checkResult{name: "network"}
	server := defaultServer()
	if creds != nil && creds.Server != "" {
		server = creds.Server
	}
	if server == "" {
		c.status, c.detail = "warn", "no server configured yet"
		c.fix = "gpunet login --server=https://<your-dashboard>"
		return c
	}
	ctx, cancel := context.WithTimeout(context.Background(), 6*time.Second)
	defer cancel()
	req, _ := http.NewRequestWithContext(ctx, "GET", strings.TrimRight(server, "/")+"/healthz", nil)
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		// /healthz may not exist; any HTTP answer from the base proves reach.
		req2, _ := http.NewRequestWithContext(ctx, "GET", strings.TrimRight(server, "/")+"/", nil)
		if resp2, err2 := http.DefaultClient.Do(req2); err2 == nil {
			resp2.Body.Close()
			c.status, c.detail = "ok", "reachable at "+server
			return c
		}
		c.status, c.detail = "fail", "can't reach "+server+" ("+err.Error()+")"
		c.fix = "check your internet / firewall, or confirm the dashboard URL"
		return c
	}
	resp.Body.Close()
	c.status, c.detail = "ok", "reachable at "+server
	return c
}

// checkImageDeps probes the Python image-gen worker stack. Returns one or more
// results. Missing deps are warnings: the rig can still serve text models.
func checkImageDeps() []checkResult {
	py := pythonBin()
	if py == "" {
		return []checkResult{{
			name: "image worker", status: "warn",
			detail: "no python3 — this rig can serve text models but not images",
			fix:    "install Python 3.10+ to also earn from image generation",
		}}
	}
	var out []checkResult
	// One import probe covering the libs that historically skew on user rigs.
	probe := "import torch,diffusers,transformers,numpy; print(torch.__version__)"
	res, err := runShort(py, "-c", probe)
	if err != nil {
		missing := guessMissingModule(res + err.Error())
		out = append(out, checkResult{
			name: "image worker", status: "warn",
			detail: "Python deps incomplete" + missing,
			fix:    "pip install torch diffusers transformers numpy   (match your CUDA build)",
		})
		return out
	}
	out = append(out, checkResult{
		name: "image worker", status: "ok",
		detail: "torch " + firstLine(res) + " + diffusers ready",
	})
	return out
}

// ── small helpers ────────────────────────────────────────────────────────

func runShort(name string, args ...string) (string, error) {
	ctx, cancel := context.WithTimeout(context.Background(), 8*time.Second)
	defer cancel()
	out, err := exec.CommandContext(ctx, name, args...).CombinedOutput()
	return string(out), err
}

func pythonBin() string {
	for _, p := range []string{"python3", "python"} {
		if _, err := exec.LookPath(p); err == nil {
			return p
		}
	}
	return ""
}

func firstLine(s string) string {
	if i := strings.IndexByte(s, '\n'); i >= 0 {
		return strings.TrimSpace(s[:i])
	}
	return strings.TrimSpace(s)
}

func dirOf(p string) string {
	if i := strings.LastIndexByte(p, '/'); i >= 0 {
		return p[:i]
	}
	return "."
}

func guessMissingModule(s string) string {
	for _, mod := range []string{"torch", "diffusers", "transformers", "numpy", "xformers", "kornia"} {
		if strings.Contains(s, "No module named '"+mod+"'") || strings.Contains(s, "named "+mod) {
			return " (missing " + mod + ")"
		}
	}
	if strings.Contains(s, "undefined symbol") || strings.Contains(s, "version `GLIBC") {
		return " (ABI mismatch — reinstall torch matching your CUDA)"
	}
	return ""
}
