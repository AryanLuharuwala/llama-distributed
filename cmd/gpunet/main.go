// gpunet — the user-facing CLI for the distributed inference network.
//
//	curl -fsSL https://<host>/install.sh | sh   # one-line installer
//	gpunet login                                  # browser-paired device code
//	gpunet connect                                # bring the rig online
//
// The surface is deliberately tiny: login, connect, doctor, turn. `gpunet
// connect` runs the gpunet-node agent in the foreground until Ctrl-C (and, on
// a relay-capable node, brings up a TURN relay automatically); `gpunet turn`
// runs a standalone relay.
package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"runtime"
	"strings"
	"syscall"
	"time"
)

const version = "0.1.0"

// usage is the top-level help.  Mirrors `git`/`docker` style: a single
// dispatch table that points each subcommand at its own flag set.
const usage = `gpunet — contribute your GPU to the pool

USAGE
  gpunet <command> [flags]

COMMANDS
  login      Pair this machine with your account (device-code in browser)
  connect    Bring this node online (contributes GPU; relays by default if capable)
  doctor     Check this machine is ready (GPU, pairing, deps)
  turn       Run a standalone TURN relay node

Relay-capable nodes run a TURN relay automatically on 'connect'
(set DIST_WITH_TURN=0 to opt out). Add --server=URL to override the
dashboard endpoint (default: read from creds).
`

// credsFile is where we persist the device-code result.  Mode 0600 so other
// local users can't read the token even if they share the box.
func credsPath() string {
	// gpunet rename: prefer GPUNET_CREDS / ~/.config/gpunet; fall back to the
	// legacy SURD_CREDS / ~/.config/gpunet so an already-logged-in user keeps
	// their token across the rename.
	if c := os.Getenv("GPUNET_CREDS"); c != "" {
		return c
	}
	if c := os.Getenv("SURD_CREDS"); c != "" {
		return c
	}
	sub := func(dir string) (cur, legacy string) {
		return filepath.Join(dir, "gpunet", "credentials.json"),
			filepath.Join(dir, "surd", "credentials.json")
	}
	var base string
	if runtime.GOOS == "windows" {
		base = os.Getenv("APPDATA")
	}
	if base == "" {
		home, _ := os.UserHomeDir()
		base = filepath.Join(home, ".config")
	}
	cur, legacy := sub(base)
	// Use the legacy path only if it exists and the new one doesn't yet.
	if _, err := os.Stat(cur); err != nil {
		if _, lerr := os.Stat(legacy); lerr == nil {
			return legacy
		}
	}
	return cur
}

type credentials struct {
	Server   string `json:"server"`
	AgentID  string `json:"agent_id"`
	AgentKey string `json:"agent_key"`
}

func loadCreds() (*credentials, error) {
	p := credsPath()
	b, err := os.ReadFile(p)
	if err != nil {
		return nil, err
	}
	var c credentials
	if err := json.Unmarshal(b, &c); err != nil {
		return nil, fmt.Errorf("creds %s: %w", p, err)
	}
	return &c, nil
}

func saveCreds(c *credentials) error {
	p := credsPath()
	if err := os.MkdirAll(filepath.Dir(p), 0o700); err != nil {
		return err
	}
	b, err := json.MarshalIndent(c, "", "  ")
	if err != nil {
		return err
	}
	// Write to a temp file then rename so we never leave a half-written
	// creds file behind if the disk fills up mid-write.
	tmp := p + ".tmp"
	if err := os.WriteFile(tmp, b, 0o600); err != nil {
		return err
	}
	return os.Rename(tmp, p)
}

func main() {
	if len(os.Args) < 2 {
		fmt.Print(usage)
		os.Exit(2)
	}
	cmd := os.Args[1]
	args := os.Args[2:]
	var err error
	switch cmd {
	case "login":
		err = cmdLogin(args)
	case "connect":
		err = cmdConnect(args)
	case "doctor":
		err = cmdDoctor(args)
	case "turn":
		err = cmdTurn(args)
	case "version", "-v", "--version":
		fmt.Println("gpunet", version)
	case "help", "-h", "--help":
		fmt.Print(usage)
	default:
		fmt.Fprintf(os.Stderr, "gpunet: unknown command %q\n\n%s", cmd, usage)
		os.Exit(2)
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, "gpunet:", err)
		os.Exit(1)
	}
}

// ── login ────────────────────────────────────────────────────────────────
// Implements the device-code flow against /api/device/code + /api/device/token.
// The user pastes a short code into the dashboard (or clicks the
// pre-filled verification_url_complete) and we then poll until approved.
func cmdLogin(args []string) error {
	fs := flag.NewFlagSet("login", flag.ExitOnError)
	server := fs.String("server", defaultServer(), "dashboard URL (https://…)")
	jsonOut := fs.Bool("json", false, "machine-readable output")
	openBrowser := fs.Bool("open", true, "try to open the verification URL in a browser")
	fs.Parse(args)
	if *server == "" {
		return errors.New("--server is required on first login (set SURD_SERVER or pass --server)")
	}

	hostname, _ := os.Hostname()
	body, _ := json.Marshal(map[string]any{
		"hostname":   hostname,
		"n_gpus":     0,
		"vram_bytes": 0,
	})
	resp, err := http.Post(strings.TrimRight(*server, "/")+"/api/device/code",
		"application/json", bytes.NewReader(body))
	if err != nil {
		return fmt.Errorf("mint device code: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != 200 {
		raw, _ := io.ReadAll(resp.Body)
		return fmt.Errorf("device code mint: %d %s", resp.StatusCode, raw)
	}
	var mint struct {
		DeviceCode               string `json:"device_code"`
		UserCode                 string `json:"user_code"`
		VerificationURL          string `json:"verification_url"`
		VerificationURLComplete  string `json:"verification_url_complete"`
		ExpiresIn                int    `json:"expires_in"`
		Interval                 int    `json:"interval"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&mint); err != nil {
		return err
	}

	if *jsonOut {
		_ = json.NewEncoder(os.Stdout).Encode(mint)
	} else {
		fmt.Println()
		fmt.Println("  ▸ open this URL in your browser to approve this rig:")
		fmt.Println("       ", mint.VerificationURLComplete)
		fmt.Println()
		fmt.Println("    user code:  ", mint.UserCode)
		fmt.Println("    expires in: ", mint.ExpiresIn, "seconds")
		fmt.Println()
	}
	if *openBrowser {
		_ = tryOpenBrowser(mint.VerificationURLComplete)
	}

	// Poll until approved or expired.  Interval clamped at 2s minimum
	// so we don't hammer the server; the server suggests its own min.
	interval := mint.Interval
	if interval < 2 {
		interval = 2
	}
	deadline := time.Now().Add(time.Duration(mint.ExpiresIn) * time.Second)
	for time.Now().Before(deadline) {
		time.Sleep(time.Duration(interval) * time.Second)
		tok, err := pollDeviceToken(*server, mint.DeviceCode)
		if err != nil {
			if errors.Is(err, errPending) {
				if !*jsonOut {
					fmt.Print(".")
				}
				continue
			}
			return err
		}
		creds := &credentials{
			Server:   *server,
			AgentID:  tok.AgentID,
			AgentKey: tok.AgentKey,
		}
		// tok.Server is a WS URL, gpunet works at the HTTP layer so we
		// stash the dashboard URL we used for device code instead.
		if err := saveCreds(creds); err != nil {
			return err
		}
		if *jsonOut {
			_ = json.NewEncoder(os.Stdout).Encode(map[string]any{
				"ok":       true,
				"agent_id": tok.AgentID,
				"server":   creds.Server,
			})
		} else {
			fmt.Println()
			fmt.Println("  ✓ paired as", tok.AgentID)
			fmt.Println("  ✓ credentials saved to", credsPath())
			fmt.Println()
			fmt.Println("    next:  gpunet connect")
		}
		return nil
	}
	return errors.New("login timed out — run `gpunet login` again")
}

var errPending = errors.New("authorization pending")

func pollDeviceToken(server, deviceCode string) (*deviceTokenOut, error) {
	body, _ := json.Marshal(map[string]string{"device_code": deviceCode})
	resp, err := http.Post(strings.TrimRight(server, "/")+"/api/device/token",
		"application/json", bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode == 428 {
		return nil, errPending
	}
	if resp.StatusCode == 410 {
		return nil, errors.New("device code expired")
	}
	if resp.StatusCode != 200 {
		raw, _ := io.ReadAll(resp.Body)
		return nil, fmt.Errorf("token poll: %d %s", resp.StatusCode, raw)
	}
	var out deviceTokenOut
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		return nil, err
	}
	return &out, nil
}

type deviceTokenOut struct {
	AgentID  string `json:"agent_id"`
	AgentKey string `json:"agent_key"`
	Server   string `json:"server"`
}

// ── connect ───────────────────────────────────────────────────────────────
// Reads credentials, fetches bootstrap (pool + WS endpoint + TURN creds),
// and execs `gpunet-node` with the resulting flags.  Foreground; Ctrl-C
// forwards SIGTERM to gpunet-node for a clean unregister.
func cmdConnect(args []string) error {
	fs := flag.NewFlagSet("connect", flag.ExitOnError)
	jsonOut := fs.Bool("json", false, "machine-readable status")
	binary := fs.String("gpunet-node", "gpunet-node", "path to the gpunet-node binary")
	maxVRAM := fs.Int("max-vram", 0, "limit VRAM use to N MiB (0 = all)")
	idleOnly := fs.Bool("idle-only", false, "only accept jobs when the system is idle")
	inviteToken := fs.String("invite", "", "pool invite token (skip pool selection)")
	dryRun := fs.Bool("dry-run", false, "print the gpunet-node command and exit")
	fs.Parse(args)

	creds, err := loadCreds()
	if err != nil {
		return errors.New("no credentials — run `gpunet login` first")
	}

	// Optional invite handling: redeem before bootstrap so the user lands
	// in the right pool immediately.
	if *inviteToken != "" {
		if err := redeemInvite(creds, *inviteToken); err != nil {
			fmt.Fprintln(os.Stderr, "gpunet: warning — invite redeem failed:", err)
		}
	}

	boot, err := fetchBootstrap(creds)
	if err != nil {
		return err
	}

	// Build gpunet-node argv.  Keep this minimal — gpunet-node has its own
	// config file for the long tail; gpunet just hands over identity + server.
	argv := []string{
		"--server", boot.WSEndpoint,
		"--agent-id", creds.AgentID,
		"--agent-key", creds.AgentKey,
	}
	if boot.PoolSlug != "" {
		argv = append(argv, "--pool", boot.PoolSlug)
	}
	if *maxVRAM > 0 {
		argv = append(argv, "--max-vram-mib", fmt.Sprint(*maxVRAM))
	}
	if *idleOnly {
		argv = append(argv, "--idle-only")
	}

	if *dryRun || *jsonOut {
		out := map[string]any{
			"binary": *binary,
			"argv":   argv,
			"pool":   boot.PoolSlug,
			"ws":     boot.WSEndpoint,
		}
		if *jsonOut {
			_ = json.NewEncoder(os.Stdout).Encode(out)
		} else {
			fmt.Println(*binary, strings.Join(argv, " "))
		}
		if *dryRun {
			return nil
		}
	} else {
		fmt.Println("  ▸ connecting", creds.AgentID, "to pool", boot.PoolSlug)
		fmt.Println("    via", boot.WSEndpoint)
		fmt.Println("    (Ctrl-C to disconnect cleanly)")
		fmt.Println()
	}

	// Exec gpunet-node, forwarding signals.
	ctx, cancel := signal.NotifyContext(context.Background(),
		syscall.SIGINT, syscall.SIGTERM)
	defer cancel()
	cmd := exec.CommandContext(ctx, *binary, argv...)
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr
	cmd.Stdin = os.Stdin
	// Record our PID so `gpunet stop` and the widget can find us.  Best-effort
	// — failure here doesn't block the connect.
	pidPath := controlPIDPath()
	if pidPath != "" {
		_ = os.MkdirAll(filepath.Dir(pidPath), 0o700)
		_ = os.WriteFile(pidPath, []byte(fmt.Sprint(os.Getpid())), 0o600)
		defer os.Remove(pidPath)
	}
	if err := cmd.Run(); err != nil {
		// If the user Ctrl-C'd, treat as clean exit.
		if ctx.Err() != nil {
			return nil
		}
		// Common case: gpunet-node not on PATH.
		if errors.Is(err, exec.ErrNotFound) {
			return fmt.Errorf("gpunet-node binary not found on PATH (set --gpunet-node=…)")
		}
		return fmt.Errorf("gpunet-node exited: %w", err)
	}
	return nil
}

// ── turn ────────────────────────────────────────────────────────────────────
// Run a standalone TURN relay node. This is a thin launcher over the
// `gpunet-turn` binary: flags pass straight through, and --server defaults to
// the saved login, so a dedicated relay box comes up with just
//
//     gpunet turn --token <pair-token>
//
// Note: a normal `gpunet connect` on a relay-capable node already runs TURN
// automatically — this command is only for relay-only machines.
func cmdTurn(args []string) error {
	binary := "gpunet-turn"
	// Peel an optional --gpunet-turn=PATH override; forward everything else to
	// the relay binary verbatim (--listen/--realm/--token/--external-ip/…).
	var fwd []string
	hasServer := false
	for i := 0; i < len(args); i++ {
		a := args[i]
		switch {
		case a == "--gpunet-turn" && i+1 < len(args):
			binary = args[i+1]
			i++
		case strings.HasPrefix(a, "--gpunet-turn="):
			binary = strings.TrimPrefix(a, "--gpunet-turn=")
		default:
			if a == "--server" || strings.HasPrefix(a, "--server=") {
				hasServer = true
			}
			fwd = append(fwd, a)
		}
	}
	// Default the server to the saved login when the operator didn't pass one.
	if !hasServer {
		if c, err := loadCreds(); err == nil && c.Server != "" {
			fwd = append([]string{"--server", c.Server}, fwd...)
		}
	}

	ctx, cancel := signal.NotifyContext(context.Background(),
		syscall.SIGINT, syscall.SIGTERM)
	defer cancel()
	cmd := exec.CommandContext(ctx, binary, fwd...)
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr
	cmd.Stdin = os.Stdin
	if err := cmd.Run(); err != nil {
		if ctx.Err() != nil {
			return nil
		}
		if errors.Is(err, exec.ErrNotFound) {
			return fmt.Errorf("gpunet-turn binary not found on PATH (set --gpunet-turn=…)")
		}
		return fmt.Errorf("gpunet-turn exited: %w", err)
	}
	return nil
}

type bootstrap struct {
	PoolSlug   string `json:"pool_slug"`
	WSEndpoint string `json:"ws_endpoint"`
	BaseURL    string `json:"base_url"`
}

func fetchBootstrap(c *credentials) (*bootstrap, error) {
	// Use the agent's auto-mint endpoint to list pools the rig can use.
	req, _ := http.NewRequest("GET",
		strings.TrimRight(c.Server, "/")+"/api/agent/pools", nil)
	req.Header.Set("X-Agent-Key", c.AgentKey)
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return nil, fmt.Errorf("bootstrap: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != 200 {
		raw, _ := io.ReadAll(resp.Body)
		return nil, fmt.Errorf("bootstrap: %d %s", resp.StatusCode, raw)
	}
	var d struct {
		Pools []struct {
			ID      int64  `json:"id"`
			Name    string `json:"name"`
			Slug    string `json:"slug"`
			BaseURL string `json:"base_url"`
		} `json:"pools"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&d); err != nil {
		return nil, err
	}
	b := &bootstrap{
		WSEndpoint: httpToWS(strings.TrimRight(c.Server, "/")) + "/ws/agent",
	}
	if len(d.Pools) > 0 {
		b.PoolSlug = d.Pools[0].Slug
		b.BaseURL = d.Pools[0].BaseURL
	}
	return b, nil
}

func httpToWS(u string) string {
	if strings.HasPrefix(u, "https://") {
		return "wss://" + strings.TrimPrefix(u, "https://")
	}
	if strings.HasPrefix(u, "http://") {
		return "ws://" + strings.TrimPrefix(u, "http://")
	}
	return u
}

func redeemInvite(c *credentials, token string) error {
	body, _ := json.Marshal(map[string]string{"invite": token})
	// Note: /api/pools/join requires a *user* session, not an agent key.
	// On a fresh CLI install we don't have one, so this is best-effort —
	// the user can also redeem via the web UI before running `gpunet connect`.
	resp, err := http.Post(strings.TrimRight(c.Server, "/")+"/api/pools/join",
		"application/json", bytes.NewReader(body))
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode/100 != 2 {
		raw, _ := io.ReadAll(resp.Body)
		return fmt.Errorf("%d %s", resp.StatusCode, raw)
	}
	return nil
}

// controlPIDPath is where `gpunet connect` parks its PID for `gpunet stop`
// (and the desktop widget) to read.  Sibling of credentials.json on each
// platform.  Empty string means we can't write one (no HOME), in which
// case stop falls back to "Ctrl-C the foreground process".
func controlPIDPath() string {
	p := credsPath()
	if p == "" {
		return ""
	}
	return filepath.Join(filepath.Dir(p), "connect.pid")
}

// ── helpers ──────────────────────────────────────────────────────────────

func defaultServer() string {
	if s := os.Getenv("GPUNET_SERVER"); s != "" {
		return s
	}
	if s := os.Getenv("SURD_SERVER"); s != "" {
		return s
	}
	// If we've logged in before, fall through to the saved value.
	if c, err := loadCreds(); err == nil {
		return c.Server
	}
	return ""
}

// tryOpenBrowser is best-effort — we never error out the login flow if
// the browser launcher fails (containers, headless, etc).
func tryOpenBrowser(url string) error {
	var cmd *exec.Cmd
	switch runtime.GOOS {
	case "darwin":
		cmd = exec.Command("open", url)
	case "windows":
		cmd = exec.Command("rundll32", "url.dll,FileProtocolHandler", url)
	default:
		cmd = exec.Command("xdg-open", url)
	}
	return cmd.Start()
}
