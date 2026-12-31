// Copyright 2026 Jabrail Khalilov
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package agentanalytics

import (
	_ "embed"
	"encoding/json"
	"fmt"
	"os"
	"slices"
	"strings"
	"testing"
)

const labRevision = "ca97e7d96849d76ee5459cce69d433e7a9f75e51"

//go:embed lab_fixtures.json
var labFixtures []byte

type labEvent struct {
	Kind      string          `json:"event_type"`
	Turn      int             `json:"turn"`
	Content   json.RawMessage `json:"content"`
	Error     string          `json:"error_message"`
	Truncated bool            `json:"is_truncated"`
}

// The SQLite adapter expects the content column as JSON text. Keep a parsed
// copy of the same data in the handout so students can inspect the raw events.
func labRows(id string, events []labEvent) (raw, sql []map[string]any) {
	for i, e := range events {
		r := map[string]any{
			"agent": "shop", "session_id": id, "user_id": "demo",
			"invocation_id": fmt.Sprintf("i%d", e.Turn),
			"timestamp":     fmt.Sprintf("2026-01-01T00:00:%02d.000000Z", i),
			"event_id":      fmt.Sprintf("e%02d", i),
			"event_type":    e.Kind,
			"is_truncated":  e.Truncated,
			"content":       e.Content,
		}
		if e.Error != "" {
			r["status"], r["error_message"] = "ERROR", e.Error
		}
		raw = append(raw, r)
		copyRow := cloneEventRow(r)
		copyRow["content"] = string(e.Content)
		sql = append(sql, copyRow)
	}
	return raw, sql
}

// Project only columns used in the lab. The two upstream views have
// different schemas, so keep invocation fields out of session records.
func labColumns(rows []evalViewExecResultRow, turn bool) []map[string]any {
	var result []map[string]any
	for _, r := range rows {
		out := map[string]any{
			"session_id":                           r.SessionID,
			"tool_call_count":                      r.ToolCallCount,
			"tool_error_count":                     r.ToolErrorCount,
			"has_error":                            r.HasError,
			"has_tool_loop":                        r.HasToolLoop,
			"max_consecutive_identical_tool_calls": r.MaxConsecutiveIdenticalToolCalls,
			"distinct_tools_used":                  r.DistinctToolsUsed,
			"has_truncated_content":                r.HasTruncatedContent,
			"eval_ready":                           r.EvalReady,
			"trace":                                r.Trace,
		}
		if turn {
			out["turn_index"], out["invocation_id"] = r.TurnIndex, r.InvocationID
		} else {
			out["turn_count"] = r.TurnCount
		}
		result = append(result, out)
	}
	return result
}

// These are configuration checks, separate from simulating a lost log row.
func labAllowlist(t *testing.T) map[string]any {
	t.Helper()
	config := DefaultConfig()
	config.ProjectID, config.DatasetID, config.TableName = "test-project", "test_dataset", "events"
	config.CreateEvalViews = true
	for _, name := range evalViewRequiredEvents {
		if name != EventToolError {
			config.EventAllowlist = append(config.EventAllowlist, name)
		}
	}
	_, err := validateConfig(config)
	if err == nil || !strings.Contains(err.Error(), "missing: [TOOL_ERROR]") {
		t.Fatal("expected config validation to reject the missing TOOL_ERROR event")
	}
	bad := map[string]any{"events": config.EventAllowlist, "accepted": false, "error": err.Error()}
	config.EventAllowlist = append(config.EventAllowlist, EventToolError)
	if _, err := validateConfig(config); err != nil {
		t.Fatalf("complete allowlist rejected: %v", err)
	}
	return map[string]any{
		"missing_tool_error": bad,
		"complete":           map[string]any{"events": config.EventAllowlist, "accepted": true, "error": nil},
	}
}

func TestADKTraceLab(t *testing.T) {
	output := os.Getenv("ADK_LAB_OUT")
	if output == "" {
		t.Fatal("set ADK_LAB_OUT to the destination JSON file")
	}
	allowlist := labAllowlist(t)
	cfg := Config{ProjectID: "p", DatasetID: "d", TableName: "t"}
	defs, err := cfg.EvalViewDefinitions()
	if err != nil {
		t.Fatal(err)
	}
	if len(defs) != 2 || defs[0].Name != "v_eval_session" || defs[1].Name != "v_eval_turn" {
		t.Fatal("unexpected evaluation view definitions")
	}
	var fixtures map[string][]labEvent
	if err := json.Unmarshal(labFixtures, &fixtures); err != nil {
		t.Fatal(err)
	}
	// Expectations come from the exercise, never from the SQL being run.
	want := map[string]struct {
		calls, errors, maxRun int64
		tools                 []string
		ready, truncated      bool
		turnReady             []bool
	}{
		"retry":     {2, 1, 2, []string{"price_lookup"}, true, false, []bool{true}},
		"no_error":  {2, 0, 2, []string{"price_lookup"}, true, false, []bool{true}},
		"approval":  {1, 0, 1, []string{"check_order"}, true, false, []bool{false, false}},
		"loop":      {3, 0, 3, []string{"check_order"}, true, false, []bool{true}},
		"truncated": {1, 0, 1, []string{"price_lookup"}, false, true, []bool{false, true}},
		"history":   {1, 0, 1, []string{"price_lookup"}, true, false, []bool{true, true}},
	}
	if len(fixtures) != len(want) {
		t.Fatal("unexpected number of fixtures")
	}
	cases := make(map[string]any)
	for id, w := range want {
		raw, sql := labRows(id, fixtures[id])
		sessions := executeEvalViewSQL(t, defs[0].Query, sql)
		turns := executeEvalViewSQL(t, defs[1].Query, sql)
		slices.SortFunc(turns, func(a, b evalViewExecResultRow) int { return int(a.TurnIndex - b.TurnIndex) })
		if len(sessions) != 1 || len(turns) != len(w.turnReady) || sessions[0].TurnCount != int64(len(turns)) {
			t.Fatalf("%s: unexpected view cardinality", id)
		}
		s := sessions[0]
		if s.EvalReady != w.ready || s.HasTruncatedContent != w.truncated || s.ToolCallCount != w.calls ||
			s.ToolErrorCount != w.errors || s.HasError != (w.errors != 0) || s.HasToolLoop != (w.maxRun >= 3) ||
			s.MaxConsecutiveIdenticalToolCalls != w.maxRun || !slices.Equal(s.DistinctToolsUsed, w.tools) {
			t.Fatalf("%s: unexpected session metrics", id)
		}
		for i, row := range turns {
			if row.TurnIndex != int64(i) || row.EvalReady != w.turnReady[i] || row.HasTruncatedContent != (w.truncated && i == 0) {
				t.Fatalf("%s: invalid readiness for turn %d", id, i)
			}
		}
		cases[id] = map[string]any{
			"events":         raw,
			"v_eval_turn":    labColumns(turns, true),
			"v_eval_session": labColumns(sessions, false),
		}
	}
	data, err := json.MarshalIndent(map[string]any{
		"commit": labRevision, "cases": cases, "allowlist": allowlist,
	}, "", "  ")
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(output, append(data, '\n'), 0o600); err != nil {
		t.Fatal(err)
	}
}
