package paramnorm

import (
	"encoding/json"
	"errors"
	"fmt"
	"reflect"
	"slices"
	"sort"
	"strings"
	"testing"
)

var applyKey = RowKey{Identity: "a", Model: "m"}

// A chat row with drops, level and switch translations, a refusal and a cap.
const applyRow = `{"identity":"a","model":"m","params":{
	"temperature":"ignored",
	"top_k":"supported",
	"reasoning_effort":{"medium":"translate:level:high","none":"translate:enable_thinking","high":"supported"},
	"chat_template_kwargs.enable_thinking":{"false":"translate:enable_thinking","true":"supported"},
	"chat_template_kwargs.thinking":{"false":"translate:reasoning_effort"},
	"enable_thinking":{"false":"supported","true":"supported"},
	"thinking.type":{"between_tools":"translate:thinking","disabled":"translate:reasoning_effort"},
	"logprobs":"rejected",
	"max_tokens":{"limits":{"max":1000}}}}`

// planApply plans body for the one row in rows and applies its plan.
func planApply(t *testing.T, rows string, ep Endpoint, body string, opts PlanOptions) ApplyResult {
	t.Helper()
	return planApplyKey(t, rows, ep, body, opts, applyKey)
}

func planApplyKey(t *testing.T, rows string, ep Endpoint, body string, opts PlanOptions, key RowKey) ApplyResult {
	t.Helper()
	rs := mustParse(t, bundle(1, "", rows))
	p, err := Plan(rs, []byte(body), ep, []RowKey{key}, opts)
	var reject *RejectError
	if err != nil && !errors.As(err, &reject) {
		t.Fatalf("Plan: %v", err)
	}
	res, err := Apply([]byte(body), ep, p.Rows[0])
	if err != nil {
		t.Fatalf("Apply: %v", err)
	}
	return res
}

func changeStrings(r ApplyResult) []string {
	var out []string
	for _, c := range r.Changes {
		if c.Step != StepRules {
			out = append(out, "wrong step "+string(c.Step))
		}
		switch c.Action {
		case ActionTranslated:
			out = append(out, c.Param+":"+c.From+"->"+c.To)
		case ActionDropped:
			out = append(out, c.Param)
		default:
			out = append(out, "action "+string(c.Action))
		}
	}
	return out
}

func skippedStrings(r ApplyResult) []string {
	var out []string
	for _, d := range r.Skipped {
		out = append(out, d.Param+":"+d.Class)
	}
	return out
}

func decodeObj(t *testing.T, b []byte) map[string]any {
	t.Helper()
	var m map[string]any
	if err := json.Unmarshal(b, &m); err != nil {
		t.Fatalf("not JSON: %v: %s", err, b)
	}
	return m
}

// unchanged checks Apply returned the body as it came and reported nothing.
func unchanged(t *testing.T, body string, r ApplyResult) {
	t.Helper()
	if string(r.Body) != body {
		t.Errorf("body changed:\n got %s\nwant %s", r.Body, body)
	}
	if r.Changed() {
		t.Errorf("changes reported: %v", changeStrings(r))
	}
}

func TestApplyDropsIgnoredValues(t *testing.T) {
	r := planApply(t, applyRow, EndpointChat, `{"model":"m","messages":[],"temperature":0.3,"top_k":5}`, PlanOptions{})
	m := decode(t, r.Body)
	if _, ok := m["temperature"]; ok {
		t.Error("temperature kept")
	}
	if m["top_k"] != float64(5) {
		t.Error("a supported value must stay")
	}
	if got := changeStrings(r); !reflect.DeepEqual(got, []string{"temperature"}) {
		t.Errorf("changes %v", got)
	}
	if c := r.Changes[0]; c.Action != ActionDropped || c.From != ClassPresent {
		t.Errorf("change %+v", c)
	}
}

func TestApplyTranslatesLevels(t *testing.T) {
	r := planApply(t, applyRow, EndpointChat, `{"model":"m","messages":[],"reasoning_effort":"medium"}`, PlanOptions{})
	if decode(t, r.Body)["reasoning_effort"] != "high" {
		t.Errorf("body %s", r.Body)
	}
	if got := changeStrings(r); !reflect.DeepEqual(got, []string{"reasoning_effort:medium->high"}) {
		t.Errorf("changes %v", got)
	}
	body := `{"model":"m","messages":[],"reasoning_effort":"high"}`
	unchanged(t, body, planApply(t, applyRow, EndpointChat, body, PlanOptions{}))
}

func TestApplyTranslatesThinkingOff(t *testing.T) {
	// a template switch off -> the top-level switch the row reads; the rest of the container stays
	r := planApply(t, applyRow, EndpointChat, `{"model":"m","messages":[],"chat_template_kwargs":{"enable_thinking":false,"other":1}}`, PlanOptions{})
	m := decode(t, r.Body)
	if m["enable_thinking"] != false || !reflect.DeepEqual(m["chat_template_kwargs"], map[string]any{"other": float64(1)}) {
		t.Errorf("body %s", r.Body)
	}
	if got := changeStrings(r); !reflect.DeepEqual(got, []string{"chat_template_kwargs.enable_thinking:false->enable_thinking:off"}) {
		t.Errorf("changes %v", got)
	}

	// reasoning_effort none -> enable_thinking false
	m = decode(t, planApply(t, applyRow, EndpointChat, `{"model":"m","messages":[],"reasoning_effort":"none"}`, PlanOptions{}).Body)
	if _, ok := m["reasoning_effort"]; ok || m["enable_thinking"] != false {
		t.Errorf("none: %v", m)
	}

	// chat_template_kwargs.thinking false -> reasoning_effort none; the empty container goes
	m = decode(t, planApply(t, applyRow, EndpointChat, `{"model":"m","messages":[],"chat_template_kwargs":{"thinking":false}}`, PlanOptions{}).Body)
	if _, ok := m["chat_template_kwargs"]; ok || m["reasoning_effort"] != "none" {
		t.Errorf("ctk thinking: %v", m)
	}

	// thinking.type between_tools is not off and not translated: Plan avoids
	// the row; a request sent to it anyway goes as it came, nothing skipped
	body := `{"model":"m","thinking":{"type":"between_tools"},"messages":[]}`
	r = planApply(t, applyRow, EndpointChat, body, PlanOptions{})
	unchanged(t, body, r)
	if got := skippedStrings(r); len(got) != 0 {
		t.Errorf("skipped %v", got)
	}
	// a Rewrite for between_tools built by hand: never written as off (it is
	// not off), sent as it came and reported skipped
	bt := Decision{Value: Value{Param: "thinking.type", Class: "between_tools"}, Category: CategoryTranslate, Do: Rewrite, Translation: "thinking", Status: Status{Kind: StatusTranslate, Translation: "thinking"}}
	for _, ep := range []Endpoint{EndpointMessages, EndpointChat} {
		hr, err := Apply([]byte(body), ep, RowPlan{Row: applyKey, Servable: true, Decisions: []Decision{bt}})
		if err != nil {
			t.Fatalf("Apply: %v", err)
		}
		unchanged(t, body, hr)
		if got := skippedStrings(hr); !reflect.DeepEqual(got, []string{"thinking.type:between_tools"}) {
			t.Errorf("%s hand-built between_tools: skipped %v", ep, got)
		}
	}

	// thinking disabled -> reasoning_effort none: the whole thinking object goes
	m = decode(t, planApply(t, applyRow, EndpointChat, `{"model":"m","messages":[],"thinking":{"type":"disabled","display":"omitted","budget_tokens":1024}}`, PlanOptions{}).Body)
	if _, ok := m["thinking"]; ok || m["reasoning_effort"] != "none" {
		t.Errorf("thinking disabled: %v", m)
	}
}

func TestApplyTargetAlreadySent(t *testing.T) {
	// the target already says off: only the source goes
	r := planApply(t, applyRow, EndpointChat, `{"model":"m","messages":[],"reasoning_effort":"none","enable_thinking":false}`, PlanOptions{})
	if string(r.Body) != `{"model":"m","messages":[],"enable_thinking":false}` || len(r.Changes) != 1 {
		t.Errorf("%s %v", r.Body, changeStrings(r))
	}
	// the target says something else: both stay as sent
	body := `{"model":"m","messages":[],"reasoning_effort":"none","enable_thinking":true}`
	r = planApply(t, applyRow, EndpointChat, body, PlanOptions{})
	unchanged(t, body, r)
	if got := skippedStrings(r); !reflect.DeepEqual(got, []string{"reasoning_effort:none"}) {
		t.Errorf("skipped %v", got)
	}
}

func TestApplyTargetAlreadyOffTakesTheWholeThinking(t *testing.T) {
	const row = `{"identity":"a","model":"m","params":{"thinking.type":{"disabled":"translate:enable_thinking"},"enable_thinking":{"false":"supported"}}}`
	r := planApply(t, row, EndpointChat, `{"model":"m","thinking":{"type":"disabled","budget_tokens":1024},"enable_thinking":false}`, PlanOptions{})
	if string(r.Body) != `{"model":"m","enable_thinking":false}` ||
		!reflect.DeepEqual(changeStrings(r), []string{"thinking.type:disabled->enable_thinking:off", "thinking.budget_tokens"}) {
		t.Errorf("%s %v", r.Body, changeStrings(r))
	}
}

// Off wins over a level where the row needs the off written another way: the
// level goes and the row gets what it would get with the off alone.
func TestApplyOffWinsOverLevel(t *testing.T) {
	const params = `"reasoning_effort":{"low":"supported","medium":"rejected","minimal":"translate:level:low","none":"supported"},` +
		`"enable_thinking":{"false":"translate:reasoning_effort","true":"supported"},` +
		`"chat_template_kwargs.enable_thinking":{"false":"rejected"},` +
		`"chat_template_kwargs.thinking":{"false":"supported"},` +
		`"thinking.type":{"disabled":"translate:reasoning_effort","enabled":"supported"}`
	const row = `{"identity":"a","model":"m","params":{` + params + `}}`
	const none = `{"model":"m","reasoning_effort":"none"}`
	for _, c := range []struct {
		name, body, want string
		servable         bool
		changes, skipped []string
	}{
		{"a level the row takes, in the off's own target", `{"model":"m","enable_thinking":false,"reasoning_effort":"low"}`, none, true,
			[]string{"reasoning_effort", "enable_thinking:false->reasoning_effort:off"}, nil},
		{"a level the row refuses: served all the same", `{"model":"m","thinking":{"type":"disabled"},"reasoning_effort":"medium"}`, none, true,
			[]string{"reasoning_effort", "thinking.type:disabled->reasoning_effort:off"}, nil},
		{"a level to be translated", `{"model":"m","enable_thinking":false,"reasoning_effort":"minimal"}`, none, true,
			[]string{"reasoning_effort", "enable_thinking:false->reasoning_effort:off"}, nil},
		{"two level spellings", `{"model":"m","enable_thinking":false,"reasoning_effort":"low","reasoning":{"effort":"high"}}`, none, true,
			[]string{"reasoning.effort", "reasoning_effort", "enable_thinking:false->reasoning_effort:off"}, nil},
		{"a level beside another chat_template_kwargs member", `{"model":"m","enable_thinking":false,"chat_template_kwargs":{"reasoning_effort":"low","x":1}}`,
			`{"model":"m","chat_template_kwargs":{"x":1},"reasoning_effort":"none"}`, true,
			[]string{"chat_template_kwargs.reasoning_effort", "enable_thinking:false->reasoning_effort:off"}, nil},
		{"an off the row reads as sent: the level is the row's business", `{"model":"m","chat_template_kwargs":{"thinking":false},"reasoning_effort":"low"}`, "", true, nil, nil},
		{"two offs, one translated and one read as sent", `{"model":"m","enable_thinking":false,"chat_template_kwargs":{"thinking":false},"reasoning_effort":"low"}`,
			`{"model":"m","chat_template_kwargs":{"thinking":false},"reasoning_effort":"none"}`, true,
			[]string{"reasoning_effort", "enable_thinking:false->reasoning_effort:off"}, nil},
		{"an off the row refuses", `{"model":"m","chat_template_kwargs":{"enable_thinking":false},"reasoning_effort":"low"}`, "", false, nil, nil},
		{"one off translated, another refused", `{"model":"m","enable_thinking":false,"chat_template_kwargs":{"enable_thinking":false},"reasoning_effort":"low"}`, "", false,
			nil, []string{"enable_thinking:false"}},
		{"thinking asked for by a switch too", `{"model":"m","enable_thinking":false,"thinking":{"type":"enabled"},"reasoning_effort":"low"}`, "", true,
			nil, []string{"enable_thinking:false"}},
		{"a thinking value not read", `{"model":"m","enable_thinking":false,"chat_template_kwargs":{"thinking":"no"},"reasoning_effort":"low"}`, "", false,
			nil, []string{"enable_thinking:false"}},
		{"another value not read: the body stays, the level's own rewrite is reported", `{"model":"m","enable_thinking":false,"reasoning_effort":"minimal","Temperature":1}`, "", false,
			nil, []string{"enable_thinking:false", "reasoning_effort:minimal"}},
		{"another value not read beside a refused level: no off wins, the row is avoided", `{"model":"m","enable_thinking":false,"reasoning_effort":"medium","Temperature":1}`, "", false,
			nil, []string{"enable_thinking:false"}},
		{"a level alone", `{"model":"m","reasoning_effort":"low"}`, "", true, nil, nil},
	} {
		for _, req := range []bool{false, true} {
			opts := PlanOptions{RequireParameters: req}
			p, _ := Plan(mustParse(t, bundle(1, "", row)), []byte(c.body), EndpointChat, []RowKey{applyKey}, opts)
			r := planApply(t, row, EndpointChat, c.body, opts)
			for _, d := range p.Rows[0].Decisions {
				if d.OffWins && (d.Do != Drop || d.Translation != "" || d.NoRule) {
					t.Errorf("%s: %+v", c.name, d)
				}
				// Plan says the level is dropped only where Apply drops it.
				if d.OffWins && c.want == "" {
					t.Errorf("%s (require %v): OffWins on a body Apply leaves as sent: %+v", c.name, req, d)
				}
			}
			want := c.want
			if want == "" {
				want = c.body
			}
			if string(r.Body) != want || fmt.Sprint(changeStrings(r)) != fmt.Sprint(c.changes) {
				t.Errorf("%s (require %v): body %s changes %v", c.name, req, r.Body, changeStrings(r))
			}
			if !req && fmt.Sprint(skippedStrings(r)) != fmt.Sprint(c.skipped) {
				t.Errorf("%s: skipped %v", c.name, skippedStrings(r))
			}
			if c.want != "" || !req {
				if p.Rows[0].Servable != c.servable {
					t.Errorf("%s (require %v): servable %v", c.name, req, p.Rows[0].Servable)
				}
			}
		}
	}
}

// The off may itself be a level spelling: it is kept, the other spelling goes.
func TestApplyOffWinsWhereTheOffIsALevel(t *testing.T) {
	const row = `{"identity":"a","model":"m","params":{"reasoning_effort":{"none":"translate:enable_thinking"},"enable_thinking":{"false":"supported"},"thinking.type":{"disabled":"supported"}}}`
	r := planApply(t, row, EndpointChat, `{"model":"m","reasoning_effort":"none","reasoning":{"effort":"high"}}`, PlanOptions{})
	if string(r.Body) != `{"model":"m","enable_thinking":false}` ||
		!reflect.DeepEqual(changeStrings(r), []string{"reasoning.effort", "reasoning_effort:none->enable_thinking:off"}) {
		t.Errorf("%s %v", r.Body, changeStrings(r))
	}
	// an off read as sent, after the translated one, changes nothing
	r = planApply(t, row, EndpointChat, `{"model":"m","reasoning_effort":"none","reasoning":{"effort":"high"},"thinking":{"type":"disabled"}}`, PlanOptions{})
	if string(r.Body) != `{"model":"m","thinking":{"type":"disabled"},"enable_thinking":false}` {
		t.Errorf("%s %v", r.Body, changeStrings(r))
	}
}

// Where the off cannot be written (its target is an object that says something
// else), nothing overrides the level: it goes by the row's rules, and a row
// that refuses it stays avoided.
func TestApplyOffWinsOnlyWithTheOffWritten(t *testing.T) {
	const row = `{"identity":"a","model":"m","params":{"enable_thinking":{"false":"translate:thinking"},"reasoning_effort":{"minimal":"translate:level:high"},"thinking.type":{"disabled":"supported"}}}`
	r := planApply(t, row, EndpointChat, `{"model":"m","enable_thinking":false,"thinking":{"budget_tokens":2048},"reasoning_effort":"minimal"}`, PlanOptions{})
	if string(r.Body) != `{"model":"m","enable_thinking":false,"thinking":{"budget_tokens":2048},"reasoning_effort":"high"}` ||
		!reflect.DeepEqual(changeStrings(r), []string{"reasoning_effort:minimal->high"}) || !reflect.DeepEqual(skippedStrings(r), []string{"enable_thinking:false"}) {
		t.Errorf("%s %v %v", r.Body, changeStrings(r), skippedStrings(r))
	}
	const refuses = `{"identity":"a","model":"m","params":{"enable_thinking":{"false":"translate:thinking"},"reasoning_effort":{"minimal":"rejected"}}}`
	for _, th := range []string{`{}`, `{"type":null}`} {
		body := `{"model":"m","enable_thinking":false,"thinking":` + th + `,"reasoning_effort":"minimal"}`
		p, _ := Plan(mustParse(t, bundle(1, "", refuses)), []byte(body), EndpointChat, []RowKey{applyKey}, PlanOptions{})
		if p.Rows[0].Servable {
			t.Errorf("%s: servable, though the off cannot be written", body)
		}
		unchanged(t, body, planApply(t, refuses, EndpointChat, body, PlanOptions{}))
	}
}

func TestApplyBothEffortSpellingsOnChatNotTranslated(t *testing.T) {
	body := `{"model":"m","reasoning_effort":"medium","reasoning":{"effort":"medium"}}`
	unchanged(t, body, planApply(t, applyRow, EndpointChat, body, PlanOptions{}))
}

func TestApplyOffContradictedElsewhereLeftAsSent(t *testing.T) {
	const row = `{"identity":"a","model":"m","params":{"thinking.type":{"disabled":"translate:enable_thinking"},"reasoning_effort":{"high":"supported","none":"supported"},"enable_thinking":{"true":"supported","false":"supported"}}}`
	for _, body := range []string{
		`{"model":"m","thinking":{"type":"disabled"},"chat_template_kwargs":{"enable_thinking":true}}`,
	} {
		r := planApply(t, row, EndpointChat, body, PlanOptions{})
		unchanged(t, body, r)
		if got := skippedStrings(r); !reflect.DeepEqual(got, []string{"thinking.type:disabled"}) {
			t.Errorf("%s: skipped %v", body, got)
		}
	}
	// an off elsewhere is no contradiction
	r := planApply(t, row, EndpointChat, `{"model":"m","thinking":{"type":"disabled"},"reasoning_effort":"none"}`, PlanOptions{})
	if string(r.Body) != `{"model":"m","reasoning_effort":"none","enable_thinking":false}` {
		t.Errorf("body %s", r.Body)
	}
	// a level elsewhere contradicts a reasoning_effort none too
	const row2 = `{"identity":"a","model":"m","params":{"reasoning_effort":{"none":"translate:enable_thinking"},"thinking.type":{"adaptive":"supported"}}}`
	body := `{"model":"m","reasoning_effort":"none","thinking":{"type":"adaptive"}}`
	unchanged(t, body, planApply(t, row2, EndpointChat, body, PlanOptions{}))
}

func TestApplyTargetContainerNotAnObject(t *testing.T) {
	const row = `{"identity":"a","model":"m","params":{"reasoning_effort":{"none":"translate:chat_template_kwargs"}}}`
	// null counts as not sent: the container is created
	r := planApply(t, row, EndpointChat, `{"model":"m","chat_template_kwargs":null,"reasoning_effort":"none"}`, PlanOptions{})
	if string(r.Body) != `{"model":"m","chat_template_kwargs":{"enable_thinking":false}}` || len(r.Changes) != 1 {
		t.Errorf("%s %v", r.Body, changeStrings(r))
	}
	// [] cannot take the member: the source stays (Plan avoids a container
	// sent as a non-object anyway; Apply must not half-apply)
	doc, err := parseDoc([]byte(`{"chat_template_kwargs":[],"reasoning_effort":"none"}`))
	if err != nil {
		t.Fatal(err)
	}
	d := Decision{Value: Value{Param: "reasoning_effort", Class: "none"}, Do: Rewrite, Translation: "chat_template_kwargs"}
	if _, ok := doc.translate(EndpointChat, d, []Decision{d}); ok {
		t.Error("written into a non-object container")
	}
	out, _ := doc.marshal()
	if string(out) != `{"chat_template_kwargs":[],"reasoning_effort":"none"}` {
		t.Errorf("half applied: %s", out)
	}
}

func TestApplyOnlyOffBecomesOff(t *testing.T) {
	const row = `{"identity":"a","model":"m","params":{"enable_thinking":{"true":"translate:thinking"}}}`
	body := `{"model":"m","enable_thinking":true}`
	r := planApply(t, row, EndpointChat, body, PlanOptions{})
	unchanged(t, body, r)
	if len(r.Skipped) != 1 {
		t.Errorf("skipped %v", skippedStrings(r))
	}
}

func TestApplyOutputCapSentAsItCame(t *testing.T) {
	// D10 (cutting to the row's cap) is not applied: over the limit, as sent.
	for _, ep := range []Endpoint{EndpointChat, EndpointMessages, EndpointResponses} {
		body := `{"model":"m","messages":[],"max_tokens":5000,"max_completion_tokens":5000,"max_output_tokens":5000}`
		unchanged(t, body, planApply(t, applyRow, ep, body, PlanOptions{}))
	}
}

func TestApplyLeavesTheRestAlone(t *testing.T) {
	// refused (routing's business), no rule, passthrough: the body as it came
	body := `{"model":"m","messages":[{"role":"user","content":"a <b> & c"}],"logprobs":true,"seed":7, "n":1}`
	r := planApply(t, applyRow, EndpointChat, body, PlanOptions{})
	unchanged(t, body, r)
	if &r.Body[0] != &[]byte(body)[0] && string(r.Body) != body {
		t.Error("unchanged body must be returned as it came")
	}
	// fields keep their order and bytes (no HTML escaping)
	r = planApply(t, applyRow, EndpointChat, `{"model":"m","messages":[{"role":"user","content":"a <b> & c"}],"temperature":1}`, PlanOptions{})
	if string(r.Body) != `{"model":"m","messages":[{"role":"user","content":"a <b> & c"}]}` {
		t.Errorf("body %s", r.Body)
	}
	// a row with no rules at all
	body = `{"model":"x","temperature":1}`
	unchanged(t, body, planApplyKey(t, applyRow, EndpointChat, body, PlanOptions{}, RowKey{Identity: "other", Model: "x"}))
}

func TestApplyRequireParametersDropsNothing(t *testing.T) {
	body := `{"model":"m","messages":[],"temperature":0.3}`
	unchanged(t, body, planApply(t, applyRow, EndpointChat, body, PlanOptions{RequireParameters: true}))
}

func TestApplyInvalidKeyChangesNothing(t *testing.T) {
	body := `{"model":"m","temperature":0.3}`
	r, err := Apply([]byte(body), EndpointChat, RowPlan{InvalidKey: true, Decisions: []Decision{{Value: Value{Param: "temperature", Class: ClassPresent}, Status: Status{Kind: StatusIgnored}, Do: Drop}}})
	if err != nil {
		t.Fatal(err)
	}
	unchanged(t, body, r)
}

func TestApplyUnknownStatusNeverActs(t *testing.T) {
	// a hand-built decision with no rule behind it is not acted on
	body := `{"model":"m","temperature":0.3}`
	r, err := Apply([]byte(body), EndpointChat, RowPlan{Decisions: []Decision{{Value: Value{Param: "temperature", Class: ClassPresent}, Do: Drop}}})
	if err != nil {
		t.Fatal(err)
	}
	unchanged(t, body, r)
}

func TestApplyNotAnObject(t *testing.T) {
	rp := RowPlan{Decisions: []Decision{{Value: Value{Param: "temperature", Class: ClassPresent}, Status: Status{Kind: StatusIgnored}, Do: Drop}}}
	for _, body := range []string{`[1]`, `{"temperature":1} x`, `{"temperature":1`, ``} {
		r, err := Apply([]byte(body), EndpointChat, rp)
		if err == nil {
			t.Errorf("%q: no error", body)
		}
		if string(r.Body) != body || r.Changed() {
			t.Errorf("%q: body %q changes %v", body, r.Body, changeStrings(r))
		}
	}
}

func TestApplyMessagesParallelToolUse(t *testing.T) {
	const row = `{"identity":"a","model":"m","params":{"parallel_tool_calls":"ignored","tool_choice":{"auto":"supported","none":"supported"}}}`
	tools := `"tools":[{"name":"f","input_schema":{}}]`
	// only the member goes when parallel_tool_calls lives in tool_choice
	r := planApply(t, row, EndpointMessages, `{"model":"m","messages":[],`+tools+`,"tool_choice":{"type":"auto","disable_parallel_tool_use":true}}`, PlanOptions{})
	if !reflect.DeepEqual(decode(t, r.Body)["tool_choice"], map[string]any{"type": "auto"}) {
		t.Errorf("body %s", r.Body)
	}
	if got := changeStrings(r); !reflect.DeepEqual(got, []string{"parallel_tool_calls"}) {
		t.Errorf("changes %v", got)
	}
	// both fields sent: both go, one change
	r = planApply(t, row, EndpointMessages, `{"model":"m","messages":[],`+tools+`,"parallel_tool_calls":false,"tool_choice":{"type":"auto","disable_parallel_tool_use":true}}`, PlanOptions{})
	if string(r.Body) != `{"model":"m","messages":[],`+tools+`,"tool_choice":{"type":"auto"}}` {
		t.Errorf("body %s", r.Body)
	}
	if got := changeStrings(r); !reflect.DeepEqual(got, []string{"parallel_tool_calls"}) {
		t.Errorf("changes %v", got)
	}
}

func TestApplyMessagesToolChoiceCarryingAForwardedValueStays(t *testing.T) {
	tools := `"tools":[{"name":"f","input_schema":{}}]`
	// tool_choice auto ignored, parallel_tool_calls supported: dropping
	// tool_choice would turn parallel tool use back on. Plan avoids the row
	// then (a refused holder carrying a forwarded member); Apply on its own
	// keeps the object either way.
	for _, row := range []string{
		`{"identity":"a","model":"m","params":{"tool_choice":{"auto":"ignored"},"parallel_tool_calls":"supported"}}`,
		`{"identity":"a","model":"m","params":{"tool_choice":{"auto":"ignored"}}}`, // no rule: forwarded as today
	} {
		body := `{"model":"m","messages":[],` + tools + `,"tool_choice":{"type":"auto","disable_parallel_tool_use":true}}`
		unchanged(t, body, planApply(t, row, EndpointMessages, body, PlanOptions{}))
	}
	// without the member it goes
	r := planApply(t, `{"identity":"a","model":"m","params":{"tool_choice":{"auto":"ignored"},"parallel_tool_calls":"supported"}}`,
		EndpointMessages, `{"model":"m","messages":[],`+tools+`,"tool_choice":{"type":"auto"}}`, PlanOptions{})
	if strings.Contains(string(r.Body), "tool_choice") || !reflect.DeepEqual(changeStrings(r), []string{"tool_choice"}) {
		t.Errorf("%s %v", r.Body, changeStrings(r))
	}
	// parallel_tool_calls dropped too: tool_choice may go with it
	r = planApply(t, `{"identity":"a","model":"m","params":{"tool_choice":{"auto":"ignored"},"parallel_tool_calls":"ignored"}}`,
		EndpointMessages, `{"model":"m","messages":[],`+tools+`,"tool_choice":{"type":"auto","disable_parallel_tool_use":true},"parallel_tool_calls":false}`, PlanOptions{})
	if strings.Contains(string(r.Body), "tool_choice") || strings.Contains(string(r.Body), "parallel_tool_calls") {
		t.Errorf("body %s", r.Body)
	}
	// on chat, tool_choice holds no other value: it goes
	r = planApply(t, `{"identity":"a","model":"m","params":{"tool_choice":{"auto":"ignored"}}}`,
		EndpointChat, `{"model":"m","messages":[],"tools":[{"type":"function","function":{"name":"f"}}],"tool_choice":"auto"}`, PlanOptions{})
	if strings.Contains(string(r.Body), "tool_choice") {
		t.Errorf("chat body %s", r.Body)
	}
}

func TestApplyThinkingMode(t *testing.T) {
	const row = `{"identity":"a","model":"m","params":{"thinking.type":{"enabled":"translate:thinking:adaptive","adaptive":"supported"}}}`
	// enabled + budget -> adaptive; the budget goes, reported as dropped
	r := planApply(t, row, EndpointMessages, `{"model":"m","thinking":{"type":"enabled","budget_tokens":2048},"messages":[]}`, PlanOptions{})
	if string(r.Body) != `{"model":"m","thinking":{"type":"adaptive"},"messages":[]}` {
		t.Errorf("body %s", r.Body)
	}
	if got := changeStrings(r); !reflect.DeepEqual(got, []string{"thinking.type:enabled->adaptive", "thinking.budget_tokens"}) {
		t.Errorf("changes %v", got)
	}
	// other members stay; no budget, nothing more reported
	r = planApply(t, row, EndpointMessages, `{"model":"m","thinking":{"type":"enabled","display":"summarized"},"messages":[]}`, PlanOptions{})
	if !reflect.DeepEqual(decode(t, r.Body)["thinking"], map[string]any{"type": "adaptive", "display": "summarized"}) || len(r.Changes) != 1 {
		t.Errorf("%s %v", r.Body, changeStrings(r))
	}
	// under require_parameters it is an approximation: avoided, not applied
	body := `{"model":"m","thinking":{"type":"enabled","budget_tokens":2048},"messages":[]}`
	unchanged(t, body, planApply(t, row, EndpointMessages, body, PlanOptions{RequireParameters: true}))

	// messages only; one way; never from or to off; never another parameter
	dec := func(param, class, tr string) Decision {
		return Decision{Value: Value{Param: param, Class: class}, Do: Rewrite, Translation: tr}
	}
	for _, c := range []struct {
		ep Endpoint
		d  Decision
	}{
		{EndpointChat, dec("thinking.type", "enabled", "thinking:adaptive")},
		{EndpointResponses, dec("thinking.type", "enabled", "thinking:adaptive")},
		{EndpointMessages, dec("thinking.type", "adaptive", "thinking:enabled")},
		{EndpointMessages, dec("thinking.type", "disabled", "thinking:adaptive")},
		{EndpointMessages, dec("thinking.type", "enabled", "thinking:enabled")},
		{EndpointMessages, dec("reasoning_effort", "enabled", "thinking:adaptive")},
	} {
		body := `{"reasoning_effort":"high","thinking":{"type":"` + c.d.Class + `","budget_tokens":2048}}`
		doc, err := parseDoc([]byte(body))
		if err != nil {
			t.Fatal(err)
		}
		if _, ok := doc.translate(c.ep, c.d, []Decision{c.d}); ok {
			t.Errorf("%s %+v applied", c.ep, c.d)
		}
		out, _ := doc.marshal()
		if string(out) != body {
			t.Errorf("%s %+v: %s", c.ep, c.d, out)
		}
	}
}

// Every translation the catalog lets a rule name, on every endpoint where the
// value is read, either changes the body and is reported, or leaves it as it
// came and is reported skipped. Which ones apply is pinned here: levels;
// thinking off written as another switch; thinking asked for written as
// enable_thinking true; thinking enabled as adaptive on messages;
// stop_sequences as stop on chat. Budget and
// cap respellings are not carried out yet.
func TestApplyEveryCatalogTranslation(t *testing.T) {
	params, _, _ := Catalog()
	applied, skipped := 0, 0
	for name, info := range params {
		for class, trs := range info.Translations {
			for _, tr := range trs {
				for _, ep := range []Endpoint{EndpointChat, EndpointMessages, EndpointResponses} {
					row := `{"identity":"a","model":"m","params":{"` + name + `":{"` + class + `":"translate:` + tr + `"}}}`
					if class == ClassPresent {
						row = `{"identity":"a","model":"m","params":{"` + name + `":"translate:` + tr + `"}}`
					}
					rs, err := ParseRules(bundle(1, "", row))
					if err != nil {
						t.Fatalf("%s: %v", row, err)
					}
					body := string(catalogValueBody(t, name, class))
					p, err := Plan(rs, []byte(body), ep, []RowKey{applyKey}, PlanOptions{})
					var reject *RejectError
					if err != nil && !errors.As(err, &reject) {
						t.Fatalf("Plan %s: %v", body, err)
					}
					var d *Decision
					for i := range p.Rows[0].Decisions {
						if dd := p.Rows[0].Decisions[i]; dd.Param == name && dd.Class == class && dd.Do == Rewrite {
							d = &p.Rows[0].Decisions[i]
						}
					}
					if d == nil {
						continue // the value is not read on this endpoint
					}
					r, err := Apply([]byte(body), ep, p.Rows[0])
					if err != nil {
						t.Fatalf("Apply %s: %v", body, err)
					}
					want := wantApplied(ep, name, class, tr)
					if tr == TranslationLevelPrefix+class {
						// a level to itself: nothing changes, nothing is reported
						if r.Changed() || string(r.Body) != body || len(r.Skipped) != 0 {
							t.Errorf("%s %s=%s to itself: body %s changes %v skipped %v", ep, name, class, r.Body, changeStrings(r), skippedStrings(r))
						}
						continue
					}
					switch {
					case want && (!r.Changed() || string(r.Body) == body):
						t.Errorf("%s %s=%s translate:%s not applied: %s", ep, name, class, tr, r.Body)
					case !want && (r.Changed() || string(r.Body) != body || len(r.Skipped) != 1):
						t.Errorf("%s %s=%s translate:%s: body %s changes %v skipped %v", ep, name, class, tr, r.Body, changeStrings(r), skippedStrings(r))
					}
					if want {
						applied++
						if _, err := Classify(r.Body, ep); err != nil {
							t.Errorf("%s %s=%s: rewritten body does not classify: %v", ep, name, class, err)
						}
					} else {
						skipped++
					}
				}
			}
		}
	}
	if applied < 30 || skipped < 10 {
		t.Errorf("coverage: %d applied, %d skipped", applied, skipped)
	}
}

func wantApplied(ep Endpoint, param, class, tr string) bool {
	switch {
	case strings.HasPrefix(tr, TranslationLevelPrefix):
		return true
	case param == "thinking.budget_tokens" && tr == "thinking_budget":
		return true
	case param == "stop_sequences" && tr == "stop":
		return true // on chat; Plan avoids the row elsewhere
	case strings.HasPrefix(tr, TranslationThinkingModePrefix):
		return ep == EndpointMessages && param == "thinking.type" && class == "enabled" && tr == TranslationThinkingModePrefix+"adaptive"
	case tr == "enable_thinking" && !offClass(class):
		// thinking asked for, written as the row's on switch: a level, a
		// switch true, thinking enabled (not adaptive / between_tools)
		switch param {
		case "reasoning_effort", "reasoning.effort", "output_config.effort", "chat_template_kwargs.reasoning_effort":
			return true
		case "thinking.type":
			return class == "enabled"
		}
		return class == "true"
	case tr == "thinking" || tr == "enable_thinking" || tr == "reasoning_effort" || tr == "chat_template_kwargs":
		return offClass(class)
	}
	return false
}

// catalogValueBody is a request carrying only param at class.
func catalogValueBody(t *testing.T, param, class string) []byte {
	t.Helper()
	var v any = class
	switch class {
	case "true":
		v = true
	case "false":
		v = false
	case ClassPresent:
		v = 1024
		if param == "stop_sequences" {
			v = []string{"x"}
		}
	}
	m := map[string]any{"model": "m"}
	if head, member, nested := strings.Cut(param, "."); nested {
		m[head] = map[string]any{member: v}
	} else {
		m[param] = v
	}
	b, err := json.Marshal(m)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

func TestJSONDocNoDuplicateKeys(t *testing.T) {
	doc, err := parseDoc([]byte(`{"a":1,"c":{"x":1},"b":2}`))
	if err != nil {
		t.Fatal(err)
	}
	doc.del("a")
	doc.set("a", json.RawMessage(`3`))
	doc.del("c.x") // empties c: c goes
	doc.set("c.y", json.RawMessage(`4`))
	doc.set("d", json.RawMessage(`5`))
	out, _ := doc.marshal()
	if string(out) != `{"a":3,"c":{"y":4},"b":2,"d":5}` {
		t.Errorf("each key once, in its first place: %s", out)
	}
}

func TestJSONDocIsOffReadsCurrentContainer(t *testing.T) {
	doc, err := parseDoc([]byte(`{"reasoning_effort":"none","enable_thinking":false,"thinking":{"type":"disabled"}}`))
	if err != nil {
		t.Fatal(err)
	}
	if !doc.isOff("reasoning_effort") || !doc.isOff("enable_thinking") || !doc.isOff("thinking") {
		t.Error("off values not seen")
	}
	// a container changed in place is read as it now is
	doc.set("thinking.type", json.RawMessage(`"enabled"`))
	if doc.isOff("thinking") {
		t.Error("stale container read")
	}
	doc2, _ := parseDoc([]byte(`{"reasoning_effort":"low","enable_thinking":true,"thinking":{"type":"enabled"}}`))
	if doc2.isOff("reasoning_effort") || doc2.isOff("enable_thinking") || doc2.isOff("thinking") {
		t.Error("on values read as off")
	}
}

func TestJSONDocOpenedContainerKeepsText(t *testing.T) {
	doc, err := parseDoc([]byte(`{"chat_template_kwargs":{"enable_thinking":false,"note":"a <b> & c"}}`))
	if err != nil {
		t.Fatal(err)
	}
	doc.del("chat_template_kwargs.enable_thinking")
	out, _ := doc.marshal()
	if string(out) != `{"chat_template_kwargs":{"note":"a <b> & c"}}` {
		t.Errorf("no \\u003c escaping: %s", out)
	}
}

func TestApplyBothEffortSpellingsEitherOrder(t *testing.T) {
	// Values come sorted (reasoning.effort before reasoning_effort): neither
	// spelling may be rewritten alone, whichever the rules translate.
	body := `{"model":"m","reasoning_effort":"medium","reasoning":{"effort":"medium"}}`
	for _, row := range []string{
		`{"identity":"a","model":"m","params":{"reasoning_effort":{"medium":"translate:level:high"},"reasoning.effort":{"medium":"translate:level:high"}}}`,
		`{"identity":"a","model":"m","params":{"reasoning_effort":{"medium":"supported"},"reasoning.effort":{"medium":"translate:level:high"}}}`,
		`{"identity":"a","model":"m","params":{"reasoning_effort":{"medium":"translate:level:high"},"reasoning.effort":{"medium":"supported"}}}`,
	} {
		r := planApply(t, row, EndpointChat, body, PlanOptions{})
		unchanged(t, body, r)
		if len(r.Skipped) == 0 {
			t.Errorf("%s: not reported skipped", row)
		}
	}
}

func TestPlanAdaptiveBudgetSkipOnlyOnMessages(t *testing.T) {
	// On chat Apply does not write adaptive, so the budget stays and must be
	// judged against the row's limits as sent.
	const row = `{"identity":"a","model":"m","params":{"thinking.type":{"enabled":"translate:thinking:adaptive"},
		"thinking.budget_tokens":{"present":"supported","limits":{"max":4000}},"max_tokens":{"limits":{"max":8000}}}}`
	rs := mustParse(t, bundle(1, "", row))
	body := `{"model":"m","messages":[],"thinking":{"type":"enabled","budget_tokens":50000},"max_tokens":60000}`
	p, _ := Plan(rs, []byte(body), EndpointChat, []RowKey{applyKey}, PlanOptions{})
	if p.Rows[0].Servable {
		t.Errorf("chat: a budget over the row's limit must avoid it: %+v", p.Rows[0])
	}
	// on messages the budget goes with adaptive: not judged
	p, _ = Plan(rs, []byte(body), EndpointMessages, []RowKey{applyKey}, PlanOptions{})
	if !p.Rows[0].Servable {
		t.Errorf("messages: the budget goes with adaptive: %+v", p.Rows[0].Decisions)
	}
}

func TestApplyBudgetRemovedWithAdaptiveIsNotSkipped(t *testing.T) {
	const row = `{"identity":"a","model":"m","params":{"thinking.type":{"enabled":"translate:thinking:adaptive"},
		"thinking.budget_tokens":"translate:output_config.effort"}}`
	r := planApply(t, row, EndpointMessages, `{"model":"m","messages":[],"thinking":{"type":"enabled","budget_tokens":2048}}`, PlanOptions{})
	if got := changeStrings(r); !reflect.DeepEqual(got, []string{"thinking.type:enabled->adaptive", "thinking.budget_tokens"}) {
		t.Errorf("changes %v", got)
	}
	if len(r.Skipped) != 0 {
		t.Errorf("a removed budget reported as sent: %v", skippedStrings(r))
	}
}

func TestApplyTargetPresentNotOffLeftAsSent(t *testing.T) {
	// thinking is sent without a type (nothing asks for thinking), so it is
	// not off either: writing over it or removing the source would leave a
	// typeless thinking object.
	body := `{"model":"m","enable_thinking":false,"thinking":{"display":"summarized"}}`
	d := Decision{Value: Value{Param: "enable_thinking", Class: "false"}, Status: Status{Kind: StatusTranslate}, Do: Rewrite, Translation: "thinking"}
	r, err := Apply([]byte(body), EndpointChat, RowPlan{Decisions: []Decision{d}})
	if err != nil {
		t.Fatal(err)
	}
	unchanged(t, body, r)
	if len(r.Skipped) != 1 {
		t.Errorf("skipped %v", skippedStrings(r))
	}
}

func TestApplyThinkingTypeOffToThinkingWritesOff(t *testing.T) {
	// target "thinking" holding the source thinking.type: written off in place
	doc, err := parseDoc([]byte(`{"thinking":{"type":"disabled","budget_tokens":1024}}`))
	if err != nil {
		t.Fatal(err)
	}
	d := Decision{Value: Value{Param: "thinking.type", Class: "disabled"}, Do: Rewrite, Translation: "thinking"}
	to, ok := doc.translate(EndpointChat, d, []Decision{d})
	out, _ := doc.marshal()
	if !ok || to != "thinking:off" || string(out) != `{"thinking":{"type":"disabled"}}` {
		t.Errorf("%v %q %s", ok, to, out)
	}
	if !reflect.DeepEqual(doc.alsoDropped, []string{"thinking.budget_tokens"}) {
		t.Errorf("members taken not reported: %v", doc.alsoDropped)
	}
}

func TestApplyUnchangedBodyKeepsItsBytes(t *testing.T) {
	// a decision that acts but changes nothing (a drop of a field the body
	// lacks): the input is returned, whitespace included
	body := "{ \"model\" : \"m\",\n  \"top_k\": 5 }"
	r, err := Apply([]byte(body), EndpointChat, RowPlan{Decisions: []Decision{{Value: Value{Param: "temperature", Class: ClassPresent}, Status: Status{Kind: StatusIgnored}, Do: Drop}}})
	if err != nil {
		t.Fatal(err)
	}
	unchanged(t, body, r)
}

func TestApplyErrorIsErrNotObject(t *testing.T) {
	rp := RowPlan{Decisions: []Decision{{Value: Value{Param: "temperature", Class: ClassPresent}, Status: Status{Kind: StatusIgnored}, Do: Drop}}}
	for _, body := range []string{`[1]`, `{"a":}`, `{"a":1} x`, ``} {
		_, err := Apply([]byte(body), EndpointChat, rp)
		if !errors.Is(err, ErrNotObject) {
			t.Errorf("%q: %v", body, err)
		}
	}
}

func TestPlanAdaptiveBudgetNotJudgedOnMessages(t *testing.T) {
	// a row that ignores or refuses budgets still serves enabled + budget
	// when enabled becomes adaptive: the budget goes with it
	for _, st := range []string{"ignored", "rejected", ""} {
		row := `{"identity":"a","model":"m","params":{"thinking.type":{"enabled":"translate:thinking:adaptive"},"thinking.budget_tokens":"` + st + `"}}`
		if st == "" { // no budget rule
			row = `{"identity":"a","model":"m","params":{"thinking.type":{"enabled":"translate:thinking:adaptive"}}}`
		}
		rs := mustParse(t, bundle(1, "", row))
		body := `{"model":"m","messages":[],"thinking":{"type":"enabled","budget_tokens":2000}}`
		p, err := Plan(rs, []byte(body), EndpointMessages, []RowKey{applyKey}, PlanOptions{})
		if err != nil || !p.Rows[0].Servable {
			t.Fatalf("%s: %v %+v", st, err, p.Rows[0].Decisions)
		}
		for _, d := range p.Rows[0].Decisions {
			if d.Param == "thinking.budget_tokens" && (d.Do != Forward || d.NoRule) {
				t.Errorf("%s: budget decision %+v, want forward (removed with the switch)", st, d)
			}
		}
		r, err := Apply([]byte(body), EndpointMessages, p.Rows[0])
		if err != nil || string(r.Body) != `{"model":"m","messages":[],"thinking":{"type":"adaptive"}}` {
			t.Errorf("%s: %v %s", st, err, r.Body)
		}
	}
}

func TestPlanThinkingModeAvoidedOffMessages(t *testing.T) {
	const row = `{"identity":"a","model":"m","params":{"thinking.type":{"enabled":"translate:thinking:adaptive"}}}`
	rs := mustParse(t, bundle(1, "", row))
	for _, ep := range []Endpoint{EndpointChat, EndpointResponses} {
		p, _ := Plan(rs, []byte(`{"model":"m","thinking":{"type":"enabled"}}`), ep, []RowKey{applyKey}, PlanOptions{})
		found := false
		for _, d := range p.Rows[0].Decisions {
			if d.Param == "thinking.type" {
				found = true
				if d.Do != Avoid {
					t.Errorf("%s: %s, want avoid", ep, d.Do)
				}
			}
		}
		if found && p.Rows[0].Servable {
			t.Errorf("%s: servable", ep)
		}
	}
}

func TestApplyThinkingOffReportsTheMembersItTakes(t *testing.T) {
	const row = `{"identity":"a","model":"m","params":{"thinking.type":{"disabled":"translate:enable_thinking"},
		"thinking.budget_tokens":"translate:reasoning_effort","thinking.display":{"omitted":"supported"}}}`
	r := planApply(t, row, EndpointChat, `{"model":"m","thinking":{"type":"disabled","budget_tokens":2000,"display":"omitted"}}`, PlanOptions{})
	if string(r.Body) != `{"model":"m","enable_thinking":false}` {
		t.Errorf("body %s", r.Body)
	}
	want := []string{"thinking.type:disabled->enable_thinking:off", "thinking.budget_tokens", "thinking.display"}
	if got := changeStrings(r); !reflect.DeepEqual(got, want) {
		t.Errorf("changes %v", got)
	}
	if len(r.Skipped) != 0 {
		t.Errorf("skipped %v", skippedStrings(r))
	}
}

func TestApplyLevelInAnotherSpellingLeftAsSent(t *testing.T) {
	const row = `{"identity":"a","model":"m","params":{"reasoning_effort":{"medium":"translate:level:high"},"chat_template_kwargs.reasoning_effort":{"medium":"supported"}}}`
	body := `{"model":"m","reasoning_effort":"medium","chat_template_kwargs":{"reasoning_effort":"medium"}}`
	r := planApply(t, row, EndpointChat, body, PlanOptions{})
	unchanged(t, body, r)
	if len(r.Skipped) != 1 {
		t.Errorf("skipped %v", skippedStrings(r))
	}
}

func TestPlanAdaptiveKeepsAvoidForAnUnknownBudget(t *testing.T) {
	// a case variant is class ?: refused on every row, adaptive or not
	const row = `{"identity":"a","model":"m","params":{"thinking.type":{"enabled":"translate:thinking:adaptive"},"thinking.budget_tokens":"supported"}}`
	rs := mustParse(t, bundle(1, "", row))
	for _, body := range []string{
		`{"model":"m","messages":[],"thinking":{"type":"enabled","Budget_Tokens":5000}}`,
		`{"model":"m","messages":[],"thinking":{"type":"enabled","budget_tokens":5000,"BUDGET_TOKENS":9000}}`,
	} {
		p, _ := Plan(rs, []byte(body), EndpointMessages, []RowKey{applyKey}, PlanOptions{})
		if p.Rows[0].Servable {
			t.Errorf("%s: served: %+v", body, p.Rows[0].Decisions)
		}
	}
}

func TestJSONDocKeysNotHTMLEscaped(t *testing.T) {
	doc, err := parseDoc([]byte(`{"a<b>&c":1,"temperature":1}`))
	if err != nil {
		t.Fatal(err)
	}
	doc.del("temperature")
	out, _ := doc.marshal()
	if string(out) != `{"a<b>&c":1}` {
		t.Errorf("%s", out)
	}
}

func TestApplyThinkingOffDoesNotReportNullMembers(t *testing.T) {
	const row = `{"identity":"a","model":"m","params":{"thinking.type":{"disabled":"translate:enable_thinking"}}}`
	r := planApply(t, row, EndpointChat, `{"model":"m","thinking":{"type":"disabled","budget_tokens":null}}`, PlanOptions{})
	if got := changeStrings(r); !reflect.DeepEqual(got, []string{"thinking.type:disabled->enable_thinking:off"}) {
		t.Errorf("changes %v", got)
	}
}

func TestApplyMessagesTopLevelParallelDropReported(t *testing.T) {
	const row = `{"identity":"a","model":"m","params":{"parallel_tool_calls":"ignored"}}`
	r := planApply(t, row, EndpointMessages, `{"model":"m","messages":[],"tools":[{"name":"f","input_schema":{}}],"parallel_tool_calls":false}`, PlanOptions{})
	if strings.Contains(string(r.Body), "parallel_tool_calls") || !reflect.DeepEqual(changeStrings(r), []string{"parallel_tool_calls"}) {
		t.Errorf("%s %v", r.Body, changeStrings(r))
	}
}

func TestApplyDropSkippedWhenAnotherSpellingIsSent(t *testing.T) {
	const row = `{"identity":"a","model":"m","params":{"temperature":"ignored"}}`
	body := `{"model":"m","temperature":1,"Temperature":2}`
	unchanged(t, body, planApply(t, row, EndpointChat, body, PlanOptions{}))
}

// The off translation of chat_template_kwargs.thinking
// must see a thinking.type asking for thinking whatever its JSON spelling
// ("\u0065nabled" is "enabled"), and between_tools asks for thinking too. Plan
// finds the row servable in every case; Apply keeps the body as sent and
// reports the translation skipped.
func TestApplyOffContradictedByThinkingTypeAnySpelling(t *testing.T) {
	const row = `{"identity":"a","model":"m","params":{
		"chat_template_kwargs.thinking":{"false":"translate:reasoning_effort"},
		"thinking.type":{"enabled":"supported","adaptive":"supported","between_tools":"supported"}}}`
	for _, typ := range []string{
		`"enabled"`, `"\u0065nabled"`, `"adaptive"`, `"\u0061daptive"`,
		`"between_tools"`, `"between\u005ftools"`,
	} {
		body := `{"model":"m","chat_template_kwargs":{"thinking":false},"thinking":{"type":` + typ + `}}`
		rs := mustParse(t, bundle(1, "", row))
		p, err := Plan(rs, []byte(body), EndpointChat, []RowKey{applyKey}, PlanOptions{})
		if err != nil || !p.Rows[0].Servable {
			t.Fatalf("%s: Plan err %v servable %v", typ, err, p.Rows[0].Servable)
		}
		r, err := Apply([]byte(body), EndpointChat, p.Rows[0])
		if err != nil {
			t.Fatalf("%s: Apply: %v", typ, err)
		}
		unchanged(t, body, r)
		if got := skippedStrings(r); !reflect.DeepEqual(got, []string{"chat_template_kwargs.thinking:false"}) {
			t.Errorf("%s: skipped %v", typ, got)
		}
	}
}

// A target already off counts whatever its JSON spelling: "\u006eone" is
// "none", so the source is removed as for "none".
func TestApplyTargetAlreadyOffAnySpelling(t *testing.T) {
	const row = `{"identity":"a","model":"m","params":{
		"chat_template_kwargs.thinking":{"false":"translate:reasoning_effort"},
		"reasoning_effort":{"none":"supported"}}}`
	for _, none := range []string{`"none"`, `"\u006eone"`} {
		body := `{"model":"m","chat_template_kwargs":{"thinking":false},"reasoning_effort":` + none + `}`
		r := planApply(t, row, EndpointChat, body, PlanOptions{})
		want := `{"model":"m","reasoning_effort":` + none + `}`
		if string(r.Body) != want {
			t.Errorf("%s: body %s, want %s", none, r.Body, want)
		}
		if got := changeStrings(r); !reflect.DeepEqual(got, []string{"chat_template_kwargs.thinking:false->reasoning_effort:off"}) {
			t.Errorf("%s: changes %v", none, got)
		}
	}
}

// Every off source and target: a thinking.type asking for thinking (here
// between_tools) beside it keeps the body as sent.
func TestApplyOffSkippedBesideBetweenToolsEverySourceAndTarget(t *testing.T) {
	sources := map[string]string{
		"enable_thinking":                      `"enable_thinking":false`,
		"chat_template_kwargs.enable_thinking": `"chat_template_kwargs":{"enable_thinking":false}`,
		"chat_template_kwargs.thinking":        `"chat_template_kwargs":{"thinking":false}`,
		"reasoning_effort":                     `"reasoning_effort":"none"`,
	}
	classes := map[string]string{"reasoning_effort": "none"}
	for src, field := range sources {
		class := "false"
		if c, ok := classes[src]; ok {
			class = c
		}
		for _, target := range []string{"reasoning_effort", "enable_thinking", "chat_template_kwargs"} {
			if target == src || strings.HasPrefix(src, target+".") {
				continue
			}
			row := `{"identity":"a","model":"m","params":{"` + src + `":{"` + class + `":"translate:` + target + `"},"thinking.type":{"between_tools":"supported"}}}`
			body := `{"model":"m",` + field + `,"thinking":{"type":"between_tools"}}`
			rs := mustParse(t, bundle(1, "", row))
			p, err := Plan(rs, []byte(body), EndpointChat, []RowKey{applyKey}, PlanOptions{})
			if err != nil || !p.Rows[0].Servable {
				t.Fatalf("%s -> %s: Plan err %v servable %v", src, target, err, p.Rows[0].Servable)
			}
			r, err := Apply([]byte(body), EndpointChat, p.Rows[0])
			if err != nil {
				t.Fatalf("%s -> %s: Apply: %v", src, target, err)
			}
			unchanged(t, body, r)
			if got := skippedStrings(r); !reflect.DeepEqual(got, []string{src + ":" + class}) {
				t.Errorf("%s -> %s: skipped %v", src, target, got)
			}
		}
	}
}

// A thinking target already off: thinking.type "disabled", in any JSON
// spelling, takes the source away (isOff decodes the value). A case variant
// {"TYPE":"disabled"} is not an off an upstream reading exact keys sees:
// Plan classes it ?, so asksForThinking keeps the off from being written and
// the source stays.
func TestApplyThinkingOffTargetReadsExactKey(t *testing.T) {
	for _, off := range []string{`"disabled"`, `"\u0064isabled"`} {
		const row = `{"identity":"a","model":"m","params":{"enable_thinking":{"false":"translate:thinking"}}}`
		body := `{"model":"m","enable_thinking":false,"thinking":{"type":` + off + `}}`
		r := planApply(t, row, EndpointChat, body, PlanOptions{})
		if want := `{"model":"m","thinking":{"type":` + off + `}}`; string(r.Body) != want {
			t.Errorf("%s: body %s, want %s", off, r.Body, want)
		}
		if got := changeStrings(r); !reflect.DeepEqual(got, []string{"enable_thinking:false->thinking:off"}) {
			t.Errorf("%s: changes %v", off, got)
		}
	}
	const row = `{"identity":"a","model":"m","params":{"enable_thinking":{"false":"translate:thinking"}}}`
	body := `{"model":"m","enable_thinking":false,"thinking":{"TYPE":"disabled"}}`
	r := planApply(t, row, EndpointChat, body, PlanOptions{})
	unchanged(t, body, r)
	if got := skippedStrings(r); !reflect.DeepEqual(got, []string{"enable_thinking:false"}) {
		t.Errorf("skipped %v", got)
	}
}

// A thinking value Plan cannot read (class ?: a case variant of "thinking"
// or "type", an unknown or non-string type) may read as on upstream (Go
// structs match keys case-insensitively): an off is not written beside it,
// even on a row Plan avoids for it (rewrite runs there too). A plainly
// disabled one is no contradiction, and a budget alone does not ask for
// thinking.
func TestApplyOffSkippedBesideUnreadableThinking(t *testing.T) {
	const row = `{"identity":"a","model":"m","params":{"chat_template_kwargs.thinking":{"false":"translate:reasoning_effort"}}}`
	for _, th := range []string{
		`"thinking":{"Type":"enabled"}`,
		`"Thinking":{"type":"enabled"}`,
		`"thinking":{"type":"enabled "}`,
		`"thinking":{"type":"disabled","Type":"enabled"}`,
		`"thinking":{"type":"disabled"},"THINKING":{"type":"enabled"}`,
		`"thinking":{"type":true}`,
		`"thinking":true`,
	} {
		body := `{"model":"m","chat_template_kwargs":{"thinking":false},` + th + `}`
		r := planApply(t, row, EndpointChat, body, PlanOptions{})
		unchanged(t, body, r)
		if got := skippedStrings(r); !reflect.DeepEqual(got, []string{"chat_template_kwargs.thinking:false"}) {
			t.Errorf("%s: skipped %v", th, got)
		}
	}
	for _, th := range []string{
		`"thinking":{"type":"disabled"}`,
		`"thinking":{"type":"disabled","Type":null}`,
		`"thinking":{"type":"disabled","budget_tokens":1}`,
		`"thinking":{"type":"disabled","display":"omitted"}`,
		`"thinking":{"budget_tokens":1024}`,
		`"thinking":null`,
	} {
		body := `{"model":"m","chat_template_kwargs":{"thinking":false},` + th + `}`
		r := planApply(t, row, EndpointChat, body, PlanOptions{})
		if got := changeStrings(r); !reflect.DeepEqual(got, []string{"chat_template_kwargs.thinking:false->reasoning_effort:off"}) {
			t.Errorf("%s: changes %v (body %s)", th, got, r.Body)
		}
	}
}

// Every spelling Plan cannot read, on any thinking field or its container,
// and a case variant of the translated field itself, keeps the off from
// being written: Apply decides from Plan's classes, not by reading the body
// again. Plan avoids the row for each; rewrite still runs Apply there.
func TestApplyOffSkippedBesideAnyUnreadableThinkingField(t *testing.T) {
	cases := []struct{ row, body, skipped string }{
		{`"chat_template_kwargs.thinking":{"false":"translate:reasoning_effort"}`, `"chat_template_kwargs":{"thinking":false},"Enable_Thinking":true`, "chat_template_kwargs.thinking:false"},
		{`"chat_template_kwargs.thinking":{"false":"translate:reasoning_effort"}`, `"chat_template_kwargs":{"thinking":false,"Enable_Thinking":true}`, "chat_template_kwargs.thinking:false"},
		{`"chat_template_kwargs.thinking":{"false":"translate:reasoning_effort"}`, `"chat_template_kwargs":{"thinking":false},"Reasoning_Effort":"high"`, "chat_template_kwargs.thinking:false"},
		{`"chat_template_kwargs.thinking":{"false":"translate:reasoning_effort"}`, `"chat_template_kwargs":{"thinking":false},"reasoning":{"Effort":"high"}`, "chat_template_kwargs.thinking:false"},
		{`"chat_template_kwargs.thinking":{"false":"translate:reasoning_effort"}`, `"chat_template_kwargs":{"thinking":false},"Reasoning":{"effort":"high"}`, "chat_template_kwargs.thinking:false"},
		{`"chat_template_kwargs.thinking":{"false":"translate:reasoning_effort"}`, `"chat_template_kwargs":{"thinking":false},"Output_Config":{"effort":"high"}`, "chat_template_kwargs.thinking:false"},
		{`"chat_template_kwargs.thinking":{"false":"translate:reasoning_effort"}`, `"chat_template_kwargs":{"thinking":false},"Chat_Template_Kwargs":{"enable_thinking":true}`, "chat_template_kwargs.thinking:false"},
		{`"chat_template_kwargs.thinking":{"false":"translate:reasoning_effort"}`, `"chat_template_kwargs":{"thinking":false},"enable_thinking":"true"`, "chat_template_kwargs.thinking:false"},
		{`"chat_template_kwargs.thinking":{"false":"translate:reasoning_effort"}`, `"chat_template_kwargs":{"thinking":false},"enable_thinking":1`, "chat_template_kwargs.thinking:false"},
		{`"chat_template_kwargs.thinking":{"false":"translate:reasoning_effort"}`, `"chat_template_kwargs":{"thinking":false,"enable_thinking":"yes"}`, "chat_template_kwargs.thinking:false"},
		{`"chat_template_kwargs.thinking":{"false":"translate:reasoning_effort"}`, `"chat_template_kwargs":{"thinking":false,"Thinking":true}`, "chat_template_kwargs.thinking:false"},
		{`"enable_thinking":{"false":"translate:reasoning_effort"}`, `"enable_thinking":false,"Enable_Thinking":true`, "enable_thinking:false"},
		{`"reasoning_effort":{"none":"translate:enable_thinking"}`, `"reasoning_effort":"none","Reasoning_Effort":"high"`, "reasoning_effort:none"},
		// the translated value is thinking.type itself
		{`"thinking.type":{"disabled":"translate:reasoning_effort"}`, `"thinking":{"type":"disabled"},"Thinking":{"type":"enabled"}`, "thinking.type:disabled"},
		{`"thinking.type":{"disabled":"translate:enable_thinking"}`, `"thinking":{"type":"disabled"},"Thinking":{"type":"enabled"}`, "thinking.type:disabled"},
		{`"thinking.type":{"disabled":"translate:reasoning_effort"}`, `"thinking":{"type":"disabled","TYPE":"enabled"}`, "thinking.type:disabled"},
	}
	for _, c := range cases {
		row := `{"identity":"a","model":"m","params":{` + c.row + `}}`
		body := `{"model":"m",` + c.body + `}`
		r := planApply(t, row, EndpointChat, body, PlanOptions{})
		unchanged(t, body, r)
		if got := skippedStrings(r); !reflect.DeepEqual(got, []string{c.skipped}) {
			t.Errorf("%s: skipped %v", c.body, got)
		}
	}
}

// A value Plan could not read anywhere in the request (a case variant, a value
// of the wrong JSON type) stops every drop and every rewrite, not only the ones
// on the same parameter: a relay that matches names without case may read the
// body differently from Plan, so what Apply reports would not be what the
// upstream sees. The body keeps its bytes, nothing is reported as changed and
// the rewrites are listed as skipped.
func TestApplyTouchesNothingBesideAValuePlanCannotRead(t *testing.T) {
	for _, tc := range []struct {
		name, body string
		skipped    []string
	}{
		{"a drop beside a variant of another parameter",
			`{"model":"m","messages":[],"temperature":0.3,"Top_K":5}`, nil},
		{"a level rewrite beside a variant of another parameter",
			`{"model":"m","messages":[],"reasoning_effort":"medium","Temperature":0.3}`, []string{"reasoning_effort:medium"}},
		{"a drop and a rewrite beside a value of the wrong type",
			`{"model":"m","messages":[],"temperature":0.3,"reasoning_effort":"medium","enable_thinking":"yes"}`, []string{"reasoning_effort:medium"}},
		{"a drop beside a variant of the container a rewrite would write",
			`{"model":"m","messages":[],"temperature":0.3,"Chat_Template_Kwargs":{"thinking":false}}`, nil},
	} {
		r := planApply(t, applyRow, EndpointChat, tc.body, PlanOptions{})
		if string(r.Body) != tc.body || r.Changed() {
			t.Errorf("%s: body %s, changes %v", tc.name, r.Body, changeStrings(r))
		}
		if got := skippedStrings(r); !reflect.DeepEqual(got, tc.skipped) {
			t.Errorf("%s: skipped %v, want %v", tc.name, got, tc.skipped)
		}
	}
	// without the unreadable value the same requests are changed
	r := planApply(t, applyRow, EndpointChat, `{"model":"m","messages":[],"temperature":0.3,"reasoning_effort":"medium"}`, PlanOptions{})
	if got := changeStrings(r); len(got) != 2 {
		t.Errorf("control: changes %v", got)
	}
}

// A row whose upstream has only an on / off switch: a level, or thinking
// enabled, is written as enable_thinking true and reported; on only ever
// becomes on.
func TestApplyThinkingOnAsEnableThinking(t *testing.T) {
	const row = `{"identity":"a","model":"m","params":{` +
		`"reasoning_effort":{"low":"translate:enable_thinking","high":"translate:enable_thinking","none":"translate:enable_thinking"},` +
		`"thinking.type":{"enabled":"translate:enable_thinking","adaptive":"translate:enable_thinking","disabled":"translate:enable_thinking"},` +
		`"enable_thinking":{"false":"supported","true":"supported"}}}`
	cases := []struct {
		name, body, want string
		changes          []string
		skipped          int
	}{
		{"level", `{"model":"m","messages":[],"reasoning_effort":"high"}`,
			`{"model":"m","messages":[],"enable_thinking":true}`, []string{"reasoning_effort:high->enable_thinking:on"}, 0},
		{"enabled with a budget: the object goes as it came", `{"model":"m","messages":[],"thinking":{"type":"enabled","budget_tokens":2000}}`,
			``, nil, 1},
		{"enabled with display omitted: the object goes as it came", `{"model":"m","messages":[],"thinking":{"type":"enabled","display":"omitted"}}`,
			``, nil, 1},
		{"enabled with a null member", `{"model":"m","messages":[],"thinking":{"type":"enabled","budget_tokens":null}}`,
			`{"model":"m","messages":[],"enable_thinking":true}`, []string{"thinking.type:enabled->enable_thinking:on"}, 0},
		{"target sent null", `{"model":"m","messages":[],"enable_thinking":null,"reasoning_effort":"high"}`,
			`{"model":"m","messages":[],"enable_thinking":true}`, []string{"reasoning_effort:high->enable_thinking:on"}, 0},
		{"target true beside enabled: no typeless object left", `{"model":"m","messages":[],"enable_thinking":true,"thinking":{"type":"enabled"}}`,
			`{"model":"m","messages":[],"enable_thinking":true}`, []string{"thinking.type:enabled->enable_thinking:on"}, 0},
		{"target already true: the source is just removed", `{"model":"m","messages":[],"reasoning_effort":"low","enable_thinking":true}`,
			`{"model":"m","messages":[],"enable_thinking":true}`, []string{"reasoning_effort:low->enable_thinking:on"}, 0},
		{"target sent false: the caller's conflict stays theirs", `{"model":"m","messages":[],"reasoning_effort":"low","enable_thinking":false}`,
			``, nil, 1},
		{"another value turns thinking off: off wins", `{"model":"m","messages":[],"reasoning_effort":"high","thinking":{"type":"disabled"}}`,
			`{"model":"m","messages":[],"enable_thinking":false}`, []string{"reasoning_effort", "thinking.type:disabled->enable_thinking:off"}, 0},
		{"adaptive is a mode of its own, not a bare on", `{"model":"m","messages":[],"thinking":{"type":"adaptive"}}`,
			``, nil, 1},
		{"a level and enabled together: both on, one switch", `{"model":"m","messages":[],"reasoning_effort":"high","thinking":{"type":"enabled"}}`,
			`{"model":"m","messages":[],"enable_thinking":true}`, []string{"reasoning_effort:high->enable_thinking:on", "thinking.type:enabled->enable_thinking:on"}, 0},
	}
	for _, c := range cases {
		r := planApply(t, row, EndpointChat, c.body, PlanOptions{})
		want := c.want
		if want == "" {
			want = c.body
		}
		got := changeStrings(r)
		sort.Strings(got)
		wantCh := append([]string(nil), c.changes...)
		sort.Strings(wantCh)
		if string(r.Body) != want || !reflect.DeepEqual(got, wantCh) || len(r.Skipped) != c.skipped {
			t.Errorf("%s: body %s changes %v skipped %v", c.name, r.Body, changeStrings(r), skippedStrings(r))
		}
	}
}

// thinking.budget_tokens on a row that reads enable_thinking and
// thinking_budget: the budget goes with the switch, or neither moves.
func TestApplyBudgetAsThinkingBudget(t *testing.T) {
	const on = `"thinking.type":{"enabled":"translate:enable_thinking","disabled":"translate:enable_thinking"},`
	const native = `"thinking.type":{"enabled":"supported","disabled":"translate:enable_thinking"},`
	const budget = `"thinking.budget_tokens":"translate:thinking_budget","thinking_budget":"supported",` +
		`"enable_thinking":{"false":"supported","true":"supported"},"reasoning_effort":{"none":"translate:enable_thinking"}`
	const moved, switched = "thinking.budget_tokens:present->thinking_budget", "thinking.type:enabled->enable_thinking:on"
	cases := []struct {
		name, rules, body, want string
		changes                 []string
		skipped                 int
	}{
		{"both move", on, `{"model":"m","thinking":{"type":"enabled","budget_tokens":2000}}`,
			`{"model":"m","thinking_budget":2000,"enable_thinking":true}`, []string{moved, switched}, 0},
		{"member order does not matter", on, `{"model":"m","thinking":{"budget_tokens":2000,"type":"enabled"}}`,
			`{"model":"m","thinking_budget":2000,"enable_thinking":true}`, []string{moved, switched}, 0},
		{"the switch already sent", on, `{"model":"m","enable_thinking":true,"thinking":{"type":"enabled","budget_tokens":2000}}`,
			`{"model":"m","enable_thinking":true,"thinking_budget":2000}`, []string{moved, switched}, 0},
		{"the same budget already sent", on, `{"model":"m","thinking_budget":2000,"thinking":{"type":"enabled","budget_tokens":2000}}`,
			`{"model":"m","thinking_budget":2000,"enable_thinking":true}`, []string{moved, switched}, 0},
		{"another budget sent: neither moves", on, `{"model":"m","thinking_budget":9,"thinking":{"type":"enabled","budget_tokens":2000}}`,
			``, nil, 2},
		{"enable_thinking false: neither moves", on, `{"model":"m","enable_thinking":false,"thinking":{"type":"enabled","budget_tokens":2000}}`,
			``, nil, 2},
		{"a display mode keeps the object: neither moves", on, `{"model":"m","thinking":{"type":"enabled","budget_tokens":2000,"display":"omitted"}}`,
			``, nil, 2},
		{"adaptive is not a plain on: neither moves", on, `{"model":"m","thinking":{"type":"adaptive","budget_tokens":2000}}`,
			``, nil, 1},
		{"thinking off: the budget goes with the object", on, `{"model":"m","thinking":{"type":"disabled","budget_tokens":2000}}`,
			`{"model":"m","enable_thinking":false}`, []string{"thinking.type:disabled->enable_thinking:off", "thinking.budget_tokens"}, 0},
		{"a dropped member goes first", on + `"thinking.display":{"summarized":"ignored"},`, `{"model":"m","thinking":{"type":"enabled","budget_tokens":2000,"display":"summarized"}}`,
			`{"model":"m","thinking_budget":2000,"enable_thinking":true}`, []string{"thinking.display", moved, switched}, 0},
		{"so does another dropped member", on + `"thinking.clear_thinking":"ignored",`, `{"model":"m","thinking":{"type":"enabled","budget_tokens":2000,"clear_thinking":false}}`,
			`{"model":"m","thinking_budget":2000,"enable_thinking":true}`, []string{"thinking.clear_thinking", moved, switched}, 0},
		{"null members left alone go with the budget", on, `{"model":"m","thinking":{"type":null,"budget_tokens":2000}}`,
			`{"model":"m","thinking_budget":2000}`, []string{moved}, 0},
		{"a budget without a type", on, `{"model":"m","thinking":{"budget_tokens":2000}}`,
			`{"model":"m","thinking_budget":2000}`, []string{moved}, 0},
		{"a row that takes enabled as sent: only the budget moves", native, `{"model":"m","thinking":{"type":"enabled","budget_tokens":2000}}`,
			`{"model":"m","thinking":{"type":"enabled"},"thinking_budget":2000}`, []string{moved}, 0},
		{"off in another spelling: the budget stays", on, `{"model":"m","reasoning_effort":"none","thinking":{"budget_tokens":2000}}`,
			`{"model":"m","thinking":{"budget_tokens":2000},"enable_thinking":false}`, []string{"reasoning_effort:none->enable_thinking:off"}, 1},
		{"a budget Plan cannot read: nothing moves", on, `{"model":"m","thinking":{"type":"enabled","budget_tokens":"2000"}}`,
			``, nil, 1},
	}
	for _, c := range cases {
		r := planApply(t, `{"identity":"a","model":"m","params":{`+c.rules+budget+`}}`, EndpointChat, c.body, PlanOptions{})
		want := c.want
		if want == "" {
			want = c.body
		}
		if string(r.Body) != want || !reflect.DeepEqual(changeStrings(r), c.changes) || len(r.Skipped) != c.skipped {
			t.Errorf("%s: body %s changes %v skipped %v", c.name, r.Body, changeStrings(r), skippedStrings(r))
		}
	}
}

// A budget outside the limits the row's rules give stays as sent, and the
// switch with it: upstream refuses the number as thinking_budget.
func TestApplyBudgetOutsideItsLimits(t *testing.T) {
	const row = `{"identity":"a","model":"m","params":{"thinking.type":{"enabled":"translate:enable_thinking"},` +
		`"thinking.budget_tokens":{"present":"translate:thinking_budget","limits":{"min":1,"max":81920}}}}`
	for budget, moves := range map[string]bool{"0": false, "1": true, "81920": true, "81921": false} {
		body := `{"model":"m","thinking":{"type":"enabled","budget_tokens":` + budget + `}}`
		want := body
		if moves {
			want = `{"model":"m","thinking_budget":` + budget + `,"enable_thinking":true}`
		}
		if r := planApply(t, row, EndpointChat, body, PlanOptions{}); string(r.Body) != want {
			t.Errorf("budget %s: body %s", budget, r.Body)
		}
	}
}

// Another value's avoid does not hold the budget back; its own and the output
// cap's do, whether or not the request sends a cap.
func TestApplyBudgetBesideAvoidedValues(t *testing.T) {
	const row = `{"identity":"a","model":"m","params":{"thinking.type":{"enabled":"translate:enable_thinking"},"stop":"rejected",` +
		`"max_tokens":{"limits":{"max":32768}},"thinking.budget_tokens":"translate:thinking_budget"}}`
	for body, want := range map[string]string{
		`{"model":"m","stop":["x"],"thinking":{"type":"enabled","budget_tokens":2000}}`:                    `{"model":"m","stop":["x"],"thinking_budget":2000,"enable_thinking":true}`,
		`{"model":"m","thinking":{"type":"enabled","budget_tokens":32000}}`:                                ``,
		`{"model":"m","max_tokens":100000,"thinking":{"type":"enabled","budget_tokens":32000}}`:            ``,
		`{"model":"m","max_completion_tokens":100000,"thinking":{"type":"enabled","budget_tokens":50000}}`: ``,
		`{"model":"m","max_tokens":100000,"thinking":{"type":"enabled","budget_tokens":2000}}`:             `{"model":"m","max_tokens":100000,"thinking_budget":2000,"enable_thinking":true}`,
	} {
		if want == "" {
			want = body
		}
		if r := planApply(t, row, EndpointChat, body, PlanOptions{}); string(r.Body) != want {
			t.Errorf("%s: body %s", body, r.Body)
		}
	}
}

// Changes: dropped thinking.* members first, the rest in the plan's order.
func TestApplyChangesOrder(t *testing.T) {
	const row = `{"identity":"a","model":"m","params":{"temperature":"ignored","reasoning_effort":{"low":"translate:level:high"},"thinking.type":{"adaptive":"supported"},"thinking.display":{"updates":"ignored"}}}`
	body := `{"model":"m","reasoning_effort":"low","temperature":0.5,"thinking":{"type":"adaptive","display":"updates"}}`
	p, err := Plan(mustParse(t, bundle(1, "", row)), []byte(body), EndpointChat, []RowKey{applyKey}, PlanOptions{})
	if err != nil {
		t.Fatal(err)
	}
	want := []string{"thinking.display"}
	for _, d := range p.Rows[0].Decisions {
		if (d.Do == Drop || d.Do == Rewrite) && d.Param != "thinking.display" {
			want = append(want, d.Param)
		}
	}
	r := planApply(t, row, EndpointChat, body, PlanOptions{})
	var got []string
	for _, c := range r.Changes {
		got = append(got, c.Param)
	}
	if len(got) != 3 || !reflect.DeepEqual(got, want) {
		t.Errorf("order %v, want %v", got, want)
	}
}

// Plan judges the off on the body Apply writes it in: without the members the
// row's rules drop.
func TestPlanOffWinsBesideADroppedMember(t *testing.T) {
	const row = `{"identity":"a","model":"m","params":{"reasoning_effort":{"none":"translate:thinking"},"output_config.effort":{"high":"ignored"},"thinking.display":{"updates":"ignored"}}}`
	body := []byte(`{"model":"m","reasoning_effort":"none","output_config":{"effort":"high"},"thinking":{"display":"updates"}}`)
	p, err := Plan(mustParse(t, bundle(1, "", row)), body, EndpointChat, []RowKey{applyKey}, PlanOptions{})
	if err != nil || !p.Rows[0].Servable {
		t.Fatalf("err %v plan %+v", err, p.Rows)
	}
	r, err := Apply(body, EndpointChat, p.Rows[0])
	if err != nil || string(r.Body) != `{"model":"m","thinking":{"type":"disabled"}}` {
		t.Errorf("err %v body %s", err, r.Body)
	}
}

// A dropped member of the thinking object goes before an off written there,
// which would otherwise stay as sent beside it.
func TestApplyDroppedMemberBeforeAnOffInItsObject(t *testing.T) {
	const row = `{"identity":"a","model":"m","params":{"reasoning_effort":{"none":"translate:thinking"},"thinking.display":{"updates":"ignored"}}}`
	r := planApply(t, row, EndpointChat, `{"model":"m","reasoning_effort":"none","thinking":{"display":"updates"}}`, PlanOptions{})
	if string(r.Body) != `{"model":"m","thinking":{"type":"disabled"}}` || len(r.Skipped) != 0 {
		t.Errorf("body %s skipped %v", r.Body, skippedStrings(r))
	}
}

// Every combination of what a budget travels with, over every kind of row:
// the budget and its switch move together or stay together, and a budget is
// only moved where the row can take it.
func TestApplyBudgetMatrix(t *testing.T) {
	opt := func(vals ...string) []string { return append([]string{""}, vals...) }
	types := opt(`"type":"enabled"`, `"type":"disabled"`, `"type":"adaptive"`, `"type":"ENABLED"`, `"type":null`)
	budgets := []string{"0", "1", "2000", "32000", "50000", "81920", "81921"}
	members := opt(`"display":"updates"`, `"display":null`, `"foo":1`)
	caps := opt(`"max_tokens":1000`, `"max_tokens":32768`, `"max_tokens":100000`, `"max_completion_tokens":100000`)
	others := opt(`"enable_thinking":true`, `"enable_thinking":false`, `"enable_thinking":null`, `"reasoning_effort":"none"`,
		`"reasoning_effort":"high"`, `"thinking_budget":2000`, `"thinking_budget":9`, `"thinking_budget":null`, `"stop":["x"]`)
	typeRules := []string{`{"enabled":"translate:enable_thinking","disabled":"translate:enable_thinking"}`, `{"enabled":"supported","disabled":"supported"}`, `{"enabled":"rejected"}`}
	moved := 0
	for _, typeRule := range typeRules {
		for _, display := range []string{"", `"thinking.display":{"updates":"ignored"},`} {
			for _, capRule := range []string{"", `"max_tokens":{"limits":{"max":32768}},`} {
				rs := mustParse(t, bundle(1, "", `{"identity":"a","model":"m","params":{"thinking.type":`+typeRule+`,`+display+capRule+
					`"stop":"rejected","reasoning_effort":{"none":"translate:enable_thinking","high":"supported"},"thinking_budget":"supported",`+
					`"enable_thinking":{"true":"supported","false":"supported"},`+
					`"thinking.budget_tokens":{"present":"translate:thinking_budget","limits":{"min":1,"max":81920}}}}`))
				for _, typ := range types {
					for _, b := range budgets {
						for _, m := range members {
							for _, c := range caps {
								for _, o := range others {
									for _, strict := range []bool{false, true} {
										in := []string{`"budget_tokens":` + b}
										for _, x := range []string{typ, m} {
											if x != "" {
												in = append(in, x)
											}
										}
										fields := []string{`"model":"m"`, `"thinking":{` + strings.Join(in, ",") + `}`}
										for _, x := range []string{c, o} {
											if x != "" {
												fields = append(fields, x)
											}
										}
										body := "{" + strings.Join(fields, ",") + "}"
										if checkBudgetMove(t, rs, body, b, typeRule, capRule != "", strict) {
											moved++
										}
										if t.Failed() {
											return
										}
									}
								}
							}
						}
					}
				}
			}
		}
	}
	if moved < 1000 {
		t.Errorf("only %d bodies moved a budget", moved)
	}
}

// checkBudgetMove applies the row's plan to body and reports whether the
// budget moved. A refused plan is carried out too (a pinned request is).
func checkBudgetMove(t *testing.T, rs *Ruleset, body, budget, typeRule string, capped, strict bool) bool {
	t.Helper()
	p, _ := Plan(rs, []byte(body), EndpointChat, []RowKey{applyKey}, PlanOptions{RequireParameters: strict})
	r, err := Apply([]byte(body), EndpointChat, p.Rows[0])
	if err != nil {
		t.Fatal(err)
	}
	type req struct {
		Thinking map[string]any `json:"thinking"`
		Budget   *float64       `json:"thinking_budget"`
		Enable   *bool          `json:"enable_thinking"`
		Effort   string         `json:"reasoning_effort"`
		Cap      *float64       `json:"max_tokens"`
		Cap2     *float64       `json:"max_completion_tokens"`
	}
	var in, out req
	if json.Unmarshal([]byte(body), &in) != nil || json.Unmarshal(r.Body, &out) != nil {
		t.Fatalf("%s -> %s", body, r.Body)
	}
	n := in.Thinking["budget_tokens"].(float64)
	fail := func(why string) { t.Errorf("%s: %s (strict %v, rule %s)\n-> %s", why, body, strict, typeRule, r.Body) }
	_, stays := out.Thinking["budget_tokens"]
	did := false
	for _, c := range r.Changes {
		did = did || c.Param == "thinking.budget_tokens" && c.To == "thinking_budget"
	}
	off := in.Thinking["type"] == "disabled" || in.Enable != nil && !*in.Enable || in.Effort == "none"
	if !did {
		reported := false
		for _, c := range r.Changes {
			reported = reported || c.Param == "thinking.budget_tokens"
		}
		switch {
		case !stays && !(off && reported):
			fail("the budget is gone and nobody said so")
		case stays && (out.Thinking["budget_tokens"] != n || out.Thinking["type"] != in.Thinking["type"]):
			fail("the budget stayed, its switch did not")
		case !reflect.DeepEqual(in.Budget, out.Budget):
			fail("thinking_budget changed")
		}
		return false
	}
	needsSwitch := in.Thinking["type"] == "enabled" && strings.Contains(typeRule, `"enabled":"translate`)
	switch {
	case stays || out.Budget == nil || *out.Budget != n:
		fail("moved, but not as one number under the new name")
	case n < 1 || n > 81920:
		fail("moved outside the row's limits")
	case capped && n > 32768-AnswerRoom && (in.Cap == nil && in.Cap2 == nil || in.Cap != nil && *in.Cap > 32768 || in.Cap2 != nil && *in.Cap2 > 32768):
		// a cap of the request's own, within the row's, is the caller's choice (AnswerRoom)
		fail("moved with no room below the row's cap")
	case off:
		fail("moved beside an off")
	case in.Budget != nil && *in.Budget != n:
		fail("moved over another budget")
	case in.Thinking["type"] != nil && in.Thinking["type"] != "enabled" || strings.Contains(typeRule, "rejected") && in.Thinking["type"] != nil:
		fail("moved beside a type the row does not take")
	case needsSwitch && (out.Enable == nil || !*out.Enable || out.Thinking != nil):
		fail("moved without its switch")
	case !needsSwitch && in.Thinking["type"] != out.Thinking["type"]:
		fail("the switch the row takes changed")
	}
	return true
}

// The budget leaves the thinking object before the switch takes it away,
// whatever order the plan lists them in.
func TestApplyBudgetBeforeItsSwitch(t *testing.T) {
	body := []byte(`{"model":"m","thinking":{"type":"enabled","budget_tokens":2000}}`)
	rs := mustParse(t, bundle(1, "", `{"identity":"a","model":"m","params":{"thinking.type":{"enabled":"translate:enable_thinking"},"thinking.budget_tokens":"translate:thinking_budget"}}`))
	p, err := Plan(rs, body, EndpointChat, []RowKey{applyKey}, PlanOptions{})
	if err != nil {
		t.Fatal(err)
	}
	rp := p.Rows[0]
	for range 2 {
		r, err := Apply(body, EndpointChat, rp)
		if err != nil || string(r.Body) != `{"model":"m","thinking_budget":2000,"enable_thinking":true}` {
			t.Errorf("%v: body %s err %v", rp.Decisions, r.Body, err)
		}
		slices.Reverse(rp.Decisions)
	}
}

// A budget the row refuses keeps the row avoided when it is sent with
// thinking enabled: Apply leaves the object as it came, so Plan judges its
// members as sent. Under require_parameters a level is not written as a bare
// on; off and enabled keep their meaning.
func TestPlanThinkingOnAsEnableThinking(t *testing.T) {
	const row = `{"identity":"a","model":"m","params":{` +
		`"reasoning_effort":{"low":"translate:enable_thinking","none":"translate:enable_thinking"},` +
		`"chat_template_kwargs.reasoning_effort":{"low":"translate:chat_template_kwargs","high":"translate:thinking"},` +
		`"thinking.type":{"enabled":"translate:enable_thinking"},` +
		`"thinking.budget_tokens":"rejected",` +
		`"enable_thinking":{"false":"supported","true":"supported"}}}`
	rs := mustParse(t, bundle(1, "", row))
	plan := func(ep Endpoint, body string, opts PlanOptions) RowPlan {
		p, err := Plan(rs, []byte(body), ep, []RowKey{applyKey}, opts)
		var reject *RejectError
		if err != nil && !errors.As(err, &reject) {
			t.Fatalf("Plan: %v", err)
		}
		return p.Rows[0]
	}
	for _, ep := range []Endpoint{EndpointChat, EndpointMessages} {
		body := `{"model":"m","messages":[],"thinking":{"type":"enabled","budget_tokens":2000}}`
		rp := plan(ep, body, PlanOptions{})
		if rp.Servable {
			t.Errorf("%s: a budget the row refuses must avoid it: %+v", ep, rp.Decisions)
		}
		if r, _ := Apply([]byte(body), ep, rp); string(r.Body) != body {
			t.Errorf("%s: body %s", ep, r.Body)
		}
		on := `{"model":"m","messages":[],"thinking":{"type":"enabled"}}`
		rp = plan(ep, on, PlanOptions{})
		r, _ := Apply([]byte(on), ep, rp)
		if !rp.Servable || string(r.Body) != `{"model":"m","messages":[],"enable_thinking":true}` {
			t.Errorf("%s: servable %v body %s", ep, rp.Servable, r.Body)
		}
		if again := plan(ep, string(r.Body), PlanOptions{}); !again.Servable {
			t.Errorf("%s: the rewritten body is not servable", ep)
		}
	}
	for body, servable := range map[string]bool{
		`{"model":"m","messages":[],"reasoning_effort":"low"}`:                           false,
		`{"model":"m","messages":[],"chat_template_kwargs":{"reasoning_effort":"low"}}`:  false,
		`{"model":"m","messages":[],"chat_template_kwargs":{"reasoning_effort":"high"}}`: false,
		`{"model":"m","messages":[],"reasoning_effort":"none"}`:                          true,
		`{"model":"m","messages":[],"thinking":{"type":"enabled"}}`:                      true,
	} {
		if rp := plan(EndpointChat, body, PlanOptions{RequireParameters: true}); rp.Servable != servable {
			t.Errorf("require_parameters %s: servable %v", body, rp.Servable)
		}
	}
	// an on source beside a level that is off: neither is written
	off := `{"model":"m","messages":[],"thinking":{"type":"enabled"},"reasoning_effort":"none"}`
	if r, _ := Apply([]byte(off), EndpointChat, plan(EndpointChat, off, PlanOptions{})); string(r.Body) != off || len(r.Skipped) != 2 {
		t.Errorf("on beside an off level: body %s skipped %v", r.Body, skippedStrings(r))
	}
}

// A level, or a thinking container, Plan cannot read: nothing is overridden,
// and the row stays avoided for each value it would be avoided for.
func TestPlanOffWinsNotBesideUnreadThinking(t *testing.T) {
	const row = `{"identity":"a","model":"m","params":{"enable_thinking":{"false":"translate:reasoning_effort"},"reasoning_effort":{"medium":"rejected","none":"supported"}}}`
	for _, body := range []string{
		`{"model":"m","enable_thinking":false,"reasoning_effort":"HIGH"}`,
		`{"model":"m","enable_thinking":false,"reasoning_effort":"medium","chat_template_kwargs":"x"}`,
	} {
		p, _ := Plan(mustParse(t, bundle(1, "", row)), []byte(body), EndpointChat, []RowKey{applyKey}, PlanOptions{})
		for _, d := range p.Rows[0].Decisions {
			if d.OffWins || (d.Param == "reasoning_effort" && d.Do != Avoid) {
				t.Errorf("%s: %+v", body, d)
			}
		}
	}
}

// stop_sequences on chat, on a row that reads stop: the same list under the
// name the row knows. A stop the caller also sent holds.
func TestApplyStopSequencesAsStop(t *testing.T) {
	const row = `{"identity":"a","model":"m","endpoint":"chat","params":{"stop":"supported","stop_sequences":"translate:stop"}}`
	const moved = "stop_sequences:present->stop"
	cases := []struct {
		name, body, want string
		changes          []string
		skipped          int
	}{
		{"a list", `{"model":"m","stop_sequences":["7","<|b&>"],"max_tokens":9}`, `{"model":"m","max_tokens":9,"stop":["7","<|b&>"]}`, []string{moved}, 0},
		{"a string", `{"model":"m","stop_sequences":"7"}`, `{"model":"m","stop":"7"}`, []string{moved}, 0},
		{"stop null", `{"model":"m","stop":null,"stop_sequences":["7"]}`, `{"model":"m","stop":["7"]}`, []string{moved}, 0},
		{"stop empty", `{"model":"m","stop":[ ],"stop_sequences":["7"]}`, `{"model":"m","stop":["7"]}`, []string{moved}, 0},
		{"the same stop", `{"model":"m","stop":["7"],"stop_sequences":["7"]}`, `{"model":"m","stop":["7"]}`, []string{moved}, 0},
		{"another stop holds", `{"model":"m","stop":["8"],"stop_sequences":["7"]}`, ``, nil, 1},
		{"an empty string is a stop", `{"model":"m","stop":"","stop_sequences":["7"]}`, ``, nil, 1},
		{"a number", `{"model":"m","stop_sequences":7}`, ``, nil, 1},
		{"a list holding a number", `{"model":"m","stop_sequences":["7",7]}`, ``, nil, 1},
		{"a blank string", `{"model":"m","stop_sequences":"\n"}`, ``, nil, 1},
		{"a list holding a blank string", `{"model":"m","stop_sequences":["7"," \n"]}`, ``, nil, 1},
		{"a list holding an empty string", `{"model":"m","stop_sequences":["","7"]}`, ``, nil, 1},
		{"a stop with spaces around it", `{"model":"m","stop_sequences":[" 7"]}`, `{"model":"m","stop":[" 7"]}`, []string{moved}, 0},
		{"a list holding null", `{"model":"m","stop_sequences":["7",null]}`, ``, nil, 1},
		{"an object, beside an empty stop", `{"model":"m","stop":[],"stop_sequences":{}}`, ``, nil, 1},
		{"nothing asked", `{"model":"m","stop_sequences":[]}`, ``, nil, 0},
		{"null", `{"model":"m","stop_sequences":null,"stop":["8"]}`, ``, nil, 0},
		{"stop alone", `{"model":"m","stop":["8"]}`, ``, nil, 0},
	}
	for _, c := range cases {
		for _, opts := range []PlanOptions{{}, {RequireParameters: true}} {
			r := planApply(t, row, EndpointChat, c.body, opts)
			want := c.want
			if want == "" {
				want = c.body
			}
			// under require_parameters a value that cannot move avoids the row
			skipped := c.skipped
			if opts.RequireParameters {
				skipped = 0
			}
			p, _ := Plan(mustParse(t, bundle(1, "", row)), []byte(c.body), EndpointChat, []RowKey{applyKey}, opts)
			if servable := c.skipped == 0 || !opts.RequireParameters; p.Rows[0].Servable != servable {
				t.Errorf("%s %+v: servable %v", c.name, opts, p.Rows[0].Servable)
			}
			if string(r.Body) != want || !reflect.DeepEqual(changeStrings(r), c.changes) || len(r.Skipped) != skipped {
				t.Errorf("%s %+v: body %s changes %v skipped %v", c.name, opts, r.Body, changeStrings(r), skippedStrings(r))
			}
		}
	}
}

// The translation is chat's: a rule that asks for it elsewhere avoids the row,
// and a request sent there anyway goes as it came.
func TestStopSequencesAsStopOnlyOnChat(t *testing.T) {
	rs := mustParse(t, bundle(1, "", `{"identity":"a","model":"m","params":{"stop_sequences":"translate:stop"}}`))
	body := []byte(`{"model":"m","stop_sequences":["7"]}`)
	for _, ep := range []Endpoint{EndpointChat, EndpointMessages, EndpointResponses} {
		p, err := Plan(rs, body, ep, []RowKey{applyKey}, PlanOptions{})
		if want := ep == EndpointChat; p.Rows[0].Servable != want || (err == nil) != want {
			t.Errorf("%s: servable %v, err %v", ep, p.Rows[0].Servable, err)
		}
		rp := p.Rows[0]
		rp.Decisions = append([]Decision(nil), rp.Decisions...)
		for i := range rp.Decisions {
			rp.Decisions[i].Do = Rewrite
		}
		r, err := Apply(body, ep, rp)
		if err != nil || r.Changed() != (ep == EndpointChat) {
			t.Errorf("%s: Apply %s, err %v", ep, r.Body, err)
		}
	}
}
