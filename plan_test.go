package paramnorm

import (
	"encoding/json"
	"errors"
	"fmt"
	"math/rand"
	"reflect"
	"strings"
	"testing"
	"time"
)

func values(t *testing.T, body string, ep Endpoint) Classification {
	t.Helper()
	c, err := Classify([]byte(body), ep)
	if err != nil {
		t.Fatalf("Classify: %v", err)
	}
	return c
}

func has(c Classification, param, class string) bool {
	for _, v := range c.Values {
		if v.Param == param && v.Class == class {
			return true
		}
	}
	return false
}

func TestClassifyChat(t *testing.T) {
	c := values(t, `{"model":"m","messages":[],"stream":true,"user":"u","metadata":{"a":1},
		"temperature":0.2,"logprobs":false,"top_logprobs":0,"n":1,"stop":[],"seed":null,
		"reasoning_effort":"high","enable_thinking":false,
		"tools":[{"type":"function","function":{}},{"type":"custom"}],
		"tool_choice":{"type":"function","function":{"name":"f"}},
		"response_format":{"type":"json_schema","json_schema":{"name":"x","strict":true}},
		"chat_template_kwargs":{"enable_thinking":true,"bogus":1},
		"max_completion_tokens":4096,"frobnicate":1,"thinking":"x"}`, EndpointChat)
	want := []Value{
		{Param: "chat_template_kwargs.enable_thinking", Class: "true"},
		{Param: "enable_thinking", Class: "false"},
		{Param: "max_completion_tokens", Class: ClassPresent, Number: 4096, HasNumber: true},
		{Param: "reasoning_effort", Class: "high"},
		{Param: "response_format", Class: "json_schema_strict"},
		{Param: "temperature", Class: ClassPresent},
		{Param: "thinking", Class: ClassUnknown}, // a container that is not an object
		{Param: "tool_choice", Class: "function"},
		{Param: "tools", Class: "custom"},
		{Param: "tools", Class: "function"},
	}
	if !reflect.DeepEqual(c.Values, want) {
		t.Errorf("values:\n got %+v\nwant %+v", c.Values, want)
	}
	// unknown fields and a member the catalog does not know
	if want := []string{"chat_template_kwargs.bogus", "frobnicate"}; !reflect.DeepEqual(c.Unknown, want) {
		t.Errorf("unknown: %v, want %v", c.Unknown, want)
	}
}

func TestClassifyMessages(t *testing.T) {
	c := values(t, `{"model":"m","messages":[],"max_tokens":1024,"system":"s","stop_sequences":["x"],
		"thinking":{"type":"enabled","budget_tokens":2048,"display":"omitted"},
		"tools":[{"name":"f","input_schema":{}},{"type":"custom","name":"g"},{"type":"web_search_20250305","name":"web_search"}],
		"tool_choice":{"type":"any","disable_parallel_tool_use":true},
		"output_config":{"effort":"max","format":{"type":"json_schema","schema":{}}},"cache_control":{"type":"ephemeral"}}`, EndpointMessages)
	for _, pc := range [][2]string{
		{"thinking.type", "enabled"}, {"thinking.budget_tokens", ClassPresent}, {"thinking.display", "omitted"},
		{"tools", "function"}, {"tools", "hosted"}, {"tool_choice", "required"}, {"parallel_tool_calls", ClassPresent},
		{"output_config.effort", "max"}, {"output_config.format", "json_schema_strict"}, {"stop_sequences", ClassPresent},
		{"max_tokens", ClassPresent},
	} {
		if !has(c, pc[0], pc[1]) {
			t.Errorf("missing %v in %+v", pc, c.Values)
		}
	}
	if has(c, "tools", "custom") || len(c.Unknown) != 0 {
		t.Errorf("an Anthropic custom tool is a function tool; unknown %v", c.Unknown)
	}
}

func TestClassifyResponses(t *testing.T) {
	c := values(t, `{"model":"m","input":"hi","reasoning":{"effort":"low","summary":"auto"},
		"text":{"format":{"type":"json_schema","strict":false,"schema":{}},"verbosity":"low"},
		"tools":[{"type":"local_shell"},{"type":"file_search"},{"type":"brand_new_tool"}],
		"tool_choice":{"type":"allowed_tools"},"include":["reasoning.encrypted_content"],"max_output_tokens":100}`, EndpointResponses)
	for _, pc := range [][2]string{
		{"reasoning.effort", "low"}, {"reasoning.summary", ClassPresent}, {"text.format", "json_schema"},
		{"text.verbosity", ClassPresent}, {"tools", "local_shell"}, {"tools", "hosted"}, {"tools", ClassUnknown},
		{"tool_choice", ClassUnknown}, {"include", ClassPresent}, {"max_output_tokens", ClassPresent},
	} {
		if !has(c, pc[0], pc[1]) {
			t.Errorf("missing %v in %+v", pc, c.Values)
		}
	}
	if _, err := Classify([]byte(`[1]`), EndpointChat); !errors.Is(err, ErrNotObject) {
		t.Errorf("non-object body: %v", err)
	}
	// text format "text" asks for nothing
	if c := values(t, `{"response_format":{"type":"text"}}`, EndpointChat); len(c.Values) != 0 {
		t.Errorf("text format: %+v", c.Values)
	}
}

func rowRules(t *testing.T, rows string) RowRules {
	t.Helper()
	return mustParse(t, bundle(1, "", rows)).ForRow(RowKey{Identity: "a", Model: "m"}, EndpointChat)
}

func TestDecideTable(t *testing.T) {
	rr := rowRules(t, `{"identity":"a","model":"m","params":{
		"temperature":"ignored","top_k":"rejected","seed":"supported",
		"logprobs":"ignored","n":"rejected","stop":"supported",
		"reasoning_effort":{"none":"translate:enable_thinking","medium":"translate:level:high","high":"supported"},
		"thinking.type":{"enabled":"translate:thinking:adaptive","adaptive":"supported"}}}`)
	cases := []struct {
		v      Value
		strict bool
		want   Disposition
	}{
		{Value{Param: "seed", Class: ClassPresent}, false, Forward},
		{Value{Param: "temperature", Class: ClassPresent}, false, Drop}, // ignored, drop class
		{Value{Param: "temperature", Class: ClassPresent}, true, Avoid}, // ... under require_parameters
		{Value{Param: "top_k", Class: ClassPresent}, false, Drop},       // refused, drop class
		{Value{Param: "top_p", Class: ClassPresent}, false, Forward},    // unknown drop class: forwarded
		{Value{Param: "top_p", Class: ClassPresent}, true, Avoid},       // ... unless require_parameters
		{Value{Param: "logprobs", Class: ClassPresent}, false, Avoid},   // ignored, reject class
		{Value{Param: "n", Class: ClassPresent}, false, Avoid},          // refused, reject class
		{Value{Param: "stop", Class: ClassPresent}, false, Forward},
		{Value{Param: "tools", Class: "function"}, false, Avoid}, // unknown, reject class
		{Value{Param: "reasoning_effort", Class: "none"}, false, Rewrite},
		{Value{Param: "reasoning_effort", Class: "medium"}, false, Rewrite}, // level approximation
		{Value{Param: "reasoning_effort", Class: "medium"}, true, Avoid},    // ... not under require_parameters
		{Value{Param: "reasoning_effort", Class: "none"}, true, Rewrite},    // a respelling still applies
		{Value{Param: "thinking.type", Class: "enabled"}, false, Rewrite},   // another thinking-on mode
		{Value{Param: "thinking.type", Class: "enabled"}, true, Avoid},      // ... an approximation under require_parameters
		{Value{Param: "reasoning_effort", Class: "low"}, false, Avoid},      // unknown translate class
		{Value{Param: "user", Class: ClassPresent}, true, Forward},          // passthrough
		{Value{Param: "tools", Class: ClassUnknown}, false, Avoid},          // a class the catalog lacks
		{Value{Param: "frobnicate", Class: ClassPresent}, false, Avoid},     // a parameter it lacks
		{Value{Param: "max_tokens", Class: ClassPresent}, true, Forward},    // an output cap: limits decide
		{Value{Param: "thinking.budget_tokens", Class: ClassPresent}, false, Avoid},
	}
	for _, c := range cases {
		d := Decide(rr, c.v, PlanOptions{RequireParameters: c.strict})
		if d.Do != c.want {
			t.Errorf("%s/%s strict=%v: %s (%s), want %s", c.v.Param, c.v.Class, c.strict, d.Do, d.Reason, c.want)
		}
		if d.Do == Avoid && d.Reason == "" {
			t.Errorf("%s/%s: avoid without a reason", c.v.Param, c.v.Class)
		}
	}
	if d := Decide(rr, Value{Param: "reasoning_effort", Class: "none"}, PlanOptions{}); d.Translation != "enable_thinking" {
		t.Errorf("translation: %+v", d)
	}
}

func planBundle(t *testing.T) *Ruleset {
	t.Helper()
	return mustParse(t, bundle(1, "", `
		{"identity":"a","model":"m","params":{"tools":{"function":"supported"},"logprobs":"rejected","max_tokens":{"limits":{"max":4096}}}},
		{"identity":"b","model":"m","params":{"tools":{"function":"supported"},"logprobs":"supported","max_tokens":{"limits":{"max":8192}}}},
		{"identity":"c","model":"m","params":{"tools":{"function":"rejected"},"logprobs":"supported","max_tokens":{"limits":{"min":16,"max":65536}}}}`))
}

var abc = []RowKey{{Identity: "a", Model: "m"}, {Identity: "b", Model: "m"}, {Identity: "c", Model: "m"}}

func servable(p PlanResult) []string {
	var out []string
	for _, r := range p.Servable() {
		out = append(out, r.Row.Identity)
	}
	return out
}

func TestPlanRoutesAround(t *testing.T) {
	rs := planBundle(t)
	p, err := Plan(rs, []byte(`{"tools":[{"type":"function"}],"logprobs":true}`), EndpointChat, abc, PlanOptions{})
	if err != nil || !reflect.DeepEqual(servable(p), []string{"b"}) {
		t.Fatalf("servable %v err %v", servable(p), err)
	}
	// logprobs false asks for nothing
	if p, _ := Plan(rs, []byte(`{"tools":[{"type":"function"}],"logprobs":false}`), EndpointChat, abc, PlanOptions{}); !reflect.DeepEqual(servable(p), []string{"a", "b"}) {
		t.Errorf("logprobs false: %v", servable(p))
	}
	// nobody serves it: unsupported_parameter naming the value every row avoids
	_, err = Plan(rs, []byte(`{"n":3}`), EndpointChat, abc, PlanOptions{})
	var re *RejectError
	if !errors.As(err, &re) || re.Param != "n" {
		t.Fatalf("reject: %v", err)
	}
	// a row's entry for one endpoint does not answer another
	ep := mustParse(t, bundle(1, "", `{"identity":"a","model":"m","endpoint":"chat","params":{"tools":{"function":"supported"}}}`))
	if _, err := Plan(ep, []byte(`{"tools":[{"type":"function"}]}`), EndpointResponses, abc[:1], PlanOptions{}); !errors.As(err, &re) {
		t.Errorf("responses: %v", err)
	}
	if _, err := Plan(ep, []byte(`{"tools":[{"type":"function"}]}`), EndpointChat, abc[:1], PlanOptions{}); err != nil {
		t.Errorf("chat: %v", err)
	}
}

func TestPlanOutputCapD10(t *testing.T) {
	rs := planBundle(t)
	// a fits nothing above 4096: avoided while b or c fits
	p, err := Plan(rs, []byte(`{"max_tokens":6000}`), EndpointChat, abc, PlanOptions{})
	if err != nil || !reflect.DeepEqual(servable(p), []string{"b", "c"}) {
		t.Fatalf("6000: %v %v", servable(p), err)
	}
	// nobody fits: every row truncates to its own cap
	p, err = Plan(rs, []byte(`{"max_completion_tokens":100000}`), EndpointChat, abc, PlanOptions{})
	if err != nil || len(p.Servable()) != 3 || p.Rows[0].TruncateTo != 4096 || p.Rows[2].TruncateTo != 65536 {
		t.Fatalf("100000: %+v %v", p.Rows, err)
	}
	// ... refused under require_parameters
	for _, c := range []struct {
		ep   Endpoint
		body string
	}{{EndpointChat, `{"max_tokens":100000}`}, {EndpointResponses, `{"max_output_tokens":100000}`}} {
		_, err := Plan(rs, []byte(c.body), c.ep, abc, PlanOptions{RequireParameters: true})
		var re *RejectError
		if !errors.As(err, &re) || re.Class != ClassPresent || !strings.Contains(re.Reason, "require_parameters") {
			t.Errorf("%s %s: truncation under require_parameters: %v", c.ep, c.body, err)
		}
	}
	// below a row's min avoids that row
	p, _ = Plan(rs, []byte(`{"max_tokens":8}`), EndpointChat, abc, PlanOptions{})
	if !reflect.DeepEqual(servable(p), []string{"a", "b"}) {
		t.Errorf("below min: %v", servable(p))
	}
}

func TestPlanUnknownFields(t *testing.T) {
	rs := planBundle(t)
	p, err := Plan(rs, []byte(`{"frobnicate":1}`), EndpointChat, abc, PlanOptions{})
	if err != nil || len(p.Servable()) != 3 || !reflect.DeepEqual(p.Classification.Unknown, []string{"frobnicate"}) {
		t.Fatalf("recorded only: %v %v", p.Classification.Unknown, err)
	}
	p, err = Plan(rs, []byte(`{"frobnicate":1}`), EndpointChat, abc, PlanOptions{RefuseUnknownFields: true})
	var re *RejectError
	if !errors.As(err, &re) || re.Param != "frobnicate" {
		t.Errorf("unknown field refused when asked, naming it: %v", err)
	}
	for _, r := range p.Rows {
		if d := r.Decisions[len(r.Decisions)-1]; d.Do != Avoid || d.Value.Param != "frobnicate" {
			t.Errorf("unknown field decision: %+v", d)
		}
	}
	if _, err := Plan(rs, []byte(`not json`), EndpointChat, abc, PlanOptions{}); !errors.Is(err, ErrNotObject) {
		t.Errorf("bad body: %v", err)
	}
}

func TestPlanRound1(t *testing.T) {
	// clear_thinking false and parallel_tool_calls false ask for something; their defaults do not
	c := values(t, `{"chat_template_kwargs":{"clear_thinking":false},"parallel_tool_calls":true}`, EndpointChat)
	if !has(c, "chat_template_kwargs.clear_thinking", ClassPresent) || has(c, "parallel_tool_calls", ClassPresent) {
		t.Errorf("defaults: %+v", c.Values)
	}
	if c := values(t, `{"chat_template_kwargs":{"clear_thinking":true},"parallel_tool_calls":false}`, EndpointChat); has(c, "chat_template_kwargs.clear_thinking", ClassPresent) || !has(c, "parallel_tool_calls", ClassPresent) {
		t.Errorf("non-defaults: %+v", c.Values)
	}
	// client-run vendor tools are no catalog class; provider-run ones are hosted
	c = values(t, `{"tools":[{"type":"bash_20250124","name":"bash"},{"type":"code_execution_20250522","name":"x"}]}`, EndpointMessages)
	if !has(c, "tools", ClassUnknown) || !has(c, "tools", "hosted") {
		t.Errorf("tools: %+v", c.Values)
	}
	// a whole number written as a float
	if c := values(t, `{"max_tokens":1024.0}`, EndpointChat); len(c.Values) != 1 || !c.Values[0].HasNumber || c.Values[0].Number != 1024 {
		t.Errorf("1024.0: %+v", c.Values)
	}
}

func TestPlanTruncationAndBudget(t *testing.T) {
	rs := mustParse(t, bundle(1, "", `
		{"identity":"a","model":"m","params":{"thinking.type":{"enabled":"supported"},"thinking.budget_tokens":{"present":"supported","limits":{"min":1024,"max":20000}},"max_tokens":{"limits":{"max":8000}}}},
		{"identity":"b","model":"m","params":{"thinking.type":{"enabled":"supported"},"thinking.budget_tokens":{"present":"supported"},"max_tokens":{"limits":{"max":16000}}}}`))
	rows := []RowKey{{Identity: "a", Model: "m"}, {Identity: "b", Model: "m"}}
	// nobody fits 32000: truncated, the largest cap first
	p, err := Plan(rs, []byte(`{"max_tokens":32000,"thinking":{"type":"enabled","budget_tokens":4000}}`), EndpointMessages, rows, PlanOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if s := p.Servable(); len(s) != 2 || s[0].Row.Identity != "b" || s[0].TruncateTo != 16000 || s[1].TruncateTo != 8000 {
		t.Fatalf("order: %+v", s)
	}
	// a budget the truncated cap cannot hold: that row is avoided
	p, _ = Plan(rs, []byte(`{"max_tokens":32000,"thinking":{"type":"enabled","budget_tokens":12000}}`), EndpointMessages, rows, PlanOptions{})
	if s := p.Servable(); len(s) != 1 || s[0].Row.Identity != "b" {
		t.Fatalf("budget above a's cap: %+v", s)
	}
	// a budget outside the row's budget limits avoids it
	p, _ = Plan(rs, []byte(`{"max_tokens":4000,"thinking":{"type":"enabled","budget_tokens":512}}`), EndpointMessages, rows, PlanOptions{})
	if s := p.Servable(); len(s) != 1 || s[0].Row.Identity != "b" {
		t.Fatalf("budget below a's min: %+v", s)
	}
}

func TestClassifyAdversarial(t *testing.T) {
	cases := []struct {
		body      string
		ep        Endpoint
		param     string
		wantClass string
	}{
		// case-variant duplicate keys: read the exact key, refuse the ambiguity
		{`{"response_format":{"type":"json_schema","Type":"text"}}`, EndpointChat, "response_format", ClassUnknown},
		{`{"response_format":{"type":"json_schema","json_schema":{"strict":true,"STRICT":false}}}`, EndpointChat, "response_format", ClassUnknown},
		{`{"tool_choice":{"type":"any","TYPE":"auto"}}`, EndpointMessages, "tool_choice", ClassUnknown},
		{`{"text":{"format":{"type":"json_schema","strict":true}}}`, EndpointResponses, "text.format", "json_schema_strict"},
		{`{"response_format":{"type":"json_object"}}`, EndpointChat, "response_format", "json_object"},
		// case variants of catalog fields
		{`{"N":3}`, EndpointChat, "n", ClassUnknown},
		{`{"Response_Format":{"type":"json_object"}}`, EndpointChat, "response_format", ClassUnknown},
		{`{"reasoning":{"Effort":"high"}}`, EndpointResponses, "reasoning.effort", ClassUnknown},
		// web_search_options {} turns search on
		{`{"web_search_options":{}}`, EndpointChat, "web_search_options", ClassPresent},
		// caps that are no count, or written oddly
		{`{"max_tokens":-5}`, EndpointChat, "max_tokens", ClassUnknown},
		{`{"max_tokens":10.5}`, EndpointChat, "max_tokens", ClassUnknown},
		{`{"max_tokens":"100"}`, EndpointChat, "max_tokens", ClassUnknown},
		{`{"max_tokens":1e6}`, EndpointChat, "max_tokens", ClassPresent},
		{`{"max_tokens":99999999999999999999}`, EndpointChat, "max_tokens", ClassPresent},
		// a function_call object
		{`{"function_call":{"name":"f"}}`, EndpointChat, "function_call", "function"},
		// disable_parallel_tool_use false asks for nothing
		{`{"tool_choice":{"type":"auto","disable_parallel_tool_use":false}}`, EndpointMessages, "tool_choice", "auto"},
	}
	for _, c := range cases {
		got := values(t, c.body, c.ep)
		if !has(got, c.param, c.wantClass) {
			t.Errorf("%s: want %s/%s, got %+v", c.body, c.param, c.wantClass, got.Values)
		}
	}
	if c := values(t, `{"tool_choice":{"type":"auto","disable_parallel_tool_use":false}}`, EndpointMessages); has(c, "parallel_tool_calls", ClassPresent) {
		t.Errorf("disable_parallel_tool_use false: %+v", c.Values)
	}
	if c := values(t, `{"logit_bias":{}}`, EndpointChat); len(c.Values) != 0 {
		t.Errorf("logit_bias {}: %+v", c.Values)
	}
	// tool types are gated per endpoint
	if c := values(t, `{"tools":[{"type":"local_shell"}]}`, EndpointChat); !has(c, "tools", ClassUnknown) {
		t.Errorf("local_shell on chat: %+v", c.Values)
	}
	if c := values(t, `{"tool_choice":{"type":"tool","name":"f"}}`, EndpointChat); !has(c, "tool_choice", ClassUnknown) {
		t.Errorf("Anthropic tool_choice on chat: %+v", c.Values)
	}
	// a literal dotted top-level key is unknown, and classification is deterministic
	for i := 0; i < 50; i++ {
		c := values(t, `{"thinking.budget_tokens":99999,"thinking":{"type":"enabled","budget_tokens":5}}`, EndpointMessages)
		var n int64
		for _, v := range c.Values {
			if v.Param == "thinking.budget_tokens" {
				n = v.Number
			}
		}
		if n != 5 || len(c.Unknown) != 1 {
			t.Fatalf("dotted key: %+v %v", c.Values, c.Unknown)
		}
	}
	// trailing data after the object
	if _, err := Classify([]byte(`{"n":1} {"n":5}`), EndpointChat); !errors.Is(err, ErrNotObject) {
		t.Errorf("trailing data: %v", err)
	}
	// a huge cap goes through D10 like any other
	rs := planBundle(t)
	p, err := Plan(rs, []byte(`{"max_tokens":1e9}`), EndpointChat, abc, PlanOptions{})
	if err != nil || p.Servable()[0].TruncateTo != 65536 {
		t.Errorf("1e9: %+v %v", p.Servable(), err)
	}
	if _, err := Plan(rs, []byte(`{"max_tokens":-1}`), EndpointChat, abc, PlanOptions{}); err == nil {
		t.Error("negative cap served")
	}
	if _, err := Plan(rs, []byte(`{"thinking":"disabled"}`), EndpointChat, abc, PlanOptions{}); err == nil {
		t.Error("non-object container served")
	}
}

func TestPlanCapEdges(t *testing.T) {
	rs := mustParse(t, bundle(1, "", `
		{"identity":"a","model":"m","params":{"max_tokens":{"limits":{"min":16,"max":100}}}},
		{"identity":"b","model":"m","params":{"max_tokens":{"limits":{"min":200,"max":1000}}}}`))
	rows := []RowKey{{Identity: "a", Model: "m"}, {Identity: "b", Model: "m"}}
	for _, c := range []struct {
		body string
		want []string
	}{
		{`{"max_tokens":16}`, []string{"a"}},  // at a's min: served; below b's
		{`{"max_tokens":100}`, []string{"a"}}, // at max: fits, no truncation
		{`{"max_tokens":15}`, nil},
	} {
		p, _ := Plan(rs, []byte(c.body), EndpointChat, rows, PlanOptions{})
		if got := servable(p); !reflect.DeepEqual(got, c.want) {
			t.Errorf("%s: %v want %v", c.body, got, c.want)
		}
		if len(p.Rows) > 0 && p.Rows[0].TruncateTo != 0 {
			t.Errorf("%s: truncated %d", c.body, p.Rows[0].TruncateTo)
		}
	}
	// the cap across spellings is the largest; an unservable row gets no TruncateTo
	rs = planBundle(t)
	p, err := Plan(rs, []byte(`{"max_tokens":10,"max_completion_tokens":100000,"logprobs":true}`), EndpointChat, abc, PlanOptions{})
	if err != nil || p.Rows[0].Servable || p.Rows[0].TruncateTo != 0 || p.Rows[1].TruncateTo != 8192 {
		t.Errorf("spellings: %+v %v", p.Rows, err)
	}
	// a drop-class value a row refuses under require_parameters makes it unservable
	rs = mustParse(t, bundle(1, "", `{"identity":"a","model":"m","params":{"top_k":"rejected"}}`))
	if _, err := Plan(rs, []byte(`{"top_k":5}`), EndpointChat, rows[:1], PlanOptions{RequireParameters: true}); err == nil {
		t.Error("drop-class avoid ignored")
	}
	// the reject names the value every row avoids, not the first row's first
	rs = mustParse(t, bundle(1, "", `
		{"identity":"a","model":"m","params":{"logprobs":"rejected","n":"rejected"}},
		{"identity":"b","model":"m","params":{"logprobs":"supported","n":"rejected"}}`))
	_, err = Plan(rs, []byte(`{"logprobs":true,"n":2}`), EndpointChat, rows, PlanOptions{})
	var re *RejectError
	if !errors.As(err, &re) || re.Param != "n" {
		t.Errorf("reject names %v", err)
	}
}

func TestClassifyRound2(t *testing.T) {
	if c := values(t, `{"tools":[{"type":"function","Type":"web_search"}]}`, EndpointChat); has(c, "tools", "function") || !has(c, "tools", ClassUnknown) {
		t.Errorf("tool type variant: %+v", c.Values)
	}
	if c := values(t, `{"tools":[{"type":"tool_search_tool_regex_20251119","name":"s"}]}`, EndpointMessages); !has(c, "tools", "hosted") {
		t.Errorf("tool search: %+v", c.Values)
	}
	if c := values(t, `{"n":1.0,"top_logprobs":0.0,"service_tier":"default"}`, EndpointChat); len(c.Values) != 0 {
		t.Errorf("no-ops: %+v", c.Values)
	}
	if c := values(t, `{"service_tier":"standard_only"}`, EndpointMessages); len(c.Values) != 0 {
		t.Errorf("standard_only: %+v", c.Values)
	}
	// auto is what the upstream does when service_tier is not sent
	for _, ep := range []Endpoint{EndpointChat, EndpointMessages, EndpointResponses} {
		if c := values(t, `{"service_tier":"auto"}`, ep); len(c.Values) != 0 {
			t.Errorf("auto on %v: %+v", ep, c.Values)
		}
	}
	for _, tier := range []string{"flex", "priority"} {
		if c := values(t, `{"service_tier":"`+tier+`"}`, EndpointChat); !has(c, "service_tier", tier) {
			t.Errorf("%s: %+v", tier, c.Values)
		}
	}
}

func TestPlanRound2(t *testing.T) {
	// odd spellings are not folded: refused rather than guessed
	for _, b := range []string{`{"reasoning_effort":" None "}`, `{"reasoning_effort":"HIGH"}`} {
		if c := values(t, b, EndpointChat); !has(c, "reasoning_effort", ClassUnknown) {
			t.Errorf("%s: %+v", b, c.Values)
		}
	}
	for _, b := range []string{
		`{"response_format":{"type":"json_schema","json_schema":{"strict":"true"}}}`,
		`{"response_format":{"type":"json_schema","json_schema":{"strict":1}}}`,
		`{"response_format":{"type":"json_schema","Json_schema":{"strict":true}}}`,
	} {
		if c := values(t, b, EndpointChat); !has(c, "response_format", ClassUnknown) {
			t.Errorf("%s: %+v", b, c.Values)
		}
	}
	if c := values(t, `{"tool_choice":{"type":"any"}}`, EndpointChat); !has(c, "tool_choice", ClassUnknown) {
		t.Errorf("any on chat: %+v", c.Values)
	}
	if c := values(t, `{"tool_choice":{"type":"auto","disable_parallel_tool_use":true,"Disable_parallel_tool_use":false}}`, EndpointMessages); !has(c, "parallel_tool_calls", ClassUnknown) {
		t.Errorf("ambiguous disable_parallel_tool_use: %+v", c.Values)
	}
	if c := values(t, `{"stop":""}`, EndpointChat); !has(c, "stop", ClassPresent) {
		t.Errorf(`stop "": %+v`, c.Values)
	}
	for _, b := range []string{`{"thinking_budget":"5"}`, `{"chat_template_kwargs":{"thinking_budget":-1}}`} {
		if c := values(t, b, EndpointChat); len(c.Values) != 1 || c.Values[0].Class != ClassUnknown {
			t.Errorf("%s: %+v", b, c.Values)
		}
	}
	if c := values(t, `{"max_tokens":99999999999999999999}`, EndpointChat); c.Values[0].Number <= 1<<40 {
		t.Errorf("overflow: %+v", c.Values)
	}
	// deterministic with two unknown variants of one field
	for i := 0; i < 50; i++ {
		c := values(t, `{"max_tokens":-5,"Max_tokens":200000}`, EndpointChat)
		if len(c.Values) != 1 || c.Values[0].HasNumber {
			t.Fatalf("variants: %+v", c.Values)
		}
	}

	rs := mustParse(t, bundle(1, "", `
		{"identity":"a","model":"m","params":{"thinking.type":{"enabled":"supported"},"thinking.budget_tokens":{"present":"supported","limits":{"min":1024,"max":32000}},"thinking_budget":"supported","max_tokens":{"limits":{"min":16,"max":64000}}}}`))
	row := []RowKey{{Identity: "a", Model: "m"}}
	for _, c := range []struct {
		body string
		ok   bool
	}{
		{`{"thinking":{"type":"enabled","budget_tokens":32000},"max_tokens":40000}`, true},  // at max
		{`{"thinking":{"type":"enabled","budget_tokens":32001},"max_tokens":40000}`, false}, // above max
		{`{"thinking":{"type":"enabled","budget_tokens":1024},"max_tokens":40000}`, true},   // at min
		{`{"thinking":{"type":"enabled","budget_tokens":1023},"max_tokens":40000}`, false},
		// truncation leaves room above the largest budget spelling
		{`{"thinking":{"type":"enabled","budget_tokens":2000},"thinking_budget":70000,"max_tokens":100000}`, false},
		{`{"thinking":{"type":"enabled","budget_tokens":2000},"thinking_budget":60000,"max_tokens":100000}`, true},
		// every budget spelling is checked against its limits
		{`{"thinking":{"type":"enabled","budget_tokens":40000},"thinking_budget":10,"max_tokens":50000}`, false},
		// every cap spelling is checked against min
		{`{"max_completion_tokens":2,"max_tokens":40000}`, false},
	} {
		p, _ := Plan(rs, []byte(c.body), EndpointMessages, row, PlanOptions{})
		if got := len(p.Servable()) == 1; got != c.ok {
			t.Errorf("%s: servable %v want %v (%+v)", c.body, got, c.ok, p.Rows)
		}
	}
	// truncating must leave AnswerRoom above the budget for the answer
	rs = mustParse(t, bundle(1, "", `{"identity":"a","model":"m","params":{"thinking.type":{"enabled":"supported"},"thinking.budget_tokens":"supported","max_tokens":{"limits":{"max":8000}}}}`))
	for _, c := range []struct {
		budget int
		ok     bool
	}{{8000, false}, {7999, false}, {8000 - AnswerRoom + 1, false}, {8000 - AnswerRoom, true}} {
		body := fmt.Sprintf(`{"thinking":{"type":"enabled","budget_tokens":%d},"max_tokens":20000}`, c.budget)
		p, err := Plan(rs, []byte(body), EndpointMessages, row, PlanOptions{})
		if got := len(p.Servable()) == 1; got != c.ok {
			t.Errorf("budget %d under cap 8000: servable %v want %v (%+v)", c.budget, got, c.ok, p.Rows)
		}
		if c.ok && p.Rows[0].TruncateTo != 8000 {
			t.Errorf("budget %d: TruncateTo %d", c.budget, p.Rows[0].TruncateTo)
		}
		var re *RejectError
		if !c.ok && (!errors.As(err, &re) || re.Param != "max_tokens") {
			t.Errorf("budget %d: want RejectError naming max_tokens, got %v", c.budget, err)
		}
	}
	// the request's own cap is not held to AnswerRoom: it fits, nothing is truncated
	if p, _ := Plan(rs, []byte(`{"thinking":{"type":"enabled","budget_tokens":7000},"max_tokens":7500}`), EndpointMessages, row, PlanOptions{}); len(p.Servable()) != 1 || p.Rows[0].TruncateTo != 0 {
		t.Errorf("own cap with a thin margin: %+v", p.Rows)
	}
}

func TestPlanSitesLeaveNoCap(t *testing.T) {
	// two sites whose limits intersect to nothing: no cap fits the row
	rs := mustParse(t, bundle(1, "", `
		{"identity":"a","model":"m","site":"sg","params":{"max_tokens":{"limits":{"min":2000}}}},
		{"identity":"a","model":"m","site":"de","params":{"max_tokens":{"limits":{"max":1000}}}}`))
	p, err := Plan(rs, []byte(`{"max_tokens":5000}`), EndpointChat, []RowKey{{Identity: "a", Model: "m"}}, PlanOptions{})
	if err == nil || p.Rows[0].TruncateTo != 0 {
		t.Errorf("served: %+v", p.Rows)
	}
	if _, err := Plan(rs, []byte(`{}`), EndpointChat, []RowKey{{Identity: "a", Model: "m"}}, PlanOptions{}); err == nil {
		t.Error("no cap sent, yet served by a row no cap fits")
	}
}

func TestPlanRound3(t *testing.T) {
	row := []RowKey{{Identity: "a", Model: "m"}}
	// a budget translated to thinking.budget_tokens meets its limits
	rs := mustParse(t, bundle(1, "", `{"identity":"a","model":"m","params":{
		"thinking.budget_tokens":{"present":"supported","limits":{"max":32000}},
		"thinking_budget":"translate:thinking.budget_tokens","max_tokens":{"limits":{"max":64000}}}}`))
	if p, _ := Plan(rs, []byte(`{"thinking_budget":100000,"max_tokens":1000}`), EndpointChat, row, PlanOptions{}); len(p.Servable()) != 0 {
		t.Errorf("translated budget above limits: %+v", p.Rows)
	}
	if p, _ := Plan(rs, []byte(`{"thinking_budget":1000,"max_tokens":2000}`), EndpointChat, row, PlanOptions{}); len(p.Servable()) != 1 {
		t.Errorf("translated budget within limits: %+v", p.Rows)
	}
	// no cap sent: the injected cap must leave room above the budget
	rs = mustParse(t, bundle(1, "", `{"identity":"a","model":"m","params":{"thinking_budget":"supported","chat_template_kwargs.thinking_budget":"supported","max_tokens":{"limits":{"max":32000}}}}`))
	for _, c := range []struct {
		body string
		ok   bool
	}{
		{`{"thinking_budget":50000}`, false},
		{`{"chat_template_kwargs":{"thinking_budget":40000}}`, false},
		{`{"thinking_budget":1000}`, true},
	} {
		if p, _ := Plan(rs, []byte(c.body), EndpointChat, row, PlanOptions{}); (len(p.Servable()) == 1) != c.ok {
			t.Errorf("%s: %+v", c.body, p.Rows)
		}
	}
	// max_output_tokens is a cap like the others; the largest spelling must fit
	rs = mustParse(t, bundle(1, "", `
		{"identity":"a","model":"m","params":{"max_tokens":{"limits":{"max":1000}}}},
		{"identity":"b","model":"m","params":{"max_tokens":{"limits":{"max":100000}}}}`))
	ab := []RowKey{{Identity: "a", Model: "m"}, {Identity: "b", Model: "m"}}
	for _, c := range []struct {
		ep   Endpoint
		body string
	}{
		{EndpointResponses, `{"max_output_tokens":5000}`},
		{EndpointChat, `{"max_tokens":10,"max_completion_tokens":5000}`},
		{EndpointChat, `{"max_completion_tokens":5000,"max_tokens":10}`},
	} {
		if p, _ := Plan(rs, []byte(c.body), c.ep, ab, PlanOptions{}); !reflect.DeepEqual(servable(p), []string{"b"}) {
			t.Errorf("%s %s: %v", c.ep, c.body, servable(p))
		}
	}
	if c := values(t, `{"max_output_tokens":"5"}`, EndpointResponses); !has(c, "max_output_tokens", ClassUnknown) {
		t.Errorf("max_output_tokens string: %+v", c.Values)
	}
	// classification gaps
	for _, c := range []struct {
		body, param, class string
		ep                 Endpoint
	}{
		{`{"service_tier":"AUTO"}`, "service_tier", ClassUnknown, EndpointMessages},
		{`{"top_logprobs":1}`, "top_logprobs", ClassPresent, EndpointChat},
		{`{"response_format":{"type":"json_schema","strict":true,"json_schema":{"strict":false}}}`, "response_format", "json_schema_strict", EndpointChat},
		{`{"tools":{"type":"function"}}`, "tools", ClassUnknown, EndpointChat},
		{`{"tool_choice":{"type":"auto"}}`, "tool_choice", ClassUnknown, EndpointChat},
		{`{"tools":[{"type":1,"name":"x"}]}`, "tools", ClassUnknown, EndpointMessages},
		{`{"tools":[{"type":["web_search_20250305"],"name":"x"}]}`, "tools", ClassUnknown, EndpointMessages},
	} {
		if got := values(t, c.body, c.ep); !has(got, c.param, c.class) {
			t.Errorf("%s: want %s/%s, got %+v", c.body, c.param, c.class, got.Values)
		}
	}
}

func TestFoldIndexMatchesEqualFold(t *testing.T) {
	for _, c := range []struct{ key, want string }{
		{"N", "n"}, {"Response_Format", "response_format"}, {"\u017ftop", "stop"}, {"TOOLS", "tools"}, {"Thinking", "thinking"},
	} {
		key := c.key
		if got, ok := foldCatalog(key); !ok || got != c.want {
			t.Errorf("%q: %q %v", key, got, ok)
		}
	}
	if got, ok := foldMember("reasoning", "EFFORT"); !ok || got != "reasoning.effort" {
		t.Errorf("member: %q %v", got, ok)
	}
	if _, ok := foldCatalog("user_x"); ok {
		t.Error("non-variant matched")
	}
	// every judged catalog name is reachable from its upper-case form
	for name, spec := range catalog {
		if spec.category == CategoryPassthrough || !strings.EqualFold(strings.ToUpper(name), name) {
			continue
		}
		if got, ok := foldIndex()[foldKey(strings.ToUpper(name))]; !ok || got != name {
			t.Errorf("%s: %q", name, got)
		}
	}
}

func TestClassifyManyUnknownKeysIsCheap(t *testing.T) {
	var b strings.Builder
	b.WriteString("{")
	for i := 0; i < 50000; i++ {
		if i > 0 {
			b.WriteString(",")
		}
		fmt.Fprintf(&b, `"k%d":1`, i)
	}
	b.WriteString("}")
	start := time.Now()
	if _, err := Classify([]byte(b.String()), EndpointChat); err != nil {
		t.Fatal(err)
	}
	if d := time.Since(start); d > time.Second { // order-of-magnitude bound (was a catalog scan per key)
		t.Errorf("50k unknown keys: %v", d)
	}
}

// An Anthropic client tool with no type (the common /v1/messages shape) is a
// function tool on its own, not only next to a custom one.
func TestClassifyUntypedAnthropicTool(t *testing.T) {
	c := values(t, `{"model":"m","messages":[],"max_tokens":16,"tools":[{"name":"f","description":"d","input_schema":{"type":"object"}}]}`, EndpointMessages)
	if !has(c, "tools", "function") || has(c, "tools", ClassUnknown) || has(c, "tools", "custom") {
		t.Errorf("untyped Anthropic tool: %+v", c.Values)
	}
}

// The strings "true" / "false" are never the boolean classes: a template
// reads "false" as true (thinking stays on, and is charged), a typed
// upstream refuses it. Only JSON booleans switch thinking.
func TestClassifyBooleanSpellings(t *testing.T) {
	for _, body := range []string{
		`{"enable_thinking":"false"}`,
		`{"enable_thinking":"true"}`,
		`{"chat_template_kwargs":{"enable_thinking":"false"}}`,
		`{"chat_template_kwargs":{"thinking":"false"}}`,
	} {
		c := values(t, body, EndpointChat)
		if len(c.Values) != 1 || c.Values[0].Class != ClassUnknown {
			t.Errorf("%s: %+v, want one value of class ?", body, c.Values)
		}
	}
	c := values(t, `{"enable_thinking":false,"chat_template_kwargs":{"thinking":false}}`, EndpointChat)
	if !has(c, "enable_thinking", "false") || !has(c, "chat_template_kwargs.thinking", "false") {
		t.Errorf("JSON booleans: %+v", c.Values)
	}
}

// Legacy function_call: "none" / "auto" or {"name": ...}; anything else is
// no spelling we know.
func TestClassifyFunctionCall(t *testing.T) {
	cases := map[string]string{
		`{"function_call":{"name":"f"}}`: "function",
		`{"function_call":"auto"}`:       "auto",
		`{"function_call":"none"}`:       "none",
		`{"function_call":"function"}`:   ClassUnknown,
		`{"function_call":5}`:            ClassUnknown,
		`{"function_call":{}}`:           ClassUnknown,
		`{"function_call":{"name":5}}`:   ClassUnknown,
		`{"function_call":[]}`:           ClassUnknown,
	}
	for body, want := range cases {
		c := values(t, body, EndpointChat)
		if !has(c, "function_call", want) {
			t.Errorf("%s: %+v, want class %q", body, c.Values, want)
		}
	}
}

// The verdicts depend on the rows passed (D10): a row avoided because an
// excluded row fits is servable (truncated) once planned alone. The router
// plans again over the rows its filters keep; this pins why.
func TestPlanDependsOnRowSet(t *testing.T) {
	rs := mustParse(t, bundle(1, "",
		`{"identity":"a","model":"m","params":{"max_tokens":{"limits":{"max":8000}}}},
		 {"identity":"b","model":"m","params":{"max_tokens":{"limits":{"max":100000}}}}`))
	a, b := RowKey{Identity: "a", Model: "m"}, RowKey{Identity: "b", Model: "m"}
	body := []byte(`{"max_tokens":50000}`)
	full, err := Plan(rs, body, EndpointChat, []RowKey{a, b}, PlanOptions{})
	if err != nil || full.Rows[0].Servable || !full.Rows[1].Servable {
		t.Fatalf("full set: a should be avoided while b fits: %+v %v", full.Rows, err)
	}
	kept, err := Plan(rs, body, EndpointChat, []RowKey{a}, PlanOptions{})
	if err != nil || !kept.Rows[0].Servable || kept.Rows[0].TruncateTo != 8000 {
		t.Fatalf("kept a alone: should be truncated to 8000 and served: %+v %v", kept.Rows, err)
	}
}

// Anthropic tool_choice {"type":"none"} is the none class.
func TestClassifyMessagesToolChoiceNone(t *testing.T) {
	c := values(t, `{"model":"m","messages":[],"max_tokens":16,"tool_choice":{"type":"none"}}`, EndpointMessages)
	if !has(c, "tool_choice", "none") {
		t.Errorf("%+v", c.Values)
	}
}

// With two cap spellings the largest must fit under a row's max, whichever
// comes first in the body or the classification.
func TestPlanLargestCapSpellingDecides(t *testing.T) {
	rs := mustParse(t, bundle(1, "", `{"identity":"a","model":"m","params":{"max_tokens":{"limits":{"max":5000}}}}`))
	row := RowKey{Identity: "a", Model: "m"}
	for _, body := range []string{`{"max_completion_tokens":1000,"max_tokens":8000}`, `{"max_tokens":8000,"max_completion_tokens":1000}`, `{"max_tokens":1000,"max_completion_tokens":8000}`} {
		p, err := Plan(rs, []byte(body), EndpointChat, []RowKey{row}, PlanOptions{})
		if err != nil || !p.Rows[0].Servable || p.Rows[0].TruncateTo != 5000 {
			t.Errorf("%s: %+v %v, want truncated to 5000", body, p.Rows, err)
		}
	}
}

// No cap sent: the cap an enforcing caller injects must exceed the thinking
// budget; equal leaves no room.
func TestPlanInjectedCapMustExceedBudget(t *testing.T) {
	rs := mustParse(t, bundle(1, "", `{"identity":"a","model":"m","params":{"thinking.type":{"enabled":"supported"},"thinking.budget_tokens":"supported","max_tokens":{"limits":{"max":5119}}}},{"identity":"b","model":"m","params":{"thinking.type":{"enabled":"supported"},"thinking.budget_tokens":"supported","max_tokens":{"limits":{"max":5120}}}}`))
	a, b := RowKey{Identity: "a", Model: "m"}, RowKey{Identity: "b", Model: "m"}
	p, err := Plan(rs, []byte(`{"messages":[],"thinking":{"type":"enabled","budget_tokens":4096}}`), EndpointMessages, []RowKey{a, b}, PlanOptions{})
	if err != nil || p.Rows[0].Servable || !p.Rows[1].Servable {
		t.Errorf("injected cap must leave AnswerRoom above the budget: %+v %v", p.Rows, err)
	}
	// the decision names the budget: the request sent no cap
	last := p.Rows[0].Decisions[len(p.Rows[0].Decisions)-1]
	if last.Do != Avoid || last.Value.Param != "thinking.budget_tokens" {
		t.Errorf("want the budget avoided, got %+v", last)
	}
}

// No rows: an empty plan and no error (the caller has nothing to route to).
func TestPlanNoRows(t *testing.T) {
	p, err := Plan(nil, []byte(`{"n":2}`), EndpointChat, nil, PlanOptions{})
	if err != nil || len(p.Rows) != 0 {
		t.Errorf("%+v %v", p, err)
	}
}

// Invalid values upstreams refuse anyway are still not read as a known
// class: n 0, an empty function name.
func TestClassifyInvalidValues(t *testing.T) {
	if c := values(t, `{"n":0}`, EndpointChat); has(c, "n", ClassPresent) == false && len(c.Values) == 0 {
		t.Errorf("n 0 left out as a no-op: %+v", c.Values)
	}
	if c := values(t, `{"function_call":{"name":""}}`, EndpointChat); !has(c, "function_call", ClassUnknown) {
		t.Errorf("empty function name: %+v", c.Values)
	}
}

// NoRule marks an avoid that only the lack of a rule causes; verdicts and
// limit checks do not set it.
func TestDecisionNoRule(t *testing.T) {
	rs := mustParse(t, bundle(1, "", `{"identity":"a","model":"m","params":{"stop":"rejected","max_tokens":{"limits":{"max":100}}}}`))
	p, _ := Plan(rs, []byte(`{"stop":["x"],"n":2,"max_tokens":500,"temperature":0.1}`), EndpointChat, []RowKey{{Identity: "a", Model: "m"}}, PlanOptions{})
	got := map[string]bool{}
	for _, d := range p.Rows[0].Decisions {
		if d.Do == Avoid || d.Do == Drop {
			got[d.Param] = d.NoRule
		}
	}
	if !got["n"] || got["stop"] || got["max_tokens"] {
		t.Errorf("NoRule by param: %v (want n only)", got)
	}
	if _, ok := got["temperature"]; ok {
		t.Errorf("an unknown drop-class value is forwarded: %v", got)
	}
}

// The cap must stay above the thinking budget only where the budget reaches
// the upstream as a budget: a row that translates it to a level, or a
// request that turns thinking off, can be truncated below it (Claude Code:
// max_tokens 32000, budget 31999, to a row capped at 8192).
func TestPlanBudgetRoomOnlyWhereBudgetReachesUpstream(t *testing.T) {
	rs := mustParse(t, bundle(1, "",
		`{"identity":"lvl","model":"m","params":{"thinking.type":{"enabled":"supported","disabled":"supported"},"thinking.budget_tokens":"translate:reasoning_effort","max_tokens":{"limits":{"max":8192}}}},
		 {"identity":"bud","model":"m","params":{"thinking.type":{"enabled":"supported","disabled":"supported"},"thinking.budget_tokens":"supported","max_tokens":{"limits":{"max":8192}}}}`))
	lvl, bud := RowKey{Identity: "lvl", Model: "m"}, RowKey{Identity: "bud", Model: "m"}
	body := []byte(`{"messages":[],"max_tokens":32000,"thinking":{"type":"enabled","budget_tokens":31999}}`)
	p, err := Plan(rs, body, EndpointMessages, []RowKey{lvl, bud}, PlanOptions{})
	if err != nil || !p.Rows[0].Servable || p.Rows[0].TruncateTo != 8192 || p.Rows[1].Servable {
		t.Errorf("translating row truncated and served, budget row avoided: %+v %v", p.Rows, err)
	}
	// No cap sent: the injected cap needs room only on the budget row.
	p, err = Plan(rs, []byte(`{"messages":[],"thinking":{"type":"enabled","budget_tokens":9000}}`), EndpointMessages, []RowKey{lvl, bud}, PlanOptions{})
	if err != nil || !p.Rows[0].Servable || p.Rows[1].Servable {
		t.Errorf("no cap sent: %+v %v", p.Rows, err)
	}
	// Thinking off: no budget takes effect anywhere.
	p, err = Plan(rs, []byte(`{"messages":[],"max_tokens":32000,"thinking":{"type":"disabled","budget_tokens":31999}}`), EndpointMessages, []RowKey{bud}, PlanOptions{})
	if err != nil || !p.Rows[0].Servable || p.Rows[0].TruncateTo != 8192 {
		t.Errorf("thinking off: %+v %v", p.Rows, err)
	}
}

// Empty lists and objects are no-ops however they are spaced.
func TestClassifySpacedEmpties(t *testing.T) {
	for _, body := range []string{`{"stop":[ ]}`, "{\"stop\":[\n]}", `{"functions":[ ]}`, `{"logit_bias":{ }}`} {
		if c := values(t, body, EndpointChat); len(c.Values) != 0 {
			t.Errorf("%s: %+v", body, c.Values)
		}
	}
	if c := values(t, "{\"stop_sequences\":[\n]}", EndpointMessages); len(c.Values) != 0 {
		t.Errorf("stop_sequences: %+v", c.Values)
	}
	if c := values(t, `{"web_search_options":{ }}`, EndpointChat); len(c.Values) == 0 {
		t.Error("an empty options object turns its feature on: judged")
	}
}

// D10 across rows: a row that fits the cap but cannot serve the request for
// another reason does not count as fitting; the servable small-cap row is
// truncated.
func TestPlanFitOnlyCountsServableRows(t *testing.T) {
	rs := mustParse(t, bundle(1, "",
		`{"identity":"big","model":"m","params":{"tools":{"function":"rejected"},"max_tokens":{"limits":{"max":100000}}}},
		 {"identity":"small","model":"m","params":{"tools":{"function":"supported"},"max_tokens":{"limits":{"max":4000}}}}`))
	p, err := Plan(rs, []byte(`{"max_tokens":50000,"tools":[{"type":"function","function":{"name":"f"}}]}`), EndpointChat,
		[]RowKey{{Identity: "big", Model: "m"}, {Identity: "small", Model: "m"}}, PlanOptions{})
	if err != nil || p.Rows[0].Servable || !p.Rows[1].Servable || p.Rows[1].TruncateTo != 4000 {
		t.Errorf("%+v %v", p.Rows, err)
	}
}

// Passthrough fields are never refused, in any case spelling.
func TestClassifyPassthroughCaseVariants(t *testing.T) {
	c := values(t, `{"User":"u","Metadata":{"a":1},"Store":true}`, EndpointChat)
	for _, v := range c.Values {
		if v.Class == ClassUnknown {
			t.Errorf("passthrough variant refused: %+v", c.Values)
		}
	}
}

// NoRule on the require_parameters path of a drop-class value.
func TestDecisionNoRuleRequireParameters(t *testing.T) {
	p, _ := Plan(nil, []byte(`{"temperature":0.2}`), EndpointChat, []RowKey{{Identity: "a", Model: "m"}}, PlanOptions{RequireParameters: true})
	if d := p.Rows[0].Decisions[0]; d.Do != Avoid || !d.NoRule {
		t.Errorf("%+v", d)
	}
}

// Client-reachable classification paths pinned one by one.
func TestClassifyReachablePaths(t *testing.T) {
	// MiniMax sends reasoning_split:false (off by default): asks for nothing.
	if c := values(t, `{"reasoning_split":false}`, EndpointChat); len(c.Values) != 0 {
		t.Errorf("reasoning_split false: %+v", c.Values)
	}
	// json_schema with strict null: not strict, not ambiguous.
	c := values(t, `{"response_format":{"type":"json_schema","json_schema":{"name":"x","strict":null,"schema":{}}}}`, EndpointChat)
	if !has(c, "response_format", "json_schema") {
		t.Errorf("strict null: %+v", c.Values)
	}
}

// The cap-room check follows the request's thinking-off spellings and the
// budget translations that keep it a budget.
func TestPlanBudgetRoomSpellings(t *testing.T) {
	capped := `"max_tokens":{"limits":{"max":8192}}`
	rs := mustParse(t, bundle(1, "",
		`{"identity":"kw","model":"m","params":{"thinking_budget":"translate:chat_template_kwargs","enable_thinking":{"true":"supported","false":"supported"},`+capped+`}},
		 {"identity":"off","model":"m","params":{"thinking_budget":"supported","chat_template_kwargs.enable_thinking":{"false":"supported"},"chat_template_kwargs.thinking":{"false":"supported"},"reasoning_effort":{"none":"supported"},"reasoning.effort":{"none":"supported"},`+capped+`}}`))
	kw, off := RowKey{Identity: "kw", Model: "m"}, RowKey{Identity: "off", Model: "m"}
	// thinking_budget moved into chat_template_kwargs is still a budget:
	// truncating to 8192 below 9000 leaves no room.
	p, _ := Plan(rs, []byte(`{"max_tokens":20000,"enable_thinking":true,"thinking_budget":9000}`), EndpointChat, []RowKey{kw}, PlanOptions{})
	if p.Rows[0].Servable {
		t.Errorf("chat_template_kwargs budget: %+v", p.Rows)
	}
	// Each thinking-off spelling lifts the room check.
	for _, offSpelling := range []string{`"chat_template_kwargs":{"enable_thinking":false}`, `"chat_template_kwargs":{"thinking":false}`, `"reasoning_effort":"none"`} {
		body := `{"max_tokens":20000,"thinking_budget":9000,` + offSpelling + `}`
		p, err := Plan(rs, []byte(body), EndpointChat, []RowKey{off}, PlanOptions{})
		if err != nil || !p.Rows[0].Servable || p.Rows[0].TruncateTo != 8192 {
			t.Errorf("%s: %+v %v", offSpelling, p.Rows, err)
		}
	}
	p, err := Plan(rs, []byte(`{"max_output_tokens":20000,"reasoning":{"effort":"none"}}`), EndpointResponses, []RowKey{off}, PlanOptions{})
	if err != nil || !p.Rows[0].Servable {
		t.Errorf("reasoning.effort none: %+v %v", p.Rows, err)
	}
}

// Budget limits apply only where the budget reaches the upstream as a
// budget: a row that takes a level is not refused for the budget's size.
func TestPlanBudgetLimitsOnlyWhereBudgetReachesUpstream(t *testing.T) {
	rs := mustParse(t, bundle(1, "",
		`{"identity":"lvl","model":"m","params":{"thinking.type":{"enabled":"supported"},"thinking.budget_tokens":{"present":"translate:reasoning_effort","limits":{"min":1024,"max":16000}}}},
		 {"identity":"bud","model":"m","params":{"thinking.type":{"enabled":"supported"},"thinking.budget_tokens":{"present":"supported","limits":{"min":1024,"max":16000}}}}`))
	p, _ := Plan(rs, []byte(`{"messages":[],"max_tokens":40000,"thinking":{"type":"enabled","budget_tokens":31999}}`), EndpointMessages,
		[]RowKey{{Identity: "lvl", Model: "m"}, {Identity: "bud", Model: "m"}}, PlanOptions{})
	if !p.Rows[0].Servable || p.Rows[1].Servable {
		t.Errorf("level row served, budget row refused over its max: %+v", p.Rows)
	}
}

// An endpoint other than chat / messages / responses is an error, not "no rules".
func TestPlanRefusesUnknownEndpoint(t *testing.T) {
	if _, err := Plan(nil, []byte(`{"temperature":1}`), "", []RowKey{{Identity: "a", Model: "m"}}, PlanOptions{}); !errors.Is(err, ErrEndpoint) {
		t.Errorf("empty endpoint: %v", err)
	}
	if _, err := Classify([]byte(`{}`), "completions"); !errors.Is(err, ErrEndpoint) {
		t.Errorf("unknown endpoint: %v", err)
	}
}

// String tool_choice modes on chat and Responses (the OpenAI SDK sends
// "required" routinely), MCP tools on every endpoint, and a
// disable_parallel_tool_use that is not a boolean.
func TestClassifyToolChoiceStringsAndMCP(t *testing.T) {
	for _, ep := range []Endpoint{EndpointChat, EndpointResponses} {
		for _, mode := range []string{"none", "auto", "required"} {
			if c := values(t, `{"tool_choice":"`+mode+`"}`, ep); !has(c, "tool_choice", mode) {
				t.Errorf("%s tool_choice %q: %+v", ep, mode, c.Values)
			}
		}
	}
	if c := values(t, `{"tools":[{"type":"mcp","server_label":"x","server_url":"https://example.com"}]}`, EndpointResponses); !has(c, "tools", "hosted") {
		t.Errorf("Responses mcp: %+v", c.Values)
	}
	if c := values(t, `{"model":"m","messages":[],"max_tokens":16,"tools":[{"type":"mcp_toolset","mcp_server_name":"x"}]}`, EndpointMessages); !has(c, "tools", "hosted") {
		t.Errorf("Messages mcp_toolset: %+v", c.Values)
	}
	for body, want := range map[string]string{
		`{"tool_choice":{"type":"auto","disable_parallel_tool_use":true}}`:   ClassPresent,
		`{"tool_choice":{"type":"auto","disable_parallel_tool_use":"true"}}`: ClassUnknown,
		`{"tool_choice":{"type":"auto","disable_parallel_tool_use":1}}`:      ClassUnknown,
	} {
		if c := values(t, `{"model":"m","messages":[],"max_tokens":16,`+body[1:], EndpointMessages); !has(c, "parallel_tool_calls", want) {
			t.Errorf("%s: %+v", body, c.Values)
		}
	}
	for _, v := range []string{"false", "null"} {
		if c := values(t, `{"model":"m","messages":[],"max_tokens":16,"tool_choice":{"type":"auto","disable_parallel_tool_use":`+v+`}}`, EndpointMessages); has(c, "parallel_tool_calls", ClassPresent) || has(c, "parallel_tool_calls", ClassUnknown) {
			t.Errorf("%s asks for nothing: %+v", v, c.Values)
		}
	}
}

// Every classification branch a client can reach, one row each: tool types
// and hosted prefixes per endpoint, tool_choice spellings per endpoint,
// output formats, and the no-op values.
func TestClassifyEveryBranch(t *testing.T) {
	type tc struct {
		ep          Endpoint
		body        string
		param, want string // want "" means the body yields no value at all
	}
	cases := []tc{}
	// tools: client and freeform
	cases = append(cases,
		tc{EndpointChat, `{"tools":[{"type":"function","function":{"name":"f"}}]}`, "tools", "function"},
		tc{EndpointChat, `{"tools":[{"type":"custom","custom":{"name":"f"}}]}`, "tools", "custom"},
		tc{EndpointResponses, `{"tools":[{"type":"custom","name":"apply_patch"}]}`, "tools", "custom"},
		tc{EndpointResponses, `{"tools":[{"type":"local_shell"}]}`, "tools", "local_shell"},
		tc{EndpointChat, `{"tools":[{"type":"local_shell"}]}`, "tools", ClassUnknown},
		tc{EndpointMessages, `{"tools":[{"name":"f","input_schema":{}}]}`, "tools", "function"},
		tc{EndpointMessages, `{"tools":[{"type":"custom","name":"f","input_schema":{}}]}`, "tools", "function"},
		tc{EndpointMessages, `{"tools":[null]}`, "tools", ClassUnknown},
		tc{EndpointMessages, `{"tools":[{"type":"bash_20250124","name":"bash"}]}`, "tools", ClassUnknown},
		tc{EndpointResponses, `{"tools":[{"type":"computer_use_preview"}]}`, "tools", ClassUnknown},
	)
	for _, p := range []string{"web_search", "file_search", "code_interpreter", "image_generation", "mcp", "code_execution", "web_fetch", "tool_search_tool"} {
		cases = append(cases, tc{EndpointResponses, `{"tools":[{"type":"` + p + `_x"}]}`, "tools", "hosted"},
			tc{EndpointMessages, `{"tools":[{"type":"` + p + `_20250101","name":"n"}]}`, "tools", "hosted"})
	}
	// tool_choice: strings on chat / Responses, objects per endpoint
	for _, ep := range []Endpoint{EndpointChat, EndpointResponses} {
		for _, m := range []string{"none", "auto", "required"} {
			cases = append(cases, tc{ep, `{"tool_choice":"` + m + `"}`, "tool_choice", m})
		}
		cases = append(cases, tc{ep, `{"tool_choice":"any"}`, "tool_choice", ClassUnknown},
			tc{ep, `{"tool_choice":{"type":"function","function":{"name":"f"}}}`, "tool_choice", "function"},
			tc{ep, `{"tool_choice":{"type":"tool","name":"f"}}`, "tool_choice", ClassUnknown},
			tc{ep, `{"tool_choice":{"type":"allowed_tools"}}`, "tool_choice", ClassUnknown})
	}
	cases = append(cases,
		tc{EndpointMessages, `{"tool_choice":{"type":"tool","name":"f"}}`, "tool_choice", "function"},
		tc{EndpointMessages, `{"tool_choice":{"type":"any"}}`, "tool_choice", "required"},
		tc{EndpointMessages, `{"tool_choice":{"type":"auto"}}`, "tool_choice", "auto"},
		tc{EndpointMessages, `{"tool_choice":{"type":"none"}}`, "tool_choice", "none"},
		tc{EndpointMessages, `{"tool_choice":"auto"}`, "tool_choice", ClassUnknown},
		tc{EndpointChat, `{"tool_choice":5}`, "tool_choice", ClassUnknown},
		tc{EndpointChat, `{"tool_choice":{"type":"auto","disable_parallel_tool_use":true}}`, "parallel_tool_calls", ""},
	)
	// output formats
	cases = append(cases,
		tc{EndpointChat, `{"response_format":{"type":"json_object"}}`, "response_format", "json_object"},
		tc{EndpointChat, `{"response_format":{"type":"json_schema","json_schema":{"name":"x","schema":{}}}}`, "response_format", "json_schema"},
		tc{EndpointChat, `{"response_format":{"type":"json_schema","json_schema":{"name":"x","strict":true,"schema":{}}}}`, "response_format", "json_schema_strict"},
		tc{EndpointChat, `{"response_format":{"type":"json_schema","json_schema":"x"}}`, "response_format", ClassUnknown},
		tc{EndpointChat, `{"response_format":"json"}`, "response_format", ClassUnknown},
		tc{EndpointChat, `{"response_format":{"type":"text"}}`, "response_format", ""},
		tc{EndpointResponses, `{"text":{"format":{"type":"json_schema","strict":true,"schema":{}}}}`, "text.format", "json_schema_strict"},
		tc{EndpointMessages, `{"output_config":{"format":{"type":"json_schema","schema":{}}}}`, "output_config.format", "json_schema_strict"},
	)
	// no-ops: values that ask for nothing
	for _, b := range []string{`{"logprobs":false}`, `{"enable_search":false}`, `{"reasoning_split":false}`, `{"preserve_thinking":false}`,
		`{"chat_template_kwargs":{"preserve_thinking":false}}`, `{"chat_template_kwargs":{"clear_thinking":true}}`,
		`{"parallel_tool_calls":true}`, `{"top_logprobs":0}`, `{"n":1}`, `{"stop":null}`, `{"stop":[]}`, `{"logit_bias":{}}`} {
		cases = append(cases, tc{EndpointChat, b, "", ""})
	}
	cases = append(cases, tc{EndpointMessages, `{"thinking":{"type":"enabled","budget_tokens":2048,"clear_thinking":true}}`, "thinking.clear_thinking", ""})
	for _, c := range cases {
		cl := values(t, c.body, c.ep)
		switch {
		case c.param == "" && c.want == "":
			if len(cl.Values) != 0 {
				t.Errorf("%s %s: want no values, got %+v", c.ep, c.body, cl.Values)
			}
		case c.want == "":
			for _, v := range cl.Values {
				if v.Param == c.param {
					t.Errorf("%s %s: want no %s, got %+v", c.ep, c.body, c.param, cl.Values)
				}
			}
		default:
			if !has(cl, c.param, c.want) {
				t.Errorf("%s %s: want %s=%s, got %+v", c.ep, c.body, c.param, c.want, cl.Values)
			}
		}
	}
}

// Each thinking-off spelling lifts the budget-room check (the budget takes no
// effect): the row is truncated below the budget instead of avoided.
func TestPlanEveryThinkingOffSpelling(t *testing.T) {
	rs := mustParse(t, bundle(1, "",
		`{"identity":"a","model":"m","params":{"thinking_budget":"supported","enable_thinking":{"false":"supported"},"chat_template_kwargs.enable_thinking":{"false":"supported"},"chat_template_kwargs.thinking":{"false":"supported"},"chat_template_kwargs.reasoning_effort":{"none":"supported"},"reasoning_effort":{"none":"supported"},"reasoning.effort":{"none":"supported"},"max_tokens":{"limits":{"max":8192}}}}`))
	row := RowKey{Identity: "a", Model: "m"}
	for _, c := range []struct {
		ep  Endpoint
		off string
		cap string
	}{
		{EndpointChat, `"enable_thinking":false`, "max_tokens"},
		{EndpointChat, `"chat_template_kwargs":{"enable_thinking":false}`, "max_tokens"},
		{EndpointChat, `"chat_template_kwargs":{"thinking":false}`, "max_tokens"},
		{EndpointChat, `"chat_template_kwargs":{"reasoning_effort":"none"}`, "max_tokens"},
		{EndpointChat, `"reasoning_effort":"none"`, "max_tokens"},
		{EndpointResponses, `"reasoning":{"effort":"none"}`, "max_output_tokens"},
	} {
		body := `{"` + c.cap + `":20000,"thinking_budget":9000,` + c.off + `}`
		p, err := Plan(rs, []byte(body), c.ep, []RowKey{row}, PlanOptions{})
		if err != nil || !p.Rows[0].Servable || p.Rows[0].TruncateTo != 8192 {
			t.Errorf("%s %s: %+v %v", c.ep, c.off, p.Rows, err)
		}
	}
	// and with thinking on, the same budget avoids the row; minimal is a
	// level, not thinking off
	rs = mustParse(t, bundle(1, "",
		`{"identity":"a","model":"m","params":{"thinking_budget":"supported","reasoning_effort":{"minimal":"supported"},"reasoning.effort":{"minimal":"supported"},"max_tokens":{"limits":{"max":8192}}}}`))
	for _, c := range []struct {
		ep   Endpoint
		body string
	}{
		{EndpointChat, `{"max_tokens":20000,"thinking_budget":9000}`},
		{EndpointChat, `{"max_tokens":20000,"thinking_budget":9000,"reasoning_effort":"minimal"}`},
		{EndpointResponses, `{"max_output_tokens":20000,"thinking_budget":9000,"reasoning":{"effort":"minimal"}}`},
	} {
		p, _ := Plan(rs, []byte(c.body), c.ep, []RowKey{row}, PlanOptions{})
		if p.Rows[0].Servable {
			t.Errorf("thinking on, %s: %+v", c.body, p.Rows)
		}
	}
}

// R6 gaps: every cap spelling meets the row's min; budgets and caps that are
// not whole non-negative numbers are ?; switches sent as anything but their
// no-op are judged; unknown fields are listed in a stable order; an unknown
// function_call mode is ?.
func TestPlanAndClassifyRoundSixGaps(t *testing.T) {
	rs := mustParse(t, bundle(1, "", `{"identity":"a","model":"m","params":{"max_tokens":{"limits":{"min":16,"max":100000}}}}`))
	p, _ := Plan(rs, []byte(`{"max_completion_tokens":20000,"max_tokens":10}`), EndpointChat, []RowKey{{Identity: "a", Model: "m"}}, PlanOptions{})
	if p.Rows[0].Servable {
		t.Errorf("max_tokens 10 below min 16 must avoid, whatever the larger spelling: %+v", p.Rows)
	}
	for _, b := range []string{`{"thinking":{"type":"enabled","budget_tokens":-1}}`, `{"thinking":{"type":"enabled","budget_tokens":"2048"}}`} {
		if c := values(t, b, EndpointMessages); !has(c, "thinking.budget_tokens", ClassUnknown) {
			t.Errorf("%s: %+v", b, c.Values)
		}
	}
	for _, b := range []string{`{"logprobs":0}`, `{"enable_search":"false"}`, `{"logprobs":true}`} {
		if c := values(t, b, EndpointChat); len(c.Values) == 0 {
			t.Errorf("%s asks for something: %+v", b, c.Values)
		}
	}
	c := values(t, `{"zeta":1,"alpha":2,"mid":3}`, EndpointChat)
	if !reflect.DeepEqual(c.Unknown, []string{"alpha", "mid", "zeta"}) {
		t.Errorf("unknown fields not sorted: %v", c.Unknown)
	}
	if c := values(t, `{"function_call":"required"}`, EndpointChat); !has(c, "function_call", ClassUnknown) {
		t.Errorf("function_call required: %+v", c.Values)
	}
	for _, b := range []string{`{"max_tokens":1e400}`, `{"max_tokens":-1e400}`} {
		c := values(t, b, EndpointChat)
		if b == `{"max_tokens":1e400}` && !has(c, "max_tokens", ClassPresent) {
			t.Errorf("%s: a huge cap is a cap above every limit: %+v", b, c.Values)
		}
		if b == `{"max_tokens":-1e400}` && !has(c, "max_tokens", ClassUnknown) {
			t.Errorf("%s: %+v", b, c.Values)
		}
	}
}

func TestPlanRoundSevenGaps(t *testing.T) {
	one := []RowKey{{Identity: "a", Model: "m"}}
	// A min-only limit leaves every cap at or above the min servable.
	rs := mustParse(t, bundle(1, "", `{"identity":"a","model":"m","params":{"max_tokens":{"limits":{"min":16}}}}`))
	p, err := Plan(rs, []byte(`{"max_tokens":100}`), EndpointChat, one, PlanOptions{})
	if err != nil || !p.Rows[0].Servable || p.Rows[0].TruncateTo != 0 {
		t.Errorf("min-only row must serve a cap above its min: %v %+v", err, p.Rows)
	}
	// A row that avoids the same (param, class) twice counts once: the 400
	// names the value every row avoids, not the one only row a avoids twice.
	rs = mustParse(t, bundle(1, "",
		`{"identity":"a","model":"m","params":{"max_tokens":{"present":"rejected","limits":{"min":100}},"n":"rejected"}},`+
			`{"identity":"b","model":"m","params":{"max_tokens":"supported","n":"rejected"}}`))
	_, err = Plan(rs, []byte(`{"max_tokens":10,"n":2}`), EndpointChat, []RowKey{{Identity: "a", Model: "m"}, {Identity: "b", Model: "m"}}, PlanOptions{})
	var re *RejectError
	if !errors.As(err, &re) || re.Param != "n" {
		t.Errorf("want RejectError naming n, got %v", err)
	}
	// 0 is a count, not a malformed cap or budget.
	if c := values(t, `{"max_tokens":0}`, EndpointChat); !has(c, "max_tokens", ClassPresent) {
		t.Errorf("max_tokens 0: %+v", c.Values)
	}
	if c := values(t, `{"thinking":{"type":"enabled","budget_tokens":0}}`, EndpointMessages); !has(c, "thinking.budget_tokens", ClassPresent) {
		t.Errorf("budget_tokens 0: %+v", c.Values)
	}
	// OpenAI's function spelling is not an Anthropic one.
	for _, b := range []string{`{"tool_choice":{"type":"function","function":{"name":"f"}}}`} {
		if c := values(t, b, EndpointMessages); !has(c, "tool_choice", ClassUnknown) {
			t.Errorf("messages %s: %+v", b, c.Values)
		}
		if c := values(t, b, EndpointChat); !has(c, "tool_choice", "function") {
			t.Errorf("chat %s: %+v", b, c.Values)
		}
	}
	b := `{"tools":[{"type":"function","function":{"name":"f"}}]}`
	if c := values(t, b, EndpointMessages); !has(c, "tools", ClassUnknown) {
		t.Errorf("messages %s: %+v", b, c.Values)
	}
	if c := values(t, b, EndpointChat); !has(c, "tools", "function") {
		t.Errorf("chat %s: %+v", b, c.Values)
	}
}

func TestPlanRoundEightGaps(t *testing.T) {
	one := []RowKey{{Identity: "a", Model: "m"}}
	// a min-only limit with no cap sent: nothing to check, the row serves
	rs := mustParse(t, bundle(1, "", `{"identity":"a","model":"m","params":{"max_tokens":{"limits":{"min":16}}}}`))
	if p, err := Plan(rs, []byte(`{"messages":[]}`), EndpointChat, one, PlanOptions{}); err != nil || !p.Rows[0].Servable {
		t.Errorf("min-only row, no cap sent: %v %+v", err, p.Rows)
	}
	// no value every row avoids: the 400 names the first row's first
	rs = mustParse(t, bundle(1, "",
		`{"identity":"a","model":"m","params":{"n":"rejected","logprobs":"supported"}},`+
			`{"identity":"b","model":"m","params":{"n":"supported","logprobs":"rejected"}}`))
	_, err := Plan(rs, []byte(`{"n":2,"logprobs":true}`), EndpointChat, []RowKey{{Identity: "a", Model: "m"}, {Identity: "b", Model: "m"}}, PlanOptions{})
	var re *RejectError
	if !errors.As(err, &re) || re.Param != "n" || re.Reason == "" {
		t.Errorf("want RejectError naming n with a reason, got %#v", err)
	}
}

func TestPlanRoundNineGaps(t *testing.T) {
	// another endpoint's cap spelling is no cap: ?, and never the cap D10 checks
	for _, c := range []struct {
		ep    Endpoint
		param string
	}{
		{EndpointChat, "max_output_tokens"},
		{EndpointMessages, "max_completion_tokens"},
		{EndpointMessages, "max_output_tokens"},
		{EndpointResponses, "max_tokens"},
		{EndpointResponses, "max_completion_tokens"},
	} {
		if v := values(t, `{"`+c.param+`":200000}`, c.ep); !has(v, c.param, ClassUnknown) {
			t.Errorf("%s %s: %+v", c.ep, c.param, v.Values)
		}
	}
	for _, c := range []struct {
		ep    Endpoint
		param string
	}{{EndpointChat, "max_tokens"}, {EndpointChat, "max_completion_tokens"}, {EndpointMessages, "max_tokens"}, {EndpointResponses, "max_output_tokens"}} {
		if v := values(t, `{"`+c.param+`":200}`, c.ep); !has(v, c.param, ClassPresent) {
			t.Errorf("own spelling %s %s: %+v", c.ep, c.param, v.Values)
		}
	}
	rs := mustParse(t, bundle(1, "", `{"identity":"a","model":"m","params":{"max_tokens":{"limits":{"max":8192}}}},`+
		`{"identity":"b","model":"m","params":{"max_tokens":{"limits":{"max":16000}}}}`))
	ab := []RowKey{{Identity: "a", Model: "m"}, {Identity: "b", Model: "m"}}
	p, err := Plan(rs, []byte(`{"max_output_tokens":1000,"max_tokens":200000}`), EndpointResponses, ab, PlanOptions{})
	var re *RejectError
	if !errors.As(err, &re) || re.Param != "max_tokens" || re.Class != ClassUnknown {
		t.Errorf("foreign cap spelling refused as ?: %v", err)
	}
	for _, r := range p.Rows {
		if r.TruncateTo != 0 {
			t.Errorf("no truncation reported for a foreign spelling: %+v", r)
		}
	}
	// between_tools is thinking on: the budget checks still apply
	rs = mustParse(t, bundle(1, "", `{"identity":"a","model":"m","params":{"thinking.type":{"between_tools":"supported"},"thinking.budget_tokens":{"present":"supported","limits":{"max":4000}},"max_tokens":{"limits":{"max":8000}}}}`))
	one := []RowKey{{Identity: "a", Model: "m"}}
	if p, _ := Plan(rs, []byte(`{"max_tokens":20000,"thinking":{"type":"between_tools","budget_tokens":7500}}`), EndpointMessages, one, PlanOptions{}); p.Rows[0].Servable {
		t.Errorf("between_tools keeps the budget checks: %+v", p.Rows)
	}
	if p, _ := Plan(rs, []byte(`{"max_tokens":20000,"thinking":{"type":"between_tools","budget_tokens":3000}}`), EndpointMessages, one, PlanOptions{}); !p.Rows[0].Servable || p.Rows[0].TruncateTo != 8000 {
		t.Errorf("between_tools, a budget within limits and room: %+v", p.Rows)
	}
	// a rule that translates between_tools: Apply does not carry it out, so
	// the row is avoided (on every endpoint, under require_parameters too)
	rs = mustParse(t, bundle(1, "", `{"identity":"a","model":"m","params":{"thinking.type":{"between_tools":"translate:thinking"}}}`))
	for _, ep := range []Endpoint{EndpointMessages, EndpointChat, EndpointResponses} {
		for _, rp := range []bool{false, true} {
			p, _ := Plan(rs, []byte(`{"thinking":{"type":"between_tools"}}`), ep, one, PlanOptions{RequireParameters: rp})
			if p.Rows[0].Servable {
				t.Errorf("%s require=%v: a between_tools translation must avoid the row: %+v", ep, rp, p.Rows)
			}
		}
	}
	var btRe *RejectError
	if _, err := Plan(rs, []byte(`{"thinking":{"type":"between_tools"}}`), EndpointChat, one, PlanOptions{}); !errors.As(err, &btRe) ||
		btRe.Param != "thinking.type" || btRe.Class != "between_tools" || btRe.Reason != "the row cannot take it as sent" {
		t.Errorf("between_tools translation: reject %+v (%v)", btRe, err)
	}
	// next to it, a row that takes between_tools as sent stays servable
	rs = mustParse(t, bundle(1, "", `{"identity":"a","model":"m","params":{"thinking.type":{"between_tools":"translate:thinking"}}},`+
		`{"identity":"b","model":"m","params":{"thinking.type":{"between_tools":"supported"}}}`))
	two := []RowKey{{Identity: "a", Model: "m"}, {Identity: "b", Model: "m"}}
	if p, err := Plan(rs, []byte(`{"thinking":{"type":"between_tools"}}`), EndpointChat, two, PlanOptions{}); err != nil || p.Rows[0].Servable || !p.Rows[1].Servable {
		t.Errorf("translate row avoided, supported row kept: %+v (%v)", p.Rows, err)
	}
	// a member that only Unicode case folding equates (ſ folds to s) is a
	// variant a Go decoder may read instead
	if c := values(t, `{"response_format":{"type":"json_schema","json_schema":{"strict":true,"ſtrict":false}}}`, EndpointChat); !has(c, "response_format", ClassUnknown) {
		t.Errorf("Unicode case variant: %+v", c.Values)
	}
}

// Every limits check records why it avoided the row, and a single-row reject
// names the value that blocked.
func TestPlanLimitsReasons(t *testing.T) {
	one := []RowKey{{Identity: "a", Model: "m"}}
	for _, c := range []struct {
		name, rule, body string
		ep               Endpoint
		param, reason    string
	}{
		{"cap below min", `"max_tokens":{"limits":{"min":16}}`, `{"max_tokens":8}`, EndpointChat, "max_tokens", "below the row's minimum 16"},
		{"budget below min", `"thinking.type":{"enabled":"supported"},"thinking.budget_tokens":{"present":"supported","limits":{"min":1024}}`, `{"thinking":{"type":"enabled","budget_tokens":500}}`, EndpointMessages, "thinking.budget_tokens", "below the row's minimum thinking budget 1024"},
		{"budget above max", `"thinking.type":{"enabled":"supported"},"thinking.budget_tokens":{"present":"supported","limits":{"max":4000}}`, `{"thinking":{"type":"enabled","budget_tokens":5000}}`, EndpointMessages, "thinking.budget_tokens", "above the row's maximum thinking budget 4000"},
	} {
		rs := mustParse(t, bundle(1, "", `{"identity":"a","model":"m","params":{`+c.rule+`}}`))
		p, err := Plan(rs, []byte(c.body), c.ep, one, PlanOptions{})
		var re *RejectError
		if !errors.As(err, &re) || re.Param != c.param || re.Reason != c.reason {
			t.Errorf("%s: want RejectError %s %q, got %v", c.name, c.param, c.reason, err)
			continue
		}
		last := p.Rows[0].Decisions[len(p.Rows[0].Decisions)-1]
		if last.Do != Avoid || last.Param != c.param || last.Reason != c.reason {
			t.Errorf("%s: decision %+v", c.name, last)
		}
	}
	// limits that leave no cap (sites intersecting to min > max), cap sent or not
	both := `{"identity":"a","model":"m","site":"x","params":{"max_tokens":{"limits":{"min":100}}}},` +
		`{"identity":"a","model":"m","site":"y","params":{"max_tokens":{"limits":{"max":50}}}}`
	rs := mustParse(t, bundle(1, "", both))
	for _, body := range []string{`{"messages":[]}`, `{"max_tokens":70}`} {
		_, err := Plan(rs, []byte(body), EndpointChat, one, PlanOptions{})
		var re *RejectError
		if !errors.As(err, &re) || re.Param != "max_tokens" || !strings.Contains(re.Reason, "leave no cap") {
			t.Errorf("%s: want max_tokens limits leave no cap, got %v", body, err)
		}
	}
	// "another row fits": the avoided row says so
	rs = mustParse(t, bundle(1, "", `{"identity":"a","model":"m","params":{"max_tokens":{"limits":{"max":1000}}}},`+
		`{"identity":"b","model":"m","params":{"max_tokens":{"limits":{"max":100000}}}}`))
	p, _ := Plan(rs, []byte(`{"max_tokens":5000}`), EndpointChat, []RowKey{{Identity: "a", Model: "m"}, {Identity: "b", Model: "m"}}, PlanOptions{})
	last := p.Rows[0].Decisions[len(p.Rows[0].Decisions)-1]
	if p.Rows[0].Servable || last.Do != Avoid || last.Param != "max_tokens" || !strings.Contains(last.Reason, "another row fits") {
		t.Errorf("another row fits: %+v", p.Rows[0])
	}
}

// A number, object or array for a class-valued parameter is ?.
func TestClassifyNonStringClassValues(t *testing.T) {
	for _, c := range []struct {
		body, param string
		ep          Endpoint
	}{
		{`{"reasoning_effort":5}`, "reasoning_effort", EndpointChat},
		{`{"chat_template_kwargs":{"enable_thinking":0}}`, "chat_template_kwargs.enable_thinking", EndpointChat},
		{`{"enable_thinking":{}}`, "enable_thinking", EndpointChat},
		{`{"thinking":{"type":{}}}`, "thinking.type", EndpointMessages},
		{`{"service_tier":["flex"]}`, "service_tier", EndpointChat},
	} {
		if v := values(t, c.body, c.ep); !has(v, c.param, ClassUnknown) {
			t.Errorf("%s: %+v", c.body, v.Values)
		}
	}
}

// Round 12 gaps: a tool whose type is null is an Anthropic client tool on
// /v1/messages; "standard_only" is Anthropic's spelling and ? elsewhere.
func TestClassifyRoundTwelveGaps(t *testing.T) {
	if c := values(t, `{"tools":[{"type":null,"name":"f","input_schema":{}}]}`, EndpointMessages); !has(c, "tools", "function") {
		t.Errorf("null type on messages: %+v", c.Values)
	}
	for _, ep := range []Endpoint{EndpointChat, EndpointResponses} {
		if c := values(t, `{"service_tier":"standard_only"}`, ep); !has(c, "service_tier", ClassUnknown) {
			t.Errorf("standard_only on %s: %+v", ep, c.Values)
		}
	}
}

// Round 13 gaps: truncated rows come largest cap first; limits with min ==
// max serve that one cap; null unknown fields and default values ask for
// nothing.
func TestPlanRoundThirteenGaps(t *testing.T) {
	rs := mustParse(t, bundle(1, "", `{"identity":"a","model":"m","params":{"max_tokens":{"limits":{"max":4096}}}},`+
		`{"identity":"b","model":"m","params":{"max_tokens":{"limits":{"max":65536}}}},`+
		`{"identity":"c","model":"m","params":{"max_tokens":{"limits":{"max":8192}}}}`))
	abc := []RowKey{{Identity: "a", Model: "m"}, {Identity: "b", Model: "m"}, {Identity: "c", Model: "m"}}
	p, err := Plan(rs, []byte(`{"max_tokens":100000}`), EndpointChat, abc, PlanOptions{})
	if err != nil || !reflect.DeepEqual(servable(p), []string{"b", "c", "a"}) {
		t.Errorf("truncated rows largest cap first: %v %v", servable(p), err)
	}
	if p, _ := Plan(rs, []byte(`{"max_tokens":1000}`), EndpointChat, abc, PlanOptions{}); !reflect.DeepEqual(servable(p), []string{"a", "b", "c"}) {
		t.Errorf("untruncated rows keep the order given: %v", servable(p))
	}
	one := []RowKey{{Identity: "a", Model: "m"}}
	eq := mustParse(t, bundle(1, "", `{"identity":"a","model":"m","params":{"max_tokens":{"limits":{"min":4096,"max":4096}}}}`))
	for _, body := range []string{`{"messages":[]}`, `{"max_tokens":4096}`, `{"max_tokens":9000}`} {
		if p, err := Plan(eq, []byte(body), EndpointChat, one, PlanOptions{}); err != nil || !p.Rows[0].Servable {
			t.Errorf("min == max, %s: %v %+v", body, err, p.Rows)
		}
	}
	sites := mustParse(t, bundle(1, "", `{"identity":"a","model":"m","site":"x","params":{"max_tokens":{"limits":{"min":1024}}}},`+
		`{"identity":"a","model":"m","site":"y","params":{"max_tokens":{"limits":{"max":1023}}}}`))
	for _, body := range []string{`{"messages":[]}`, `{"max_tokens":1023}`} {
		_, err := Plan(sites, []byte(body), EndpointChat, one, PlanOptions{})
		var re *RejectError
		if !errors.As(err, &re) || !strings.Contains(re.Reason, "leave no cap") {
			t.Errorf("min == max+1, %s: %v", body, err)
		}
	}
	c := values(t, `{"audio":null,"reasoning":{"foo":null},"truncation":"disabled","verbosity":"medium","text":{"verbosity":"medium"}}`, EndpointResponses)
	if len(c.Values) != 0 || len(c.Unknown) != 0 {
		t.Errorf("nothing asked for: %+v %v", c.Values, c.Unknown)
	}
	c = values(t, `{"audio":1,"truncation":"auto","verbosity":"low"}`, EndpointChat)
	if !reflect.DeepEqual(c.Unknown, []string{"audio"}) || !has(c, "truncation", ClassPresent) || !has(c, "verbosity", ClassPresent) {
		t.Errorf("asked for: %+v %v", c.Values, c.Unknown)
	}
}

// Mutation-campaign gaps in Classify: a null body, caps that are no count on
// every endpoint's own spelling, a cap past int64, json_schema null, an
// unknown format type, a non-boolean strict beside a valid inner one, and a
// tool type that only contains a hosted prefix.
func TestClassifyMutationGaps(t *testing.T) {
	for _, body := range []string{`null`, ` null `, `{} x`, `{}{}`} {
		if _, err := Classify([]byte(body), EndpointChat); !errors.Is(err, ErrNotObject) {
			t.Errorf("%q: %v, want ErrNotObject", body, err)
		}
	}
	for _, c := range []struct {
		body  string
		ep    Endpoint
		param string
	}{
		{`{"max_completion_tokens":"2048"}`, EndpointChat, "max_completion_tokens"},
		{`{"max_completion_tokens":-1}`, EndpointChat, "max_completion_tokens"},
		{`{"max_completion_tokens":1.5}`, EndpointChat, "max_completion_tokens"},
		{`{"max_tokens":"2048"}`, EndpointMessages, "max_tokens"},
		{`{"max_output_tokens":true}`, EndpointResponses, "max_output_tokens"},
		{`{"thinking_budget":"100"}`, EndpointChat, "thinking_budget"},
		{`{"chat_template_kwargs":{"thinking_budget":-5}}`, EndpointChat, "chat_template_kwargs.thinking_budget"},
		{`{"thinking":{"type":"enabled","budget_tokens":"2048"}}`, EndpointMessages, "thinking.budget_tokens"},
	} {
		v := values(t, c.body, c.ep)
		if !has(v, c.param, ClassUnknown) || has(v, c.param, ClassPresent) {
			t.Errorf("%s on %s: %+v, want %s ?", c.body, c.ep, v.Values, c.param)
		}
	}
	// a whole number past int64 is above every limit, not a negative count
	// (int64(float64(1<<63)) is implementation-defined)
	for _, n := range []string{"9223372036854775808", "9223372036854775808.0", "1e30"} {
		v := values(t, `{"max_tokens":`+n+`}`, EndpointChat)
		want := []Value{{Param: "max_tokens", Class: ClassPresent, Number: 1<<63 - 1, HasNumber: true}}
		if !reflect.DeepEqual(v.Values, want) {
			t.Errorf("max_tokens %s: %+v", n, v.Values)
		}
	}
	// top_logprobs "0" is no count: ?, not taken for the default 0
	if v := values(t, `{"top_logprobs":"0"}`, EndpointChat); !has(v, "top_logprobs", ClassUnknown) {
		t.Errorf(`top_logprobs "0": %+v`, v.Values)
	}
	for _, c := range []struct {
		body, param, class string
		ep                 Endpoint
	}{
		// an Anthropic tool_choice without disable_parallel_tool_use says
		// nothing about parallel tool calls
		{`{"tool_choice":{"type":"auto"}}`, "tool_choice", "auto", EndpointMessages},
		{`{"tool_choice":{"type":"tool","name":"f"}}`, "tool_choice", "function", EndpointMessages},
		// json_schema null counts as not sent: a plain (non-strict) json_schema
		{`{"response_format":{"type":"json_schema","json_schema":null}}`, "response_format", "json_schema", EndpointChat},
		// a format type nobody defines
		{`{"response_format":{"type":"xml"}}`, "response_format", ClassUnknown, EndpointChat},
		{`{"text":{"format":{"type":"xml","strict":true}}}`, "text.format", ClassUnknown, EndpointResponses},
		// a non-boolean strict at the top stays ? however the inner one reads
		{`{"response_format":{"type":"json_schema","strict":"yes","json_schema":{"name":"x","strict":true}}}`, "response_format", ClassUnknown, EndpointChat},
		{`{"response_format":{"type":"json_schema","strict":"yes","json_schema":{"name":"x","strict":false}}}`, "response_format", ClassUnknown, EndpointChat},
		// a hosted prefix must start the type
		{`{"tools":[{"type":"my_web_search"}]}`, "tools", ClassUnknown, EndpointResponses},
		{`{"tools":[{"type":"x_mcp"}]}`, "tools", ClassUnknown, EndpointMessages},
	} {
		v := values(t, c.body, c.ep)
		if want := []Value{{Param: c.param, Class: c.class}}; !reflect.DeepEqual(v.Values, want) {
			t.Errorf("%s: %+v, want %+v", c.body, v.Values, want)
		}
	}
}

// Mutation-campaign gaps in Decide: the category a decision reports, values
// handled apart from their parameter (CategoryOfValue), and the parameters
// Decide never judges.
func TestDecideMutationGaps(t *testing.T) {
	rr := rowRules(t, `{"identity":"a","model":"m","params":{
		"temperature":"ignored","tool_choice":{"auto":"rejected","required":"rejected"},
		"thinking.display":{"summarized":"ignored","omitted":"ignored"}}}`)
	for _, c := range []struct {
		v    Value
		do   Disposition
		cat  Category
		kind StatusKind
	}{
		{Value{Param: "temperature", Class: ClassPresent}, Drop, CategoryDrop, StatusIgnored},
		{Value{Param: "tool_choice", Class: "auto"}, Drop, CategoryDrop, StatusRejected},        // auto: drop class
		{Value{Param: "tool_choice", Class: "required"}, Avoid, CategoryReject, StatusRejected}, // the forcing forms: reject class
		{Value{Param: "thinking.display", Class: "summarized"}, Drop, CategoryDrop, StatusIgnored},
		{Value{Param: "thinking.display", Class: "omitted"}, Avoid, CategoryReject, StatusIgnored},
		{Value{Param: "tools", Class: ClassUnknown}, Avoid, CategoryReject, StatusUnknown},
		{Value{Param: "tools", Class: "bogus"}, Avoid, CategoryReject, StatusUnknown}, // a class the parameter lacks
		{Value{Param: "thinking", Class: ClassUnknown}, Avoid, CategoryReject, StatusUnknown},
		{Value{Param: "model", Class: ClassPresent}, Forward, CategoryStructural, StatusUnknown},
		{Value{Param: "messages", Class: ClassPresent}, Forward, CategoryStructural, StatusUnknown},
		{Value{Param: "thinking", Class: ClassPresent}, Forward, CategoryContainer, StatusUnknown},
		{Value{Param: "user", Class: ClassPresent}, Forward, CategoryPassthrough, StatusUnknown},
		{Value{Param: "max_tokens", Class: ClassPresent}, Forward, CategoryTranslate, StatusUnknown},
	} {
		for _, strict := range []bool{false, true} {
			d := Decide(rr, c.v, PlanOptions{RequireParameters: strict})
			want := c.do
			if strict && want == Drop {
				want = Avoid
			}
			if d.Do != want || d.Category != c.cat || d.Status.Kind != c.kind || d.Value != c.v {
				t.Errorf("%s/%s strict=%v: %+v, want %s %s status %d", c.v.Param, c.v.Class, strict, d, want, c.cat, c.kind)
			}
			// NoRule only on an avoid the lack of a rule causes: not on a
			// ? value, a verdict, or a value Decide never judges
			if d.NoRule && c.v.Class != "bogus" {
				t.Errorf("%s/%s strict=%v: NoRule set: %+v", c.v.Param, c.v.Class, strict, d)
			}
		}
	}
}

// Mutation-campaign gaps in Plan: limits with one side only, the decisions a
// ? value gets (none from limits), which unknown field and which value a
// reject names, the error text, and Servable's stable order past the size
// where sort.Slice stops being stable.
func TestPlanMutationGaps(t *testing.T) {
	one := []RowKey{{Identity: "a", Model: "m"}}
	// a budget limit with only a min: no max to exceed
	rs := mustParse(t, bundle(1, "", `{"identity":"a","model":"m","params":{"thinking.type":{"enabled":"supported"},
		"thinking.budget_tokens":{"present":"supported","limits":{"min":1024}}}}`))
	if p, err := Plan(rs, []byte(`{"max_tokens":20000,"thinking":{"type":"enabled","budget_tokens":5000}}`), EndpointMessages, one, PlanOptions{}); err != nil || !p.Rows[0].Servable {
		t.Errorf("budget above a min-only limit: %v %+v", err, p.Rows)
	}
	// ... and a ? budget beside a counted one gets no limits decision of its own
	p, _ := Plan(rs, []byte(`{"max_tokens":20000,"thinking":{"type":"enabled","budget_tokens":5000,"Budget_tokens":1}}`), EndpointMessages, one, PlanOptions{})
	if d := p.Rows[0].Decisions; len(d) != 4 || p.Rows[0].Servable {
		t.Errorf("? budget: %+v", d)
	}
	// a cap limit with only a min: nothing to truncate to
	rs = mustParse(t, bundle(1, "", `{"identity":"a","model":"m","params":{"max_tokens":{"limits":{"min":16}}}}`))
	if p, err := Plan(rs, []byte(`{"max_tokens":5000}`), EndpointChat, one, PlanOptions{}); err != nil || !p.Rows[0].Servable || p.Rows[0].TruncateTo != 0 {
		t.Errorf("cap above a min-only limit: %v %+v", err, p.Rows)
	}
	// ... nor is it a row the cap does not fit: a row with a max beside it
	// does not make it avoided
	rs2 := mustParse(t, bundle(1, "", `{"identity":"a","model":"m","params":{"max_tokens":{"limits":{"min":16}}}},`+
		`{"identity":"b","model":"m","params":{"max_tokens":{"limits":{"max":8000}}}}`))
	if p, err := Plan(rs2, []byte(`{"max_tokens":5000}`), EndpointChat, []RowKey{{Identity: "a", Model: "m"}, {Identity: "b", Model: "m"}}, PlanOptions{}); err != nil || !reflect.DeepEqual(servable(p), []string{"a", "b"}) {
		t.Errorf("min-only row beside a fitting row: %v %v", err, servable(p))
	}
	// another endpoint's cap spelling is ? and gets no limits decision
	p, _ = Plan(rs, []byte(`{"max_output_tokens":5}`), EndpointChat, one, PlanOptions{})
	if d := p.Rows[0].Decisions; len(d) != 1 || d[0].Class != ClassUnknown || d[0].Category != CategoryReject {
		t.Errorf("? cap: %+v", d)
	}
	// a limits decision reports the cap's own category, translate
	p, err := Plan(rs, []byte(`{"max_tokens":8}`), EndpointChat, one, PlanOptions{})
	var re *RejectError
	if d := p.Rows[0].Decisions; !errors.As(err, &re) || len(d) != 2 || d[1].Do != Avoid || d[1].Category != CategoryTranslate || d[1].NoRule {
		t.Errorf("below min: %v %+v", err, d)
	}
	if want := "unsupported_parameter: max_tokens (present): below the row's minimum 16"; err == nil || err.Error() != want {
		t.Errorf("error text: %v, want %q", err, want)
	}
	// the first unknown field (sorted) is named
	p, err = Plan(rs, []byte(`{"zeta":1,"alpha":1,"mid":null}`), EndpointChat, one, PlanOptions{RefuseUnknownFields: true})
	if !errors.As(err, &re) || re.Param != "alpha" || re.Class != ClassUnknown || len(p.Rows[0].Decisions) != 1 {
		t.Errorf("unknown fields: %v %+v", err, p.Rows)
	}
	// no value every row avoids: the first row's first, with its class
	rs = mustParse(t, bundle(1, "", `{"identity":"a","model":"m","params":{"logprobs":"supported","tools":{"function":"rejected"}}},`+
		`{"identity":"b","model":"m","params":{"logprobs":"rejected","tools":{"function":"supported"}}}`))
	ab := []RowKey{{Identity: "a", Model: "m"}, {Identity: "b", Model: "m"}}
	_, err = Plan(rs, []byte(`{"logprobs":true,"tools":[{"type":"function"}]}`), EndpointChat, ab, PlanOptions{})
	if !errors.As(err, &re) || re.Param != "tools" || re.Class != "function" || re.Reason == "" {
		t.Errorf("first row's first: %v", err)
	}
	// 20 truncated rows: largest cap first, equal caps in the order given
	var rows []string
	var keys []RowKey
	capOf := map[string]int{}
	caps := []int{1000, 3000, 2000}
	for i := 0; i < 20; i++ {
		id := fmt.Sprintf("r%02d", i)
		rows = append(rows, fmt.Sprintf(`{"identity":%q,"model":"m","params":{"max_tokens":{"limits":{"max":%d}}}}`, id, caps[i%3]))
		keys = append(keys, RowKey{Identity: id, Model: "m"})
		capOf[id] = caps[i%3]
	}
	p, err = Plan(mustParse(t, bundle(1, "", strings.Join(rows, ","))), []byte(`{"max_tokens":100000}`), EndpointChat, keys, PlanOptions{})
	if err != nil {
		t.Fatal(err)
	}
	var got, want []string
	for _, c := range []int{3000, 2000, 1000} {
		for i := range keys {
			if caps[i%3] == c {
				want = append(want, keys[i].Identity)
			}
		}
	}
	for _, r := range p.Servable() {
		got = append(got, r.Row.Identity)
		if r.TruncateTo != int64(capOf[r.Row.Identity]) {
			t.Errorf("%s truncated to %d", r.Row.Identity, r.TruncateTo)
		}
	}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("order:\n got %v\nwant %v", got, want)
	}
}

// Round 15 gaps: the 400 names the value every row avoids, even when every
// row also rewrites or drops a value that sorts before it; when no value is
// avoided by every row, the reason is the first row's.
func TestRejectNamesTheAvoidedValue(t *testing.T) {
	ab := []RowKey{{Identity: "a", Model: "m"}, {Identity: "b", Model: "m"}}
	rs := mustParse(t, bundle(1, "",
		`{"identity":"a","model":"m","params":{"reasoning_effort":{"high":"translate:level:medium"},"seed":"ignored","tools":{"function":"rejected"}}},`+
			`{"identity":"b","model":"m","params":{"reasoning_effort":{"high":"translate:level:medium"},"seed":"ignored","tools":{"function":"rejected"}}}`))
	for _, body := range []string{
		`{"reasoning_effort":"high","tools":[{"type":"function"}]}`,
		`{"seed":1,"tools":[{"type":"function"}]}`,
	} {
		_, err := Plan(rs, []byte(body), EndpointChat, ab, PlanOptions{})
		var re *RejectError
		if !errors.As(err, &re) || re.Param != "tools" || re.Class != "function" || re.Reason == "" {
			t.Errorf("%s: want RejectError naming tools/function with a reason, got %#v", body, err)
		}
	}
	rs = mustParse(t, bundle(1, "",
		`{"identity":"a","model":"m","params":{"n":"rejected","logprobs":"supported"}},`+
			`{"identity":"b","model":"m","params":{"n":"supported","logprobs":"ignored"}}`))
	p, err := Plan(rs, []byte(`{"n":2,"logprobs":true}`), EndpointChat, ab, PlanOptions{})
	var re *RejectError
	if !errors.As(err, &re) || re.Param != "n" {
		t.Fatalf("want n, got %v", err)
	}
	var first string
	for _, d := range p.Rows[0].Decisions {
		if d.Do == Avoid {
			first = d.Reason
			break
		}
	}
	if re.Reason != first || first == "" {
		t.Errorf("reason %q, want the first row's %q", re.Reason, first)
	}
}

// When every row avoids the named value for different reasons, the reason is
// the first row's.
func TestRejectReasonIsTheFirstRows(t *testing.T) {
	ab := []RowKey{{Identity: "a", Model: "m"}, {Identity: "b", Model: "m"}}
	rs := mustParse(t, bundle(1, "",
		`{"identity":"a","model":"m","params":{"n":"rejected"}},{"identity":"b","model":"m","params":{"n":"ignored"}}`))
	p, err := Plan(rs, []byte(`{"n":2}`), EndpointChat, ab, PlanOptions{})
	var re *RejectError
	if !errors.As(err, &re) || re.Param != "n" {
		t.Fatalf("want n, got %v", err)
	}
	ra, rb := p.Rows[0].Decisions[0].Reason, p.Rows[1].Decisions[0].Reason
	if ra == rb || re.Reason != ra {
		t.Errorf("reason %q, want row a's %q (row b: %q)", re.Reason, ra, rb)
	}
}

// Round 16 gaps: with two budget spellings, each that reaches the upstream as
// a budget meets its limits (the smaller one included), and the no-cap room
// decision names the budget that reaches the upstream; a row avoided because
// another row fits names the largest cap spelling, which is the one too big.
func TestPlanTwoBudgetsAndAvoidedCapName(t *testing.T) {
	one := []RowKey{{Identity: "a", Model: "m"}}
	rs := mustParse(t, bundle(1, "", `{"identity":"a","model":"m","params":{"chat_template_kwargs.thinking_budget":{"present":"translate:reasoning_effort"},"thinking.budget_tokens":{"present":"supported","limits":{"min":1024}},"thinking.type":{"enabled":"supported"}}}`))
	_, err := Plan(rs, []byte(`{"chat_template_kwargs":{"thinking_budget":2000},"thinking":{"type":"enabled","budget_tokens":100}}`), EndpointMessages, one, PlanOptions{})
	var re *RejectError
	if !errors.As(err, &re) || re.Param != "thinking.budget_tokens" {
		t.Errorf("the smaller budget below the min must refuse, naming it: %v", err)
	}
	rs = mustParse(t, bundle(1, "", `{"identity":"a","model":"m","params":{"chat_template_kwargs.thinking_budget":{"present":"translate:reasoning_effort"},"thinking.budget_tokens":"supported","thinking.type":{"enabled":"supported"},"max_tokens":{"limits":{"max":2000}}}}`))
	_, err = Plan(rs, []byte(`{"chat_template_kwargs":{"thinking_budget":1},"thinking":{"type":"enabled","budget_tokens":1500}}`), EndpointMessages, one, PlanOptions{})
	if !errors.As(err, &re) || re.Param != "thinking.budget_tokens" {
		t.Errorf("no-cap room names the budget that reaches the upstream: %v", err)
	}
	ab := []RowKey{{Identity: "a", Model: "m"}, {Identity: "b", Model: "m"}}
	rs = mustParse(t, bundle(1, "", `{"identity":"a","model":"m","params":{"max_tokens":{"limits":{"max":8000}}}},{"identity":"b","model":"m","params":{"top_k":"supported"}}`))
	p, _ := Plan(rs, []byte(`{"max_tokens":50000,"max_completion_tokens":1000}`), EndpointChat, ab, PlanOptions{})
	last := p.Rows[0].Decisions[len(p.Rows[0].Decisions)-1]
	if p.Rows[0].Servable || last.Param != "max_tokens" || last.Number != 50000 {
		t.Errorf("avoided row names the cap that does not fit: %+v", last)
	}
}

// Round 17 gaps: a null case variant asks for nothing (top level, container
// member, and beside the exact member); an unservable row is never truncated.
func TestNullCaseVariantsAndUnservableNotTruncated(t *testing.T) {
	for _, c := range []struct {
		body string
		ep   Endpoint
	}{
		{`{"Temperature":null}`, EndpointChat},
		{`{"N":null}`, EndpointChat},
		{`{"Thinking":null}`, EndpointMessages},
		{`{"reasoning":{"Effort":null}}`, EndpointResponses},
	} {
		if v := values(t, c.body, c.ep); len(v.Values) != 0 || len(v.Unknown) != 0 {
			t.Errorf("%s: %+v %v", c.body, v.Values, v.Unknown)
		}
	}
	if v := values(t, `{"response_format":{"type":"json_schema","json_schema":{"strict":true,"Strict":null}}}`, EndpointChat); !has(v, "response_format", "json_schema_strict") {
		t.Errorf("null Strict beside strict: %+v", v.Values)
	}
	if v := values(t, `{"tools":[{"type":"function","Type":null,"function":{"name":"f"}}]}`, EndpointChat); !has(v, "tools", "function") {
		t.Errorf("null Type beside type: %+v", v.Values)
	}
	// a non-null variant still is ?
	if v := values(t, `{"Temperature":1}`, EndpointChat); !has(v, "temperature", ClassUnknown) {
		t.Errorf("non-null variant: %+v", v.Values)
	}
	ab := []RowKey{{Identity: "a", Model: "m"}, {Identity: "b", Model: "m"}}
	rs := mustParse(t, bundle(1, "", `{"identity":"a","model":"m","params":{"max_tokens":{"limits":{"max":8000}}}},{"identity":"b","model":"m","params":{"top_k":"supported"}}`))
	p, _ := Plan(rs, []byte(`{"max_tokens":50000}`), EndpointChat, ab, PlanOptions{})
	for _, r := range p.Rows {
		if !r.Servable && r.TruncateTo != 0 {
			t.Errorf("unservable row truncated: %+v", r)
		}
	}
}

// Round 18 gaps: function_call's name is read by its exact key; with two cap
// spellings, the decision and the 400 name the spelling that fails; a cap or
// budget of [] is no count; case variants of passthrough and structural fields
// are never judged.
func TestRoundEighteenGaps(t *testing.T) {
	for body, want := range map[string]string{
		`{"function_call":{"Name":"f"}}`:             ClassUnknown,
		`{"function_call":{"name":"f","Name":null}}`: "function",
		`{"function_call":{"name":"f","NAME":"g"}}`:  ClassUnknown,
		`{"function_call":{"name":""}}`:              ClassUnknown,
	} {
		if v := values(t, body, EndpointChat); !has(v, "function_call", want) {
			t.Errorf("%s: %+v, want %s", body, v.Values, want)
		}
	}
	one := []RowKey{{Identity: "a", Model: "m"}}
	rs := mustParse(t, bundle(1, "", `{"identity":"a","model":"m","params":{"max_tokens":{"limits":{"min":100}}}}`))
	_, err := Plan(rs, []byte(`{"max_tokens":50,"max_completion_tokens":200}`), EndpointChat, one, PlanOptions{})
	var re *RejectError
	if !errors.As(err, &re) || re.Param != "max_tokens" {
		t.Errorf("below min: want max_tokens named, got %v", err)
	}
	rs = mustParse(t, bundle(1, "", `{"identity":"a","model":"m","params":{"max_tokens":{"limits":{"max":1000}}}}`))
	_, err = Plan(rs, []byte(`{"max_tokens":5000,"max_completion_tokens":100}`), EndpointChat, one, PlanOptions{RequireParameters: true})
	if !errors.As(err, &re) || re.Param != "max_tokens" {
		t.Errorf("require_parameters: want max_tokens named, got %v", err)
	}
	rs = mustParse(t, bundle(1, "", `{"identity":"a","model":"m","params":{"max_tokens":{"limits":{"max":1000}},"thinking_budget":"supported"}}`))
	_, err = Plan(rs, []byte(`{"max_tokens":5000,"max_completion_tokens":100,"thinking_budget":900}`), EndpointChat, one, PlanOptions{})
	if !errors.As(err, &re) || re.Param != "max_tokens" {
		t.Errorf("truncation room: want max_tokens named, got %v", err)
	}
	for _, body := range []string{`{"max_tokens":[]}`, `{"thinking":{"type":"enabled","budget_tokens":[]}}`} {
		ep := EndpointChat
		param := "max_tokens"
		if strings.Contains(body, "thinking") {
			ep, param = EndpointMessages, "thinking.budget_tokens"
		}
		if v := values(t, body, ep); !has(v, param, ClassUnknown) {
			t.Errorf("%s: %+v", body, v.Values)
		}
	}
	if v := values(t, `{"User":"u","Model":"m","Messages":[],"Stream":true,"Metadata":{}}`, EndpointChat); len(v.Values) != 0 || len(v.Unknown) != 0 {
		t.Errorf("unjudged case variants: %+v %v", v.Values, v.Unknown)
	}
}

// Round 20 gaps: a budget outside its translation target's limits is named as
// the spelling the request sent; a no-cap "limits leave no cap" refusal names
// max_tokens with class present.
func TestRoundTwentyGaps(t *testing.T) {
	one := []RowKey{{Identity: "a", Model: "m"}}
	rs := mustParse(t, bundle(1, "", `{"identity":"a","model":"m","params":{"thinking_budget":{"present":"translate:thinking.budget_tokens"},"thinking.budget_tokens":{"limits":{"min":1024,"max":32000}}}}`))
	for _, body := range []string{`{"thinking_budget":100}`, `{"thinking_budget":40000}`} {
		_, err := Plan(rs, []byte(body), EndpointChat, one, PlanOptions{})
		var re *RejectError
		if !errors.As(err, &re) || re.Param != "thinking_budget" || re.Class != ClassPresent {
			t.Errorf("%s: want thinking_budget (present) named, got %v", body, err)
		}
	}
	rs = mustParse(t, bundle(1, "", `{"identity":"a","model":"m","site":"x","params":{"max_tokens":{"limits":{"min":2000}}}},`+
		`{"identity":"a","model":"m","site":"y","params":{"max_tokens":{"limits":{"max":1000}}}}`))
	_, err := Plan(rs, []byte(`{}`), EndpointChat, one, PlanOptions{})
	var re *RejectError
	if !errors.As(err, &re) || re.Param != "max_tokens" || re.Class != ClassPresent {
		t.Errorf("no-cap leave-no-cap: want max_tokens (present), got %v", err)
	}
}

// Round 22 gaps: a non-empty logit_bias asks for something; an empty tools
// list asks for nothing (no tools), unlike a scalar class-valued parameter.
func TestRoundTwentyTwoGaps(t *testing.T) {
	for _, body := range []string{`{"logit_bias":{"50256":-100}}`, `{"logit_bias":{"1":1,"2":2}}`} {
		if v := values(t, body, EndpointChat); !has(v, "logit_bias", ClassPresent) {
			t.Errorf("%s: %+v", body, v.Values)
		}
	}
	for _, ep := range []Endpoint{EndpointChat, EndpointMessages, EndpointResponses} {
		if v := values(t, `{"tools":[]}`, ep); len(v.Values) != 0 {
			t.Errorf("tools [] on %s: %+v", ep, v.Values)
		}
	}
	if v := values(t, `{"tool_choice":[]}`, EndpointChat); !has(v, "tool_choice", ClassUnknown) {
		t.Errorf("tool_choice []: %+v", v.Values)
	}
}

// Round 24 gaps: a Responses function tool is function; a plain-text format
// asks for nothing on every endpoint; a switch or count sent in another type
// is ?.
func TestRoundTwentyFourGaps(t *testing.T) {
	if v := values(t, `{"tools":[{"type":"function","name":"f","parameters":{}}]}`, EndpointResponses); !has(v, "tools", "function") {
		t.Errorf("responses function tool: %+v", v.Values)
	}
	for _, c := range []struct {
		body string
		ep   Endpoint
	}{
		{`{"response_format":{"type":"text"}}`, EndpointChat},
		{`{"text":{"format":{"type":"text"}}}`, EndpointResponses},
		{`{"output_config":{"format":{"type":"text"}}}`, EndpointMessages},
	} {
		if v := values(t, c.body, c.ep); len(v.Values) != 0 {
			t.Errorf("%s: %+v", c.body, v.Values)
		}
	}
	for body, param := range map[string]string{
		`{"logprobs":"false"}`: "logprobs", `{"logprobs":1}`: "logprobs", `{"enable_search":"false"}`: "enable_search",
		`{"parallel_tool_calls":"true"}`: "parallel_tool_calls", `{"n":"1"}`: "n", `{"n":"2"}`: "n",
		`{"chat_template_kwargs":{"preserve_thinking":"false"}}`: "chat_template_kwargs.preserve_thinking",
		`{"reasoning_split":"false"}`:                            "reasoning_split", `{"preserve_thinking":"true"}`: "preserve_thinking",
		`{"chat_template_kwargs":{"clear_thinking":"false"}}`:                     "chat_template_kwargs.clear_thinking",
		`{"thinking":{"type":"enabled","budget_tokens":2048,"clear_thinking":0}}`: "thinking.clear_thinking",
	} {
		if v := values(t, body, EndpointChat); !has(v, param, ClassUnknown) {
			t.Errorf("%s: %+v", body, v.Values)
		}
	}
	for body, param := range map[string]string{`{"logprobs":true}`: "logprobs", `{"n":2}`: "n", `{"parallel_tool_calls":false}`: "parallel_tool_calls"} {
		if v := values(t, body, EndpointChat); !has(v, param, ClassPresent) {
			t.Errorf("%s: %+v", body, v.Values)
		}
	}
}

// Round 26 gaps: NoRule is set only on an avoid the lack of a rule causes,
// never on forward / drop decisions; a non-boolean strict on Responses
// text.format is ? like on chat.
func TestRoundTwentySixGaps(t *testing.T) {
	rs := mustParse(t, bundle(1, "", `{"identity":"a","model":"m","params":{"stop":"supported","temperature":"ignored"}}`))
	p, _ := Plan(rs, []byte(`{"stop":["x"],"temperature":0.1,"n":2}`), EndpointChat, []RowKey{{Identity: "a", Model: "m"}}, PlanOptions{})
	seen := map[Disposition]bool{}
	for _, d := range p.Rows[0].Decisions {
		seen[d.Do] = true
		if d.NoRule != (d.Do == Avoid && d.Param == "n") {
			t.Errorf("NoRule on %+v", d)
		}
	}
	if !seen[Forward] || !seen[Drop] || !seen[Avoid] {
		t.Errorf("decisions: %+v", p.Rows[0].Decisions)
	}
	v := values(t, `{"text":{"format":{"type":"json_schema","name":"x","schema":{},"strict":"true"}}}`, EndpointResponses)
	if len(v.Values) != 1 || v.Values[0].Class != ClassUnknown {
		t.Errorf("responses strict \"true\": %+v", v.Values)
	}
}

// Round 28: a cap every row avoids is named by the 400 even when a row was
// already unservable for another value (require_parameters and AnswerRoom
// avoids are recorded on every row, as the min check is).
func TestRejectNamesCapOnUnservableRows(t *testing.T) {
	rs := mustParse(t, bundle(1, "", `{"identity":"a","model":"m","params":{"logprobs":"rejected","max_tokens":{"limits":{"max":4096}},"thinking.budget_tokens":"supported","thinking.type":{"enabled":"supported"}}},`+
		`{"identity":"b","model":"m","params":{"logprobs":"supported","max_tokens":{"limits":{"max":4096}},"thinking.budget_tokens":"supported","thinking.type":{"enabled":"supported"}}}`))
	keys := []RowKey{{Identity: "a", Model: "m"}, {Identity: "b", Model: "m"}}
	for _, c := range []struct {
		name string
		body string
		ep   Endpoint
		opts PlanOptions
	}{
		{"require_parameters", `{"max_tokens":8000,"logprobs":true}`, EndpointChat, PlanOptions{RequireParameters: true}},
		{"answer room", `{"max_tokens":8000,"logprobs":true,"thinking":{"type":"enabled","budget_tokens":3500}}`, EndpointChat, PlanOptions{}},
	} {
		p, err := Plan(rs, []byte(c.body), c.ep, keys, c.opts)
		var re *RejectError
		if !errors.As(err, &re) {
			t.Fatalf("%s: err %v", c.name, err)
		}
		if re.Param != "max_tokens" {
			t.Errorf("%s: the 400 names %s/%s, want max_tokens", c.name, re.Param, re.Class)
		}
		for _, rp := range p.Rows {
			found := false
			for _, d := range rp.Decisions {
				found = found || (d.Param == "max_tokens" && d.Do == Avoid)
			}
			if !found || rp.TruncateTo != 0 {
				t.Errorf("%s: row %s: cap avoid %v, TruncateTo %d: %+v", c.name, rp.Row.Identity, found, rp.TruncateTo, rp.Decisions)
			}
		}
	}
}

// Round 29: with another row fitting the cap, an already unservable row too
// small for it still records the cap avoid (the router dry run counts it).
func TestCapAvoidWhileAnotherFitsOnUnservableRow(t *testing.T) {
	rs := mustParse(t, bundle(1, "", `{"identity":"a","model":"m","params":{"logprobs":"rejected","max_tokens":{"limits":{"max":4096}}}},`+
		`{"identity":"b","model":"m","params":{"logprobs":"supported"}}`))
	p, err := Plan(rs, []byte(`{"max_tokens":8000,"logprobs":true}`), EndpointChat, []RowKey{{Identity: "a", Model: "m"}, {Identity: "b", Model: "m"}}, PlanOptions{})
	if err != nil {
		t.Fatal(err)
	}
	found := false
	for _, d := range p.Rows[0].Decisions {
		found = found || (d.Param == "max_tokens" && d.Class == ClassPresent && d.Do == Avoid)
	}
	if !found || p.Rows[0].Servable || p.Rows[0].TruncateTo != 0 || !p.Rows[1].Servable {
		t.Errorf("rows: %+v", p.Rows)
	}
}

// Every limits avoid Plan records, on a row that is servable so far and on one
// already unservable for another value (logprobs): each is recorded on both
// rows, so the 400 names the limited value every row avoids. Round 30 found
// these one guard at a time; this table covers every limits branch.
func TestLimitsAvoidsOnEveryRow(t *testing.T) {
	think := func(budget string) string {
		return `"thinking.type":{"enabled":"supported"},"thinking.budget_tokens":{"present":"supported"` + budget + `}`
	}
	for _, c := range []struct {
		name, params, body, want string
		opts                     PlanOptions
		siteMax                  string // a second site's params: sites intersect to min above max
	}{
		{"budget below min", think(`,"limits":{"min":1024}`), `"thinking":{"type":"enabled","budget_tokens":500}`, "thinking.budget_tokens", PlanOptions{}, ""},
		{"budget above max", think(`,"limits":{"max":10000}`), `"thinking":{"type":"enabled","budget_tokens":20000}`, "thinking.budget_tokens", PlanOptions{}, ""},
		{"no cap: limits leave none", `"max_tokens":{"limits":{"min":5000}}`, `"temperature":0.1`, "max_tokens", PlanOptions{}, `"max_tokens":{"limits":{"max":4096}}`},
		{"no cap: answer room", think("") + `,"max_tokens":{"limits":{"max":4096}}`, `"thinking":{"type":"enabled","budget_tokens":3500}`, "thinking.budget_tokens", PlanOptions{}, ""},
		{"cap: limits leave none", `"max_tokens":{"limits":{"min":5000}}`, `"max_tokens":100`, "max_tokens", PlanOptions{}, `"max_tokens":{"limits":{"max":4096}}`},
		{"no cap: limits leave none, with a budget", think("") + `,"max_tokens":{"limits":{"min":5000}}`, `"thinking":{"type":"enabled","budget_tokens":1000}`, "max_tokens", PlanOptions{}, `"max_tokens":{"limits":{"max":4096}},"thinking.type":{"enabled":"supported"},"thinking.budget_tokens":"supported"`},
		{"cap: limits leave none, with a budget", think("") + `,"max_tokens":{"limits":{"min":50000}}`, `"max_tokens":60000,"thinking":{"type":"enabled","budget_tokens":1000}`, "max_tokens", PlanOptions{}, `"max_tokens":{"limits":{"max":40000}},"thinking.type":{"enabled":"supported"},"thinking.budget_tokens":"supported"`},
		{"cap below min", `"max_tokens":{"limits":{"min":16}}`, `"max_tokens":8`, "max_tokens", PlanOptions{}, ""},
		{"cap above max, require_parameters", `"max_tokens":{"limits":{"max":4096}}`, `"max_tokens":8000`, "max_tokens", PlanOptions{RequireParameters: true}, ""},
		{"cap above max, require_parameters, room left", think("") + `,"max_tokens":{"limits":{"max":4096}}`, `"max_tokens":8000,"thinking":{"type":"enabled","budget_tokens":1000}`, "max_tokens", PlanOptions{RequireParameters: true}, ""},
		{"cap above max, answer room", think("") + `,"max_tokens":{"limits":{"max":4096}}`, `"max_tokens":8000,"thinking":{"type":"enabled","budget_tokens":3500}`, "max_tokens", PlanOptions{}, ""},
	} {
		for _, unservable := range []bool{false, true} {
			lp, body := `"logprobs":"supported"`, "{"+c.body+"}"
			if unservable {
				lp, body = `"logprobs":"rejected"`, `{"logprobs":true,`+c.body+"}"
			}
			row := func(id, lp string) string {
				if c.siteMax == "" {
					return `{"identity":"` + id + `","model":"m","params":{` + lp + `,` + c.params + `}}`
				}
				return `{"identity":"` + id + `","model":"m","site":"x","params":{` + lp + `,` + c.params + `}},` +
					`{"identity":"` + id + `","model":"m","site":"y","params":{` + lp + `,` + c.siteMax + `}}`
			}
			rs := mustParse(t, bundle(1, "", row("a", lp)+","+row("b", `"logprobs":"supported"`)))
			p, err := Plan(rs, []byte(body), EndpointChat, []RowKey{{Identity: "a", Model: "m"}, {Identity: "b", Model: "m"}}, c.opts)
			var re *RejectError
			if !errors.As(err, &re) || re.Param != c.want {
				t.Errorf("%s (a unservable=%v): err %v, want a 400 naming %s", c.name, unservable, err, c.want)
				continue
			}
			for _, rp := range p.Rows {
				found := false
				for _, d := range rp.Decisions {
					found = found || (d.Param == c.want && d.Do == Avoid)
				}
				if !found || rp.Servable || rp.TruncateTo != 0 {
					t.Errorf("%s (a unservable=%v): row %s: %+v", c.name, unservable, rp.Row.Identity, rp)
				}
			}
		}
	}
	// Truncation with a budget that leaves room: refused under
	// require_parameters; with another row fitting, the too-small row is
	// avoided, not truncated.
	rules := `{"identity":"a","model":"m","params":{` + think("") + `,"max_tokens":{"limits":{"max":4096}}}},` +
		`{"identity":"b","model":"m","params":{` + think("") + `,"max_tokens":{"limits":{"max":6000}}}}`
	keys := []RowKey{{Identity: "a", Model: "m"}, {Identity: "b", Model: "m"}}
	body := []byte(`{"max_tokens":8000,"thinking":{"type":"enabled","budget_tokens":2000}}`)
	if _, err := Plan(mustParse(t, bundle(1, "", rules)), body, EndpointMessages, keys, PlanOptions{RequireParameters: true}); err == nil {
		t.Error("truncation with a budget served under require_parameters")
	}
	rs := mustParse(t, bundle(1, "", `{"identity":"a","model":"m","params":{`+think("")+`,"max_tokens":{"limits":{"max":4096}}}},`+
		`{"identity":"b","model":"m","params":{`+think("")+`}}`))
	p, err := Plan(rs, body, EndpointMessages, keys, PlanOptions{})
	if err != nil || p.Rows[0].Servable || p.Rows[0].TruncateTo != 0 || !p.Rows[1].Servable {
		t.Errorf("budget row too small while another fits: %+v err %v", p.Rows, err)
	}
}

func TestPlanInvalidRowKeys(t *testing.T) {
	rs := mustParse(t, bundle(1, "", `{"identity":"a","model":"m","params":{"temperature":"rejected","max_tokens":{"limits":{"max":100}}}}`))
	body := []byte(`{"model":"m","temperature":0.5,"max_tokens":500,"messages":[]}`)
	bad := RowKey{Identity: "阿里云", Model: "m"}
	empty := RowKey{Identity: "a"}

	// Alone, an invalid row is no 400: nothing was judged.
	for _, k := range []RowKey{bad, empty} {
		p, err := Plan(rs, body, EndpointChat, []RowKey{k}, PlanOptions{})
		if !errors.Is(err, ErrNoValidRows) {
			t.Fatalf("%+v: err %v, want ErrNoValidRows", k, err)
		}
		if len(p.Rows) != 1 || p.Rows[0].Servable || !p.Rows[0].InvalidKey || len(p.Rows[0].Decisions) != 0 {
			t.Fatalf("%+v: row plan %+v", k, p.Rows)
		}
	}

	// Beside a valid row it is never servable, and never read as "fits any
	// cap": the valid row is truncated, not avoided in its favour.
	good := RowKey{Identity: "a", Model: "m"}
	p, err := Plan(rs, body, EndpointChat, []RowKey{bad, good}, PlanOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if p.Rows[0].Servable || !p.Rows[0].InvalidKey {
		t.Fatalf("invalid row: %+v", p.Rows[0])
	}
	if !p.Rows[1].Servable || p.Rows[1].TruncateTo != 100 {
		t.Fatalf("valid row: %+v", p.Rows[1])
	}
	if sv := p.Servable(); len(sv) != 1 || sv[0].Row != good {
		t.Fatalf("servable %+v", sv)
	}

	// The 400 names what the valid rows avoid; invalid rows do not dilute it.
	other := mustParse(t, bundle(1, "", `{"identity":"a","model":"m","params":{"stop":"rejected"}}`))
	_, err = Plan(other, []byte(`{"model":"m","stop":"x","messages":[]}`), EndpointChat, []RowKey{bad, good}, PlanOptions{})
	var re *RejectError
	if !errors.As(err, &re) || re.Param != "stop" {
		t.Fatalf("err %v, want a 400 naming stop", err)
	}
}

func TestBodyFieldsDisableParallelToolUse(t *testing.T) {
	body := []byte(`{"model":"m","max_tokens":10,"messages":[],"tools":[{"name":"f","input_schema":{}}],"tool_choice":{"type":"auto","disable_parallel_tool_use":true}}`)
	cls, err := Classify(body, EndpointMessages)
	if err != nil {
		t.Fatal(err)
	}
	var v *Value
	for i := range cls.Values {
		if cls.Values[i].Param == "parallel_tool_calls" {
			v = &cls.Values[i]
		}
	}
	if v == nil || v.Class != ClassPresent {
		t.Fatalf("values %+v", cls.Values)
	}
	got := BodyFields(EndpointMessages, v.Param)
	want := []string{"parallel_tool_calls", "tool_choice.disable_parallel_tool_use"}
	if strings.Join(got, ",") != strings.Join(want, ",") {
		t.Fatalf("BodyFields %v, want %v", got, want)
	}
	if got := BodyFields(EndpointChat, "parallel_tool_calls"); len(got) != 1 || got[0] != "parallel_tool_calls" {
		t.Fatalf("chat: %v", got)
	}
}

// Every value Classify judges is found in the body at one of the fields
// BodyFields names, so a caller acting on a Drop or Rewrite finds it.
func TestBodyFieldsLocateEveryValue(t *testing.T) {
	r := rand.New(rand.NewSource(7))
	type eb struct {
		ep   Endpoint
		body string
	}
	// Every parameter family the catalog judges, in each endpoint's spellings
	// (oGenBody covers caps, thinking, chat_template_kwargs and a few more).
	extra := []eb{
		{EndpointMessages, `{"model":"m","max_tokens":10,"messages":[],"tool_choice":{"type":"any","disable_parallel_tool_use":true}}`},
		{EndpointMessages, `{"model":"m","max_tokens":10,"messages":[],"parallel_tool_calls":false,"tool_choice":{"type":"auto","disable_parallel_tool_use":true}}`},
		{EndpointMessages, `{"model":"m","max_tokens":10,"messages":[],"tools":[{"name":"f","input_schema":{}},{"type":"web_search_20250305","name":"w"}],"tool_choice":{"type":"tool","name":"f"},"thinking":{"type":"enabled","budget_tokens":2048,"display":"omitted"},"output_config":{"effort":"high","format":{"type":"json_schema","schema":{}}},"stop_sequences":["x"],"service_tier":"priority","context_management":{},"mcp_servers":[{}],"container":"c","top_k":3,"temperature":0.2,"top_p":0.9}`},
		{EndpointChat, `{"model":"m","messages":[],"max_completion_tokens":10,"tools":[{"type":"function","function":{"name":"f"}},{"type":"custom","custom":{"name":"g"}}],"tool_choice":{"type":"function","function":{"name":"f"}},"parallel_tool_calls":false,"response_format":{"type":"json_schema","json_schema":{"name":"x","strict":true,"schema":{}}},"reasoning_effort":"low","stop":["x"],"logprobs":true,"top_logprobs":2,"n":2,"service_tier":"flex","web_search_options":{},"enable_search":true,"search_options":{},"enable_thinking":false,"thinking_budget":100,"reasoning_split":true,"preserve_thinking":true,"verbosity":"low","seed":1,"frequency_penalty":0.5,"presence_penalty":0.5,"repetition_penalty":1.1,"min_p":0.1,"logit_bias":{"1":2},"temperature":0.3}`},
		{EndpointChat, `{"model":"m","messages":[],"functions":[{"name":"f"}],"function_call":{"name":"f"},"tool_choice":"required","response_format":{"type":"json_object"},"thinking":{"type":"enabled","clear_thinking":false},"chat_template_kwargs":{"enable_thinking":true,"thinking":true,"reasoning_effort":"high","thinking_budget":5,"clear_thinking":false,"preserve_thinking":true}}`},
		{EndpointChat, `{"model":"m","messages":[],"function_call":"none","tool_choice":"auto"}`},
		{EndpointResponses, `{"model":"m","input":"x","max_output_tokens":10,"tools":[{"type":"function","name":"f"},{"type":"web_search"},{"type":"local_shell"}],"tool_choice":"required","reasoning":{"effort":"minimal","summary":"auto"},"text":{"format":{"type":"json_schema","name":"x","schema":{}},"verbosity":"high"},"include":["reasoning.encrypted_content"],"truncation":"auto","service_tier":"priority","top_p":0.5}`},
		{EndpointResponses, `{"model":"m","input":"x","reasoning":{"effort":"none","generate_summary":"concise"},"text":{"format":{"type":"json_object"}},"tool_choice":{"type":"function","name":"f"}}`},
	}
	eps := []Endpoint{EndpointChat, EndpointMessages, EndpointResponses}
	judged := map[string]bool{}
	for i := 0; i < 3000+len(extra); i++ {
		var body string
		ep := eps[r.Intn(3)]
		if i < len(extra) {
			body, ep = extra[i].body, extra[i].ep
		} else {
			body = oGenBody(r)
		}
		var top map[string]any
		if json.Unmarshal([]byte(body), &top) != nil {
			continue
		}
		cls, err := Classify([]byte(body), ep)
		if err != nil {
			continue
		}
		for _, v := range cls.Values {
			if v.Class == ClassUnknown {
				continue // refused everywhere; a case variant sits under another spelling
			}
			found := false
			for _, f := range BodyFields(ep, v.Param) {
				if hasPath(top, f) {
					found = true
				}
			}
			if !found {
				t.Fatalf("ep %s body %s: %s (%s) at none of %v", ep, body, v.Param, v.Class, BodyFields(ep, v.Param))
			}
			judged[v.Param] = true
		}
	}
	// The hand-written bodies reach every parameter the catalog judges by
	// value, so a new spelling read from elsewhere would be caught here.
	for _, want := range []string{"tools", "tool_choice", "parallel_tool_calls", "function_call", "functions", "response_format",
		"text.format", "output_config.format", "output_config.effort", "reasoning_effort", "reasoning.effort", "reasoning.summary",
		"thinking.type", "thinking.budget_tokens", "thinking.display", "stop", "stop_sequences", "service_tier", "logprobs",
		"top_logprobs", "n", "web_search_options", "enable_search", "include", "truncation", "text.verbosity", "verbosity",
		"temperature", "top_k", "logit_bias", "chat_template_kwargs.enable_thinking", "chat_template_kwargs.thinking_budget"} {
		if !judged[want] {
			t.Errorf("no body judged %s", want)
		}
	}
}

// A row that refuses tool_choice "auto" while the same object carries a
// forwarded disable_parallel_tool_use is avoided: the object cannot be
// removed, so the row would get the value it refuses. A row that only
// ignores "auto", or a request without the member, keeps the Drop.
func TestPlanRefusedToolChoiceHolder(t *testing.T) {
	rs := mustParse(t, bundle(1, "", `{"identity":"a","model":"m","params":{"tool_choice":{"auto":"rejected"},"parallel_tool_calls":"supported","tools":{"function":"supported"}}},
		{"identity":"b","model":"m","params":{"tool_choice":{"auto":"ignored"},"parallel_tool_calls":"supported","tools":{"function":"supported"}}}`))
	rows := []RowKey{{Identity: "a", Model: "m"}, {Identity: "b", Model: "m"}}
	held := []byte(`{"model":"m","max_tokens":10,"messages":[],"tools":[{"name":"f","input_schema":{}}],"tool_choice":{"type":"auto","disable_parallel_tool_use":true}}`)
	p, err := Plan(rs, held, EndpointMessages, rows, PlanOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if p.Rows[0].Servable || !p.Rows[1].Servable {
		t.Fatalf("servable a=%v b=%v", p.Rows[0].Servable, p.Rows[1].Servable)
	}
	for _, d := range p.Rows[0].Decisions {
		if d.Param == "tool_choice" && d.Do != Avoid {
			t.Fatalf("a: tool_choice %v", d.Do)
		}
	}
	// A row that drops parallel_tool_calls too removes both: no avoid.
	both := mustParse(t, bundle(1, "", `{"identity":"c","model":"m","params":{"tool_choice":{"auto":"rejected"},"parallel_tool_calls":"ignored","tools":{"function":"supported"}}}`))
	p, err = Plan(both, held, EndpointMessages, []RowKey{{Identity: "c", Model: "m"}}, PlanOptions{})
	if err != nil || !p.Rows[0].Servable {
		t.Fatalf("c drops both: err %v %+v", err, p.Rows)
	}
	// On chat, tool_choice "auto" is a string beside parallel_tool_calls,
	// not a holder: refusing "auto" stays a Drop.
	chat := []byte(`{"model":"m","messages":[],"tools":[{"type":"function","function":{"name":"f"}}],"tool_choice":"auto","parallel_tool_calls":false}`)
	p, err = Plan(rs, chat, EndpointChat, rows, PlanOptions{})
	if err != nil || !p.Rows[0].Servable {
		t.Fatalf("chat: err %v %+v", err, p.Rows[0].Decisions)
	}
	// parallel_tool_calls already avoided (a string, not a boolean): the row
	// is unservable for that, and tool_choice stays a Drop.
	bad := []byte(`{"model":"m","max_tokens":10,"messages":[],"tools":[{"name":"f","input_schema":{}}],"tool_choice":{"type":"auto","disable_parallel_tool_use":"true"}}`)
	p, _ = Plan(rs, bad, EndpointMessages, rows[:1], PlanOptions{})
	for _, d := range p.Rows[0].Decisions {
		if d.Param == "tool_choice" && d.Do != Drop {
			t.Fatalf("tool_choice beside an avoided parallel_tool_calls: %v", d.Do)
		}
	}
	// Without the member, refusing "auto" is a plain Drop.
	plain := []byte(`{"model":"m","max_tokens":10,"messages":[],"tools":[{"name":"f","input_schema":{}}],"tool_choice":{"type":"auto"}}`)
	p, err = Plan(rs, plain, EndpointMessages, rows, PlanOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if !p.Rows[0].Servable {
		t.Fatalf("a without the member: %+v", p.Rows[0].Decisions)
	}
}

// On /v1/messages, tool_choice {"type":"auto","disable_parallel_tool_use":true}
// carries two values in one field: a row can drop the first (auto) and
// forward the second. BodyFields' fields overlap there, which is what its
// doc tells a caller to resolve (keep the object); pin the overlap so the doc
// stays true.
func TestBodyFieldsOverlapOnMessages(t *testing.T) {
	rs := mustParse(t, bundle(1, "", `{"identity":"a","model":"m","params":{"tool_choice":{"auto":"ignored"},"parallel_tool_calls":"supported","tools":{"function":"supported"}}}`))
	body := []byte(`{"model":"m","max_tokens":10,"messages":[],"tools":[{"name":"f","input_schema":{}}],"tool_choice":{"type":"auto","disable_parallel_tool_use":true}}`)
	p, err := Plan(rs, body, EndpointMessages, []RowKey{{Identity: "a", Model: "m"}}, PlanOptions{})
	if err != nil {
		t.Fatal(err)
	}
	do := map[string]Disposition{}
	for _, d := range p.Rows[0].Decisions {
		do[d.Param] = d.Do
	}
	if do["tool_choice"] != Drop || do["parallel_tool_calls"] != Forward {
		t.Fatalf("decisions %v", do)
	}
	tc, ptc := BodyFields(EndpointMessages, "tool_choice"), BodyFields(EndpointMessages, "parallel_tool_calls")
	overlap := false
	for _, a := range tc {
		for _, b := range ptc {
			if strings.HasPrefix(b, a+".") {
				overlap = true
			}
		}
	}
	if !overlap {
		t.Fatalf("tool_choice %v and parallel_tool_calls %v no longer overlap: update BodyFields' doc", tc, ptc)
	}
}

func hasPath(obj map[string]any, path string) bool {
	head, rest, nested := strings.Cut(path, ".")
	v, ok := obj[head]
	if !ok {
		return false
	}
	if !nested {
		return true
	}
	m, ok := v.(map[string]any)
	return ok && hasPath(m, rest)
}

// A thinking.type that becomes adaptive takes its budget away: the budget no
// longer reaches the upstream, so it neither avoids nor truncates the row.
func TestPlanBudgetGoesWithAdaptive(t *testing.T) {
	rs := mustParse(t, bundle(1, "", `{"identity":"a","model":"m","params":{
		"thinking.type":{"enabled":"translate:thinking:adaptive"},"thinking.budget_tokens":"supported",
		"max_tokens":{"limits":{"max":8000}}}}`))
	// over the cap, so it is cut: the cut would leave less than AnswerRoom above
	// a budget that reached the upstream
	body := []byte(`{"max_tokens":20000,"thinking":{"type":"enabled","budget_tokens":7900}}`)
	p, err := Plan(rs, body, EndpointMessages, []RowKey{{Identity: "a", Model: "m"}}, PlanOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if !p.Rows[0].Servable || p.Rows[0].TruncateTo != 8000 {
		t.Fatalf("the budget goes with adaptive: want servable, cut to 8000; got %+v", p.Rows[0])
	}
	// the same budget on a row that keeps "enabled" leaves too little room (AnswerRoom)
	rs2 := mustParse(t, bundle(1, "", `{"identity":"a","model":"m","params":{
		"thinking.type":{"enabled":"supported"},"thinking.budget_tokens":"supported",
		"max_tokens":{"limits":{"max":8000}}}}`))
	p, _ = Plan(rs2, body, EndpointMessages, []RowKey{{Identity: "a", Model: "m"}}, PlanOptions{})
	if p.Rows[0].Servable {
		t.Fatalf("without the switch the budget still counts: want avoided; got %+v", p.Rows[0])
	}
}
