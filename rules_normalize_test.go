package paramnorm

import (
	"bytes"
	"encoding/json"
	"errors"
	"reflect"
	"strings"
	"testing"
)

// allRules is every category on, the rules included (the broker's).
var allRules = Options{Translate: On, Drop: On, CapOutput: On, Rules: On}

var (
	nwrGLM   = RowKey{Model: "glm-5.3", Address: "0xD179F4526064846dE9a9E9D93683AF75CB72E503"}
	nwrFlash = RowKey{Model: "glm-5.3-flash", Address: "0x2161583F7Ba3A01C011987e418f8cE957649348c"}
	nwrOGM   = RowKey{Model: "0GM-1.0-35B-A3B", Address: "0xf4FB8d2bD856e672b5f9848b0eD235A20079B250"}
	nwrSIA   = RowKey{Model: "0GM-1.0-35B-A3B-SIA", Address: "0x15aDd680050Ecd0B25eb7d480e7BB1f48594Eabe"}
	nwrOCR   = RowKey{Model: "Unlimited-OCR", Address: "0x54aCA19a4CA09B1F9b5b710531FE5717E1C8bB4a"}
	// A broker no built-in row names.
	nwrOther = RowKey{Model: "some-model", Address: "0x1111111111111111111111111111111111111111"}
)

// Config rows as the broker maps them (ModelInfo): glm's template takes
// low / high / max under chat_template_kwargs; 0GM is an on / off switch.
// The caps are deliberately not the rules' so that a test can tell them apart,
// and above them: a lower one is the cap used (TestNormalizeWithRulesCapIsTheSmaller).
func nwrGLMRow() *Row {
	return &Row{
		SupportedParameters:   []string{"reasoning_effort", "chat_template_kwargs", "max_tokens"},
		ReasoningEffortLevels: []string{"low", "high", "max"},
		MaxCompletionTokens:   50000,
	}
}

func nwrOnOffRow() *Row {
	return &Row{SupportedParameters: []string{"reasoning_effort", "chat_template_kwargs", "max_tokens"}, MaxCompletionTokens: 50000}
}

func builtinForTest(t *testing.T) *Ruleset {
	t.Helper()
	rs, err := BuiltinRuleset()
	if err != nil {
		t.Fatal(err)
	}
	return rs
}

func jsonEq(t *testing.T, got []byte, want string) bool {
	t.Helper()
	var g, w any
	if err := json.Unmarshal(got, &g); err != nil {
		t.Fatalf("got %s: %v", got, err)
	}
	if err := json.Unmarshal([]byte(want), &w); err != nil {
		t.Fatalf("want %s: %v", want, err)
	}
	return reflect.DeepEqual(g, w)
}

func TestNormalizeWithRulesBrokerRows(t *testing.T) {
	rs := builtinForTest(t)
	for _, c := range []struct {
		name     string
		key      RowKey
		row      *Row
		format   string
		in, want string
		outcome  RulesOutcome
		fromRule bool
		changes  int // RuleChanges
	}{
		{"glm minimal is low", nwrGLM, nwrGLMRow(), APIFormatOpenAI,
			`{"reasoning_effort":"minimal","max_tokens":10}`,
			`{"max_tokens":10,"chat_template_kwargs":{"enable_thinking":true,"reasoning_effort":"low"}}`, RulesPlanned, true, 1},
		// A config with only on/off (no levels): minimal is off there, the
		// rules' level put back to minimal (Kai 12-15, plan A).
		{"glm minimal on an on/off config is off", nwrGLM, nwrOnOffRow(), APIFormatOpenAI,
			`{"reasoning_effort":"minimal","max_tokens":10}`,
			`{"max_tokens":10,"chat_template_kwargs":{"enable_thinking":false}}`, RulesPlanned, true, 0},
		{"glm minimal on an on/off config, other rule changes kept", nwrGLM, nwrOnOffRow(), APIFormatOpenAI,
			`{"reasoning_effort":"minimal","parallel_tool_calls":false,"max_tokens":10}`,
			`{"max_tokens":10,"chat_template_kwargs":{"enable_thinking":false}}`, RulesPlanned, true, 1},
		{"0GM off and minimal on an on/off config: the off as the rules write it", nwrOGM, nwrOnOffRow(), APIFormatOpenAI,
			`{"reasoning_effort":"minimal","thinking":{"type":"disabled"},"max_tokens":10}`,
			`{"max_tokens":10,"chat_template_kwargs":{"enable_thinking":false}}`, RulesPlanned, true, 2},
		{"glm minimal on a config with no switch: the rules' level as written", nwrGLM,
			&Row{SupportedParameters: []string{"reasoning_effort", "max_tokens"}, MaxCompletionTokens: 50000}, APIFormatOpenAI,
			`{"reasoning_effort":"minimal","max_tokens":10}`,
			`{"reasoning_effort":"low","max_tokens":10}`, RulesPlanned, true, 1},
		{"glm minimal on an on/off config beside thinking enabled: on", nwrGLM, nwrOnOffRow(), APIFormatOpenAI,
			`{"reasoning_effort":"minimal","enable_thinking":true,"max_tokens":10}`,
			`{"max_tokens":10,"enable_thinking":true,"chat_template_kwargs":{"enable_thinking":true}}`, RulesPlanned, true, 1},
		{"0GM minimal beside thinking enabled thinks", nwrOGM, nwrOnOffRow(), APIFormatOpenAI,
			`{"reasoning_effort":"minimal","thinking":{"type":"enabled"},"max_tokens":10}`,
			`{"max_tokens":10,"thinking":{"type":"enabled"},"chat_template_kwargs":{"enable_thinking":true}}`, RulesPlanned, true, 0},
		{"glm minimal on an on/off config, native switch off set by the client: the rules' level", nwrGLM, nwrOnOffRow(), APIFormatOpenAI,
			`{"reasoning_effort":"minimal","chat_template_kwargs":{"enable_thinking":false},"max_tokens":10}`,
			`{"reasoning_effort":"low","chat_template_kwargs":{"enable_thinking":false},"max_tokens":10}`, RulesPlanned, true, 1},
		{"glm minimal on an on/off config keeps a large seed", nwrGLM, nwrOnOffRow(), APIFormatOpenAI,
			`{"reasoning_effort":"minimal","seed":12345678901234567890123,"max_tokens":10}`,
			`{"seed":12345678901234567890123,"max_tokens":10,"chat_template_kwargs":{"enable_thinking":false}}`, RulesPlanned, true, 0},
		{"glm minimal on an enable_thinking config with levels (it cannot write them): off", nwrGLM,
			&Row{SupportedParameters: []string{"reasoning_effort", "enable_thinking", "max_tokens"}, ReasoningEffortLevels: []string{"low", "high"}, MaxCompletionTokens: 50000}, APIFormatOpenAI,
			`{"reasoning_effort":"minimal","max_tokens":10}`,
			`{"max_tokens":10,"enable_thinking":false}`, RulesPlanned, true, 0},
		{"glm medium on an on/off config thinks", nwrGLM, nwrOnOffRow(), APIFormatOpenAI,
			`{"reasoning_effort":"medium","max_tokens":10}`,
			`{"max_tokens":10,"chat_template_kwargs":{"enable_thinking":true}}`, RulesPlanned, true, 1},
		{"glm minimal on an on/off config, native switch set by the client", nwrGLM, nwrOnOffRow(), APIFormatOpenAI,
			`{"reasoning_effort":"minimal","chat_template_kwargs":{"enable_thinking":true},"max_tokens":10}`,
			`{"reasoning_effort":"low","chat_template_kwargs":{"enable_thinking":true},"max_tokens":10}`, RulesPlanned, true, 1},
		{"flash minimal is low", nwrFlash, nwrGLMRow(), APIFormatOpenAI,
			`{"reasoning_effort":"minimal","max_tokens":10}`,
			`{"max_tokens":10,"chat_template_kwargs":{"enable_thinking":true,"reasoning_effort":"low"}}`, RulesPlanned, true, 1},
		{"glm medium is low", nwrGLM, nwrGLMRow(), APIFormatOpenAI,
			`{"reasoning_effort":"medium","max_tokens":10}`,
			`{"max_tokens":10,"chat_template_kwargs":{"enable_thinking":true,"reasoning_effort":"low"}}`, RulesPlanned, true, 1},
		{"glm none is sent as before (the row cannot turn off)", nwrGLM, nwrGLMRow(), APIFormatOpenAI,
			`{"reasoning_effort":"none","max_tokens":10}`,
			`{"max_tokens":10,"chat_template_kwargs":{"enable_thinking":false}}`, RulesPlanned, true, 0},
		{"glm parallel_tool_calls is dropped", nwrGLM, nwrGLMRow(), APIFormatOpenAI,
			`{"parallel_tool_calls":false,"max_tokens":10}`,
			`{"max_tokens":10}`, RulesPlanned, true, 1},
		{"0GM top-level enable_thinking off is left (the broker drops it first)", nwrOGM, nwrOnOffRow(), APIFormatOpenAI,
			`{"enable_thinking":false,"max_tokens":10}`,
			`{"enable_thinking":false,"max_tokens":10}`, RulesPlanned, true, 0},
		{"0GM thinking disabled is written in chat_template_kwargs", nwrOGM, nwrOnOffRow(), APIFormatOpenAI,
			`{"thinking":{"type":"disabled"},"max_tokens":10}`,
			`{"max_tokens":10,"chat_template_kwargs":{"enable_thinking":false}}`, RulesPlanned, true, 1},
		{"SIA thinking disabled, seed dropped", nwrSIA, nwrOnOffRow(), APIFormatOpenAI,
			`{"thinking":{"type":"disabled"},"seed":1,"max_tokens":10}`,
			`{"max_tokens":10,"chat_template_kwargs":{"enable_thinking":false}}`, RulesPlanned, true, 2},
		{"0GM minimal is off (an on/off row)", nwrOGM, nwrOnOffRow(), APIFormatOpenAI,
			`{"reasoning_effort":"minimal","max_tokens":10}`,
			`{"max_tokens":10,"chat_template_kwargs":{"enable_thinking":false}}`, RulesPlanned, true, 0},
		{"0GM low thinks (an on/off row)", nwrOGM, nwrOnOffRow(), APIFormatOpenAI,
			`{"reasoning_effort":"low","max_tokens":10}`,
			`{"max_tokens":10,"chat_template_kwargs":{"enable_thinking":true}}`, RulesPlanned, true, 0},
		// The output cap is the rules' for the surface where the Row's is above it.
		{"0GM cap from the rules", nwrOGM, nwrOnOffRow(), APIFormatOpenAI,
			`{"max_tokens":100000}`, `{"max_tokens":32768}`, RulesPlanned, true, 0},
		{"SIA cap from the rules", nwrSIA, nwrOnOffRow(), APIFormatOpenAI,
			`{"max_tokens":100000}`, `{"max_tokens":8192}`, RulesPlanned, true, 0},
		{"rules cap injected when none is sent", nwrSIA, nwrOnOffRow(), APIFormatOpenAI,
			`{}`, `{"max_tokens":8192}`, RulesPlanned, true, 0},
		{"under the rules cap: as sent", nwrOGM, nwrOnOffRow(), APIFormatOpenAI,
			`{"max_tokens":5000}`, `{"max_tokens":5000}`, RulesPlanned, true, 0},
		{"0GM on messages: the messages row's cap", nwrOGM, nwrOnOffRow(), APIFormatAnthropic,
			`{"max_tokens":100000}`, `{"max_tokens":32768}`, RulesPlanned, true, 0},
		// OCR has no messages row: its chat cap does not answer for messages.
		{"OCR on messages: the Row's cap", nwrOCR, &Row{MaxCompletionTokens: 50000}, APIFormatAnthropic,
			`{"max_tokens":100000}`, `{"max_tokens":50000}`, RulesNone, false, 0},
		{"same model at another address: the Row alone", RowKey{Model: "glm-5.3", Address: "0x1111111111111111111111111111111111111111"}, nwrGLMRow(), APIFormatOpenAI,
			`{"reasoning_effort":"minimal","max_tokens":100000,"parallel_tool_calls":false}`,
			`{"max_tokens":50000,"parallel_tool_calls":false,"chat_template_kwargs":{"enable_thinking":true,"reasoning_effort":"low"}}`, RulesNone, false, 0},
		// A broker no rule names: Normalize from the Row, as before.
		{"unnamed row: the Row's cap and levels", nwrOther, nwrGLMRow(), APIFormatOpenAI,
			`{"reasoning_effort":"minimal","max_tokens":100000,"parallel_tool_calls":false}`,
			`{"max_tokens":50000,"parallel_tool_calls":false,"chat_template_kwargs":{"enable_thinking":true,"reasoning_effort":"low"}}`, RulesNone, false, 0},
		{"a surface with no rules", nwrGLM, nwrGLMRow(), "",
			`{"reasoning_effort":"minimal","max_tokens":100000,"parallel_tool_calls":false}`,
			`{"max_tokens":50000,"parallel_tool_calls":false,"chat_template_kwargs":{"enable_thinking":true,"reasoning_effort":"low"}}`, RulesNone, false, 0},
		{"a key rule data cannot name", RowKey{Model: "glm-5.3"}, nwrGLMRow(), APIFormatOpenAI,
			`{"max_tokens":100000,"parallel_tool_calls":false}`,
			`{"max_tokens":50000,"parallel_tool_calls":false}`, RulesNone, false, 0},
		{"a body that is not an object", nwrGLM, nwrGLMRow(), APIFormatOpenAI,
			`[1]`, `[1]`, RulesPlanned, true, 0},
		// A value the library cannot read stops every rule change.
		{"unreadable value", nwrGLM, nwrGLMRow(), APIFormatOpenAI,
			`{"parallel_tool_calls":false,"Temperature":1,"max_tokens":10}`,
			`{"parallel_tool_calls":false,"Temperature":1,"max_tokens":10}`, RulesUnreadable, true, 0},
	} {
		t.Run(c.name, func(t *testing.T) {
			res, err := NormalizeWithRules(Request{Body: []byte(c.in), Format: c.format}, rs, c.key, c.row, allRules)
			if err != nil && c.in != `[1]` {
				t.Fatal(err)
			}
			if c.in == `[1]` {
				if res.Rules != c.outcome {
					t.Errorf("outcome %q, want %q", res.Rules, c.outcome)
				}
				return
			}
			if !jsonEq(t, res.Body, c.want) {
				t.Errorf("body %s, want %s", res.Body, c.want)
			}
			if res.Rules != c.outcome || res.CapFromRules != c.fromRule || len(res.RuleChanges) != c.changes {
				t.Errorf("outcome %q capFromRules %v changes %+v; want %q %v %d", res.Rules, res.CapFromRules, res.RuleChanges, c.outcome, c.fromRule, c.changes)
			}
			for _, ch := range res.RuleChanges {
				if ch.Step != StepRules {
					t.Errorf("rule change with step %q", ch.Step)
				}
			}
		})
	}
}

// CapOutput off: no cap from anywhere, and none is reported as the rules'.
func TestNormalizeWithRulesCapOff(t *testing.T) {
	rs := builtinForTest(t)
	res, err := NormalizeWithRules(Request{Body: []byte(`{"max_tokens":100000}`), Format: APIFormatOpenAI}, rs, nwrSIA, nwrOnOffRow(), Options{Translate: On, Rules: On})
	if err != nil {
		t.Fatal(err)
	}
	if !jsonEq(t, res.Body, `{"max_tokens":100000}`) || res.CapFromRules {
		t.Errorf("%s capFromRules %v", res.Body, res.CapFromRules)
	}
}

// The cap is the smaller of the rules' and the Row's: a caller can lower what
// the rules say the row takes (to protect its engine), never raise it. On
// both surfaces, clamped and injected, and where the rules part fails or the
// body is too large to plan.
func TestNormalizeWithRulesCapIsTheSmaller(t *testing.T) {
	rs := builtinForTest(t)
	pad := strings.Repeat("a", MaxRulesBody)
	for _, c := range []struct {
		name     string
		rowCap   int
		in       string
		want     int64
		fromRule bool
	}{
		{"Row lower: clamped to it", 16384, `"max_tokens":100000`, 16384, false},
		{"Row lower: a value between the two is clamped", 16384, `"max_tokens":20000`, 16384, false},
		{"Row lower: injected", 16384, `"seed":1`, 16384, false},
		{"Row lower: a smaller request is as sent", 16384, `"max_tokens":512`, 512, false},
		{"Row one below", 32767, `"max_tokens":100000`, 32767, false},
		{"equal: the rules'", 32768, `"max_tokens":100000`, 32768, true},
		{"Row one above", 32769, `"max_tokens":100000`, 32768, true},
		{"Row higher: injected", 50000, `"seed":1`, 32768, true},
		{"Row with none", 0, `"max_tokens":100000`, 32768, true},
		{"Row negative: none", -1, `"max_tokens":100000`, 32768, true},
		{"Row lower, body too large to plan", 16384, `"max_tokens":100000,"pad":"` + pad + `"`, 16384, false},
	} {
		for _, format := range []string{APIFormatOpenAI, APIFormatAnthropic} {
			row := nwrGLMRow()
			row.MaxCompletionTokens = c.rowCap
			res, err := NormalizeWithRules(Request{Body: []byte("{" + c.in + "}"), Format: format}, rs, nwrGLM, row, allRules)
			if err != nil {
				t.Fatalf("%s %s: %v", c.name, format, err)
			}
			var got struct {
				MaxTokens int64 `json:"max_tokens"`
			}
			if err := json.Unmarshal(res.Body, &got); err != nil {
				t.Fatal(err)
			}
			if got.MaxTokens != c.want || res.CapFromRules != c.fromRule || row.MaxCompletionTokens != c.rowCap {
				t.Errorf("%s %s: max_tokens %d capFromRules %v row %d; want %d %v", c.name, format, got.MaxTokens, res.CapFromRules, row.MaxCompletionTokens, c.want, c.fromRule)
			}
		}
	}

	// The levels still come from the rules on a Row whose cap is lower.
	row := nwrGLMRow()
	row.ReasoningEffortLevels, row.MaxCompletionTokens = []string{"low", "high"}, 16384
	res, err := NormalizeWithRules(Request{Body: []byte(`{"reasoning_effort":"max","max_tokens":100000}`), Format: APIFormatOpenAI}, rs, nwrGLM, row, allRules)
	if err != nil || res.CapFromRules || !res.LevelsFromRules || !jsonEq(t, res.Body, `{"max_tokens":16384,"chat_template_kwargs":{"enable_thinking":true,"reasoning_effort":"max"}}`) {
		t.Errorf("levels: %s cap %v levels %v %v", res.Body, res.CapFromRules, res.LevelsFromRules, err)
	}

	// The rules part failing keeps the lower cap too.
	defer func(p func(*Ruleset, []byte, Endpoint, []RowKey, PlanOptions) (PlanResult, error)) { planRules = p }(planRules)
	planRules = func(*Ruleset, []byte, Endpoint, []RowKey, PlanOptions) (PlanResult, error) { panic("plan") }
	res, err = NormalizeWithRules(Request{Body: []byte(`{"max_tokens":100000}`), Format: APIFormatOpenAI}, rs, nwrGLM, row, allRules)
	if err != nil || res.Rules != RulesFailed || res.CapFromRules || !jsonEq(t, res.Body, `{"max_tokens":16384}`) {
		t.Errorf("failed: %q %s cap %v %v", res.Rules, res.Body, res.CapFromRules, err)
	}
}

// The Row is not changed by taking the rules' cap (callers keep one per entry).
func TestNormalizeWithRulesLeavesRow(t *testing.T) {
	rs := builtinForTest(t)
	row := nwrOnOffRow()
	before := *row
	if _, err := NormalizeWithRules(Request{Body: []byte(`{"max_tokens":100000}`), Format: APIFormatOpenAI}, rs, nwrSIA, row, allRules); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(*row, before) {
		t.Errorf("row changed: %+v", *row)
	}
	// A Row with no cap spelling (nil, or none declared): the rules' cap is
	// injected as Normalize injects the Row's, under max_tokens.
	for _, r := range []*Row{nil, {}, {SupportedParameters: []string{"reasoning_effort"}}} {
		res, err := NormalizeWithRules(Request{Body: []byte(`{"seed":1}`), Format: APIFormatOpenAI}, rs, nwrSIA, r, allRules)
		if err != nil || !jsonEq(t, res.Body, `{"max_tokens":8192}`) || !res.CapFromRules {
			t.Errorf("row %+v: %s %v %v", r, res.Body, res.CapFromRules, err)
		}
	}
	// With one declared, the rules' cap holds even with no cap in the Row.
	for _, spelling := range []string{"max_tokens", "max_completion_tokens"} {
		res, err := NormalizeWithRules(Request{Body: []byte(`{"max_tokens":100000}`), Format: APIFormatOpenAI}, rs, nwrSIA, &Row{SupportedParameters: []string{spelling}}, allRules)
		if err != nil || !res.CapFromRules || !strings.Contains(string(res.Body), `:8192`) {
			t.Errorf("%s: %s %v", spelling, res.Body, err)
		}
	}
}

// Over MaxRulesBody the body is not planned; the rules' cap still holds.
func TestNormalizeWithRulesTooLarge(t *testing.T) {
	rs := builtinForTest(t)
	pad := strings.Repeat("a", MaxRulesBody)
	in := []byte(`{"parallel_tool_calls":false,"max_tokens":100000,"messages":[{"role":"user","content":"` + pad + `"}]}`)
	res, err := NormalizeWithRules(Request{Body: in, Format: APIFormatOpenAI}, rs, nwrGLM, nwrGLMRow(), allRules)
	if err != nil {
		t.Fatal(err)
	}
	if res.Rules != RulesTooLarge || !res.CapFromRules || len(res.RuleChanges) != 0 {
		t.Fatalf("%q %v %+v", res.Rules, res.CapFromRules, res.RuleChanges)
	}
	if !bytes.Contains(res.Body, []byte(`"parallel_tool_calls":false`)) || !bytes.Contains(res.Body, []byte(`"max_tokens":32768`)) {
		t.Errorf("body head %s", res.Body[:80])
	}
	// At the limit exactly, it is planned.
	small := []byte(`{"parallel_tool_calls":false,"max_tokens":10,"messages":[{"role":"user","content":"x"}]}`)
	at := append(small[:len(small)-3:len(small)-3], []byte(strings.Repeat(" ", MaxRulesBody-len(small)))...)
	at = append(at, small[len(small)-3:]...)
	if len(at) != MaxRulesBody {
		t.Fatalf("len %d", len(at))
	}
	res, err = NormalizeWithRules(Request{Body: at, Format: APIFormatOpenAI}, rs, nwrGLM, nwrGLMRow(), allRules)
	if err != nil || res.Rules != RulesPlanned || len(res.RuleChanges) != 1 {
		t.Errorf("at the limit: %q %+v %v", res.Rules, res.RuleChanges, err)
	}
}

// The rules part failing or panicking leaves the body to Normalize as it
// came, with the rules' cap still in force: the request is never failed for
// it, and the engine is never left without a cap.
func TestNormalizeWithRulesFailure(t *testing.T) {
	rs := builtinForTest(t)
	defer func(p func(*Ruleset, []byte, Endpoint, []RowKey, PlanOptions) (PlanResult, error)) { planRules = p }(planRules)
	in := []byte(`{"parallel_tool_calls":false,"reasoning_effort":"minimal","max_tokens":100000}`)
	want := `{"parallel_tool_calls":false,"max_tokens":32768,"chat_template_kwargs":{"enable_thinking":true,"reasoning_effort":"low"}}`

	boom := errors.New("boom")
	planRules = func(*Ruleset, []byte, Endpoint, []RowKey, PlanOptions) (PlanResult, error) { return PlanResult{}, boom }
	res, err := NormalizeWithRules(Request{Body: in, Format: APIFormatOpenAI}, rs, nwrGLM, nwrGLMRow(), allRules)
	if err != nil || res.Rules != RulesFailed || !errors.Is(res.RulesErr, boom) || res.RulesPanicked || res.LevelsFromRules {
		t.Fatalf("error: %q %v %v %v %v", res.Rules, res.RulesErr, res.RulesPanicked, res.LevelsFromRules, err)
	}
	// An error after the cap was read keeps the rules' cap.
	if !jsonEq(t, res.Body, want) {
		t.Errorf("error: body %s", res.Body)
	}

	planRules = func(*Ruleset, []byte, Endpoint, []RowKey, PlanOptions) (PlanResult, error) { panic("quotes the body") }
	res, err = NormalizeWithRules(Request{Body: in, Format: APIFormatOpenAI}, rs, nwrGLM, nwrGLMRow(), allRules)
	if err != nil || res.Rules != RulesFailed || !res.RulesPanicked || res.RulesErr != nil || !res.CapFromRules {
		t.Fatalf("panic: %q %v %v %v %v", res.Rules, res.RulesErr, res.RulesPanicked, res.CapFromRules, err)
	}
	// A panic: nothing from the rules but their cap (the Row's levels).
	if !jsonEq(t, res.Body, want) {
		t.Errorf("panic: body %s", res.Body)
	}
	// Even with no cap in the Row (K26: the rules are the one copy).
	res, err = NormalizeWithRules(Request{Body: in, Format: APIFormatOpenAI}, rs, nwrGLM, &Row{SupportedParameters: []string{"max_tokens"}}, allRules)
	if err != nil || !jsonEq(t, res.Body, `{"parallel_tool_calls":false,"reasoning_effort":"minimal","max_tokens":32768}`) {
		t.Errorf("panic, no Row cap: %s %v", res.Body, err)
	}
}

// Where no rule names the row, NormalizeWithRules is Normalize.
func TestNormalizeWithRulesNoRulesIsNormalize(t *testing.T) {
	rs := builtinForTest(t)
	bodies := []string{
		`{}`, `{"max_tokens":5}`, `{"max_completion_tokens":5000}`, `{"reasoning_effort":"none"}`,
		`{"reasoning_effort":"xhigh","chat_template_kwargs":{"enable_thinking":true}}`,
		`{"enable_thinking":false,"seed":1,"parallel_tool_calls":true}`, `not json`, `[]`,
	}
	rows := []*Row{nil, nwrGLMRow(), nwrOnOffRow(), {SupportedParameters: []string{"thinking"}, ThinkingTypes: []string{"enabled", "disabled"}, MaxCompletionTokens: 7, RequestProfile: RequestProfileSGLang}}
	for _, rules := range []*Ruleset{nil, rs} {
		for _, row := range rows {
			for _, f := range []string{APIFormatOpenAI, APIFormatAnthropic, ""} {
				for _, b := range bodies {
					want, werr := Normalize(Request{Body: []byte(b), Format: f}, row, allRules)
					got, gerr := NormalizeWithRules(Request{Body: []byte(b), Format: f}, rules, nwrOther, row, allRules)
					if (werr == nil) != (gerr == nil) || !reflect.DeepEqual(got.Result, want) || got.Rules != RulesNone || got.CapFromRules {
						t.Errorf("rules %v row %+v %q %s: got %+v %v, want %+v %v", rules != nil, row, f, b, got, gerr, want, werr)
					}
				}
			}
		}
	}
}

func TestRulesetHasRules(t *testing.T) {
	rs := builtinForTest(t)
	for _, c := range []struct {
		key  RowKey
		ep   Endpoint
		want bool
	}{
		{nwrGLM, EndpointChat, true},
		{nwrGLM, EndpointMessages, true},
		{nwrOCR, EndpointChat, true},
		{nwrOCR, EndpointMessages, false}, // no OCR messages row
		{nwrSIA, EndpointMessages, false},
		{RowKey{Model: "glm-5.3", Address: "0x1111111111111111111111111111111111111111"}, EndpointChat, false}, // another address
		{RowKey{Model: "GLM-5.3", Address: nwrGLM.Address}, EndpointChat, false},                               // models are exact
		{RowKey{Model: "glm-5.3", Address: strings.ToUpper(nwrGLM.Address[2:])}, EndpointChat, false},
		{RowKey{Model: "glm-5.3", Address: "0x" + strings.ToUpper(nwrGLM.Address[2:])}, EndpointChat, true}, // addresses are not case-sensitive
		{nwrOther, EndpointChat, false},
	} {
		if got := rs.hasRules(c.key, c.ep); got != c.want {
			t.Errorf("%+v %s: %v, want %v", c.key, c.ep, got, c.want)
		}
	}
	var nilRS *Ruleset
	if nilRS.hasRules(nwrGLM, EndpointChat) {
		t.Error("nil ruleset")
	}
	fam, err := ParseRules([]byte(`{"schema":1,"version":1,"env":"any","families":[{"identity":"*","models":"x*","params":{"stop":"supported"}}],"rows":[]}`))
	if err != nil {
		t.Fatal(err)
	}
	if !fam.hasRules(RowKey{Model: "xyz", Address: nwrOther.Address}, EndpointChat) {
		t.Error("a family reaches the rows it matches")
	}
	if fam.hasRules(nwrOther, EndpointChat) {
		t.Error("a family does not reach a row it does not match")
	}
	// A row rule for every endpoint (no endpoint field), by address.
	all, err := ParseRules([]byte(`{"schema":1,"version":1,"env":"any","families":[],"rows":[{"address":"` + nwrGLM.Address + `","model":"glm-5.3","params":{"stop":"supported"}}]}`))
	if err != nil {
		t.Fatal(err)
	}
	if !all.hasRules(nwrGLM, EndpointChat) || !all.hasRules(nwrGLM, EndpointMessages) {
		t.Error("an all-endpoints row")
	}
	// An identity row.
	id, err := ParseRules([]byte(`{"schema":1,"version":1,"env":"any","families":[],"rows":[{"identity":"acme","model":"m","endpoint":"messages","params":{"stop":"supported"}}]}`))
	if err != nil {
		t.Fatal(err)
	}
	if !id.hasRules(RowKey{Identity: "acme", Model: "m"}, EndpointMessages) || id.hasRules(RowKey{Identity: "acme", Model: "m"}, EndpointChat) {
		t.Error("identity row by endpoint")
	}
}

// Options.Rules: Off is Normalize from the Row alone; DryRun reports what the
// rules would do and changes nothing for them (body and cap as with Off).
func TestNormalizeWithRulesSwitch(t *testing.T) {
	rs := builtinForTest(t)
	in := []byte(`{"reasoning_effort":"medium","parallel_tool_calls":false,"max_tokens":100000}`)
	off := allRules
	off.Rules = Off
	want, err := Normalize(Request{Body: in, Format: APIFormatOpenAI}, nwrGLMRow(), off)
	if err != nil {
		t.Fatal(err)
	}
	res, err := NormalizeWithRules(Request{Body: in, Format: APIFormatOpenAI}, rs, nwrGLM, nwrGLMRow(), off)
	if err != nil || !reflect.DeepEqual(res.Result, want) || res.Rules != RulesNone || res.CapFromRules || len(res.RuleChanges) != 0 {
		t.Errorf("off: %+v %v", res, err)
	}
	// The zero Options run nothing at all.
	res, err = NormalizeWithRules(Request{Body: in, Format: APIFormatOpenAI}, rs, nwrGLM, nwrGLMRow(), Options{})
	if err != nil || !bytes.Equal(res.Body, in) || res.Rules != RulesNone {
		t.Errorf("zero options: %s %q %v", res.Body, res.Rules, err)
	}
	dry := allRules
	dry.Rules = DryRun
	res, err = NormalizeWithRules(Request{Body: in, Format: APIFormatOpenAI}, rs, nwrGLM, nwrGLMRow(), dry)
	if err != nil || !reflect.DeepEqual(res.Result, want) || res.CapFromRules || !res.RulesDryRun || res.Rules != RulesPlanned || len(res.RuleChanges) != 2 {
		t.Errorf("dry run: %+v %v", res, err)
	}
}

// Outcomes the counters read, beyond the end-to-end table.
func TestNormalizeWithRulesOutcomes(t *testing.T) {
	rs := builtinForTest(t)
	run := func(key RowKey, row *Row, format, body string) RulesResult {
		t.Helper()
		res, err := NormalizeWithRules(Request{Body: []byte(body), Format: format}, rs, key, row, allRules)
		if err != nil {
			t.Fatalf("%s: %v", body, err)
		}
		return res
	}
	// A value the library cannot read, with nothing for the rules to do: not
	// "unreadable" (that is for changes it stopped).
	for _, b := range []string{
		`{"Temperature":1,"max_tokens":10}`,
		// values no rule covers do not count as something to do
		`{"Temperature":1,"temperature":0.5,"top_p":0.9,"frequency_penalty":0.1,"logit_bias":{"1":1},"max_tokens":10}`,
	} {
		if res := run(nwrGLM, nwrGLMRow(), APIFormatOpenAI, b); res.Rules != RulesPlanned || len(res.RuleChanges) != 0 {
			t.Errorf("unreadable, nothing to do %s: %q %+v", b, res.Rules, res.RuleChanges)
		}
	}
	// The rules ask for a rewrite Apply does not make: reported as skipped,
	// nothing changed, not unreadable.
	res := run(nwrGLM, &Row{MaxCompletionTokens: 50000}, APIFormatOpenAI, `{"reasoning_effort":"minimal","chat_template_kwargs":{"reasoning_effort":"high"},"max_tokens":10}`)
	if res.Rules != RulesPlanned || len(res.RuleChanges) != 0 || len(res.RuleSkipped) != 1 || res.RuleSkipped[0].Param != "reasoning_effort" {
		t.Errorf("skipped rewrite: %q %+v %+v", res.Rules, res.RuleChanges, res.RuleSkipped)
	}
	if !jsonEq(t, res.Body, `{"reasoning_effort":"minimal","chat_template_kwargs":{"reasoning_effort":"high"},"max_tokens":10}`) {
		t.Errorf("skipped rewrite: body %s", res.Body)
	}
	// A value the row cannot serve (SIA tools) does not stop its drops.
	res = run(nwrSIA, nil, APIFormatOpenAI, `{"tools":[{"type":"function","function":{"name":"f","parameters":{}}}],"seed":1,"max_tokens":10}`)
	if res.Rules != RulesPlanned || len(res.RuleChanges) != 1 || res.RuleChanges[0].Param != "seed" {
		t.Errorf("reject + drop: %q %+v", res.Rules, res.RuleChanges)
	}
	if !jsonEq(t, res.Body, `{"tools":[{"type":"function","function":{"name":"f","parameters":{}}}],"max_tokens":10}`) {
		t.Errorf("reject + drop: body %s", res.Body)
	}
	// The other built-in rewrites and drops, end to end.
	for _, c := range []struct {
		key      RowKey
		in, want string
	}{
		{nwrGLM, `{"reasoning_effort":"xhigh","max_tokens":10}`, `{"reasoning_effort":"high","max_tokens":10}`},
		{nwrFlash, `{"reasoning_effort":"xhigh","max_tokens":10}`, `{"reasoning_effort":"high","max_tokens":10}`},
		{nwrOGM, `{"parallel_tool_calls":false,"max_tokens":10}`, `{"max_tokens":10}`},
		{nwrFlash, `{"parallel_tool_calls":false,"max_tokens":10}`, `{"parallel_tool_calls":false,"max_tokens":10}`},
		{nwrOGM, `{"seed":1,"max_tokens":10}`, `{"seed":1,"max_tokens":10}`},
		{nwrOCR, `{"verbosity":"low","max_tokens":10}`, `{"max_tokens":10}`},
	} {
		if res := run(c.key, nil, APIFormatOpenAI, c.in); !jsonEq(t, res.Body, c.want) {
			t.Errorf("%s %s: %s, want %s", c.key.Model, c.in, res.Body, c.want)
		}
	}
	// The messages surface reaches Normalize as messages: the request
	// profile judges it in that surface's shape.
	res = run(nwrOGM, &Row{RequestProfile: RequestProfileSGLang}, APIFormatAnthropic, `{"thinking":{"type":"enabled","display":"updates"},"max_tokens":10}`)
	if !jsonEq(t, res.Body, `{"thinking":{"type":"enabled"},"max_tokens":10}`) {
		t.Errorf("messages profile: %s", res.Body)
	}
}

// Two off spellings on 0GM: the rule writes the native off, and Normalize,
// seeing a native switch already set, leaves reasoning_effort "none" as sent
// (as it does when a client sends chat_template_kwargs and "none" itself).
// Pinned so a change is deliberate; whether the engine accepts the leftover
// "none" is checked on staging.
func TestNormalizeWithRulesTwoOffSpellings(t *testing.T) {
	rs := builtinForTest(t)
	res, err := NormalizeWithRules(Request{Body: []byte(`{"thinking":{"type":"disabled"},"reasoning_effort":"none","max_tokens":10}`), Format: APIFormatOpenAI}, rs, nwrOGM, nwrOnOffRow(), allRules)
	if err != nil || !jsonEq(t, res.Body, `{"reasoning_effort":"none","max_tokens":10,"chat_template_kwargs":{"enable_thinking":false}}`) {
		t.Errorf("%s %v", res.Body, err)
	}
	same, err := Normalize(Request{Body: []byte(`{"chat_template_kwargs":{"enable_thinking":false},"reasoning_effort":"none","max_tokens":10}`), Format: APIFormatOpenAI}, nwrOnOffRow(), allOn)
	if err != nil || !jsonEq(t, same.Body, `{"reasoning_effort":"none","max_tokens":10,"chat_template_kwargs":{"enable_thinking":false}}`) {
		t.Errorf("without rules: %s %v", same.Body, err)
	}
}

// A key rule data cannot name gets no rules, even where families would reach
// every row.
func TestNormalizeWithRulesInvalidKey(t *testing.T) {
	fam, err := ParseRules([]byte(`{"schema":1,"version":1,"env":"any","families":[{"identity":"*","models":"*","params":{"seed":"ignored"}}],"rows":[]}`))
	if err != nil {
		t.Fatal(err)
	}
	in := []byte(`{"seed":1,"max_tokens":10}`)
	// A valid key: the family reaches it and drops seed.
	if res, err := NormalizeWithRules(Request{Body: in, Format: APIFormatOpenAI}, fam, RowKey{Model: "m", Address: nwrGLM.Address}, nil, allRules); err != nil || res.Rules != RulesPlanned || !jsonEq(t, res.Body, `{"max_tokens":10}`) {
		t.Fatalf("valid key: %q %s %v", res.Rules, res.Body, err)
	}
	res, err := NormalizeWithRules(Request{Body: in, Format: APIFormatOpenAI}, fam, RowKey{Model: "m"}, nil, allRules)
	if err != nil || res.Rules != RulesNone || !bytes.Equal(res.Body, in) {
		t.Errorf("%q %s %v", res.Rules, res.Body, err)
	}
}

// K26 (12-09, A'): on a row the rules name, the level is the rules'; the
// config only says how it is written. A Row whose levels disagree with the
// rules does not move the rules' level.
func TestNormalizeWithRulesLevelsFromRules(t *testing.T) {
	rs := builtinForTest(t)
	glmRow := func(levels ...string) *Row {
		r := nwrGLMRow()
		r.ReasoningEffortLevels = levels
		return r
	}
	for _, c := range []struct {
		name       string
		key        RowKey
		row        *Row
		opts       Options
		effort     string
		wantLevel  string // chat_template_kwargs.reasoning_effort, "" for none
		wantFromRS bool
	}{
		{"glm max, config lacks max: max", nwrGLM, glmRow("low", "high"), allRules, "max", "max", true},
		{"glm high, config has only medium: high", nwrGLM, glmRow("medium"), allRules, "high", "high", true},
		{"glm medium (rules: low), config has medium: low", nwrGLM, glmRow("low", "medium", "high"), allRules, "medium", "low", true},
		{"glm minimal (rules: low)", nwrGLM, glmRow("low", "high", "max"), allRules, "minimal", "low", true},
		{"config with no levels writes on/off only", nwrGLM, glmRow(), allRules, "max", "", false},
		{"0GM (on/off row) unchanged", nwrOGM, nwrOnOffRow(), allRules, "high", "", false},
		{"row the rules do not name: config levels", RowKey{Model: "glm-5.3", Address: "0x1111111111111111111111111111111111111111"}, glmRow("low", "high"), allRules, "max", "high", false},
		{"rules dry run: config levels", nwrGLM, glmRow("low", "high"), func() Options { o := allRules; o.Rules = DryRun; return o }(), "max", "high", false},
	} {
		t.Run(c.name, func(t *testing.T) {
			res, err := NormalizeWithRules(Request{Body: []byte(`{"reasoning_effort":"` + c.effort + `","max_tokens":10}`), Format: APIFormatOpenAI}, rs, c.key, c.row, c.opts)
			if err != nil {
				t.Fatal(err)
			}
			var got struct {
				CTK struct {
					Effort string `json:"reasoning_effort"`
				} `json:"chat_template_kwargs"`
			}
			if err := json.Unmarshal(res.Body, &got); err != nil {
				t.Fatal(err)
			}
			if got.CTK.Effort != c.wantLevel || res.LevelsFromRules != c.wantFromRS {
				t.Errorf("level %q (from rules %v), want %q (%v); body %s", got.CTK.Effort, res.LevelsFromRules, c.wantLevel, c.wantFromRS, res.Body)
			}
		})
	}
	// The caller's Row is not changed.
	r := glmRow("low", "high")
	if _, err := NormalizeWithRules(Request{Body: []byte(`{"reasoning_effort":"max"}`), Format: APIFormatOpenAI}, rs, nwrGLM, r, allRules); err != nil || len(r.ReasoningEffortLevels) != 2 {
		t.Errorf("Row changed: %v %v", r.ReasoningEffortLevels, err)
	}
}

// A panic in the parts of the rules outside the plan (finding the row, its
// levels) is caught like one in the plan: RulesFailed, the Row's handling.
func TestNormalizeWithRulesPanicOutsidePlan(t *testing.T) {
	rs := builtinForTest(t)
	in := []byte(`{"reasoning_effort":"max","parallel_tool_calls":false,"max_tokens":100000}`)
	row := &Row{SupportedParameters: []string{"reasoning_effort", "chat_template_kwargs", "max_tokens"}, ReasoningEffortLevels: []string{"low", "high"}, MaxCompletionTokens: 50000}
	want, err := Normalize(Request{Body: in, Format: APIFormatOpenAI}, row, allOn)
	if err != nil {
		t.Fatal(err)
	}

	defer func(h func(*Ruleset, RowKey, Endpoint) bool, l func(*Ruleset, RowKey, Endpoint, []byte) []string) {
		hasRulesFn, rulesLevelsFn = h, l
	}(hasRulesFn, rulesLevelsFn)
	orig := hasRulesFn
	hasRulesFn = func(*Ruleset, RowKey, Endpoint) bool { panic("hasRules") }
	res, err := NormalizeWithRules(Request{Body: in, Format: APIFormatOpenAI}, rs, nwrGLM, row, allRules)
	hasRulesFn = orig
	if err != nil || res.Rules != RulesFailed || !res.RulesPanicked || !bytes.Equal(res.Body, want.Body) {
		t.Errorf("hasRules panic: %q %v %s %v", res.Rules, res.RulesPanicked, res.Body, err)
	}

	origL := rulesLevelsFn
	rulesLevelsFn = func(*Ruleset, RowKey, Endpoint, []byte) []string { panic("levels") }
	res, err = NormalizeWithRules(Request{Body: in, Format: APIFormatOpenAI}, rs, nwrGLM, row, allRules)
	rulesLevelsFn = origL
	if err != nil || res.Rules != RulesFailed || !res.RulesPanicked || res.LevelsFromRules || len(res.RuleChanges) != 0 || res.RuleSkipped != nil {
		t.Fatalf("levels panic: %q %v %v %+v %v", res.Rules, res.RulesPanicked, res.LevelsFromRules, res.RuleChanges, err)
	}
	// As after any failure: the rules' changes undone (the body as it came
	// to Normalize), the Row's levels (max written as high), the rules' cap.
	wantL, _ := Normalize(Request{Body: in, Format: APIFormatOpenAI}, &Row{SupportedParameters: row.SupportedParameters, ReasoningEffortLevels: row.ReasoningEffortLevels, MaxCompletionTokens: 32768}, allRules)
	if !bytes.Equal(res.Body, wantL.Body) || !strings.Contains(string(res.Body), `"reasoning_effort":"high"`) || !strings.Contains(string(res.Body), "32768") {
		t.Errorf("levels panic: body %s, want %s", res.Body, wantL.Body)
	}
}

// A Row with a cap but no declared cap spelling, on a row the rules name: the
// rules' cap is clamped and injected as Normalize does with the Row's (under
// max_tokens), so the cap is never skipped; Off and DryRun use the Row's.
func TestNormalizeWithRulesNoSpellingStillCaps(t *testing.T) {
	rs := builtinForTest(t)
	row := &Row{SupportedParameters: []string{"reasoning_effort", "chat_template_kwargs"}, MaxCompletionTokens: 50000}
	for _, in := range []string{`{"seed":1}`, `{"max_tokens":100000}`} {
		res, err := NormalizeWithRules(Request{Body: []byte(in), Format: APIFormatOpenAI}, rs, nwrOGM, row, allRules)
		if err != nil || !res.CapFromRules || !strings.Contains(string(res.Body), `"max_tokens":32768`) || row.MaxCompletionTokens != 50000 {
			t.Errorf("On %s: %s %v %v", in, res.Body, res.CapFromRules, err)
		}
		for _, mode := range []Mode{Off, DryRun} {
			opts := allRules
			opts.Rules = mode
			want, _ := Normalize(Request{Body: []byte(in), Format: APIFormatOpenAI}, row, opts)
			res, err := NormalizeWithRules(Request{Body: []byte(in), Format: APIFormatOpenAI}, rs, nwrOGM, row, opts)
			if err != nil || res.CapFromRules || !bytes.Equal(res.Body, want.Body) || !strings.Contains(string(res.Body), `"max_tokens":50000`) {
				t.Errorf("mode %v %s: %s, want %s", mode, in, res.Body, want.Body)
			}
		}
	}
}

// Rules that leave a level unsaid leave the Row's levels: the uncovered
// level is resolved as before.
func TestNormalizeWithRulesLevelsNeedEveryVerdict(t *testing.T) {
	part, err := ParseRules([]byte(`{"schema":1,"version":1,"env":"any","families":[],"rows":[{"address":"` + nwrGLM.Address + `","model":"glm-5.3","endpoint":"chat","params":{"reasoning_effort":{"low":"supported","high":"supported"}}}]}`))
	if err != nil {
		t.Fatal(err)
	}
	row := nwrGLMRow() // low, high, max
	res, err := NormalizeWithRules(Request{Body: []byte(`{"reasoning_effort":"max"}`), Format: APIFormatOpenAI}, part, nwrGLM, row, allRules)
	if err != nil || res.LevelsFromRules || !strings.Contains(string(res.Body), `"reasoning_effort":"max"`) {
		t.Errorf("%s %v %v", res.Body, res.LevelsFromRules, err)
	}
}

// CapOutput off on a row with levels from the rules: the levels, not a cap.
func TestNormalizeWithRulesLevelsWithCapOff(t *testing.T) {
	rs := builtinForTest(t)
	opts := allRules
	opts.CapOutput = Off
	res, err := NormalizeWithRules(Request{Body: []byte(`{"reasoning_effort":"max","max_tokens":100000}`), Format: APIFormatOpenAI}, rs, nwrGLM, &Row{SupportedParameters: []string{"reasoning_effort", "chat_template_kwargs", "max_tokens"}, ReasoningEffortLevels: []string{"low", "high"}, MaxCompletionTokens: 50000}, opts)
	if err != nil || res.CapFromRules || !res.LevelsFromRules || !jsonEq(t, res.Body, `{"max_tokens":100000,"chat_template_kwargs":{"enable_thinking":true,"reasoning_effort":"max"}}`) {
		t.Errorf("%s cap %v levels %v %v", res.Body, res.CapFromRules, res.LevelsFromRules, err)
	}
}

// The broker's call shape: Drop off, Translate and Rules on, a forwarder's
// identity key, and a rule drop on /v1/messages.
func TestNormalizeWithRulesBrokerShapes(t *testing.T) {
	rs := builtinForTest(t)
	broker := Options{Translate: On, CapOutput: On, Rules: On}
	row := &Row{SupportedParameters: []string{"reasoning_effort", "chat_template_kwargs", "max_tokens"}, ReasoningEffortLevels: []string{"low", "high", "max"}, MaxCompletionTokens: 50000}
	res, err := NormalizeWithRules(Request{Body: []byte(`{"reasoning_effort":"minimal","parallel_tool_calls":false,"max_tokens":100000}`), Format: APIFormatOpenAI}, rs, nwrGLM, row, broker)
	if err != nil || !jsonEq(t, res.Body, `{"max_tokens":32768,"chat_template_kwargs":{"enable_thinking":true,"reasoning_effort":"low"}}`) {
		t.Errorf("broker options: %s %v", res.Body, err)
	}
	// A forwarder keys by identity: the address-keyed 0G rows never match.
	fw := RowKey{Identity: "acme", Model: "glm-5.3", Address: nwrGLM.Address}
	res, err = NormalizeWithRules(Request{Body: []byte(`{"parallel_tool_calls":false}`), Format: APIFormatOpenAI}, rs, fw, row, broker)
	if err != nil || res.Rules != RulesNone || !strings.Contains(string(res.Body), "parallel_tool_calls") {
		t.Errorf("forwarder: %q %s %v", res.Rules, res.Body, err)
	}
	// 0GM on /v1/messages: parallel tool use turned off is dropped.
	in := `{"tools":[{"name":"f","input_schema":{"type":"object"}}],"tool_choice":{"type":"auto","disable_parallel_tool_use":true},"max_tokens":10}`
	res, err = NormalizeWithRules(Request{Body: []byte(in), Format: APIFormatAnthropic}, rs, nwrOGM, &Row{SupportedParameters: []string{"max_tokens"}}, broker)
	if err != nil || res.Rules != RulesPlanned || len(res.RuleChanges) != 1 || res.RuleChanges[0].Action != ActionDropped || strings.Contains(string(res.Body), "disable_parallel_tool_use") {
		t.Errorf("messages drop: %q %+v %s %v", res.Rules, res.RuleChanges, res.Body, err)
	}
}

// Applying failing: the body as it came, the rules' cap kept.
func TestNormalizeWithRulesApplyFails(t *testing.T) {
	rs := builtinForTest(t)
	defer func(a func([]byte, Endpoint, RowPlan) (ApplyResult, error)) { applyRules = a }(applyRules)
	boom := errors.New("boom")
	applyRules = func([]byte, Endpoint, RowPlan) (ApplyResult, error) {
		return ApplyResult{Body: []byte(`{"x":1}`)}, boom
	}
	in := []byte(`{"parallel_tool_calls":false,"max_tokens":100000}`)
	res, err := NormalizeWithRules(Request{Body: in, Format: APIFormatOpenAI}, rs, nwrOGM, nwrOnOffRow(), allRules)
	if err != nil || res.Rules != RulesFailed || !errors.Is(res.RulesErr, boom) || res.RuleChanges != nil || !res.CapFromRules ||
		!jsonEq(t, res.Body, `{"parallel_tool_calls":false,"max_tokens":32768}`) {
		t.Errorf("%q %v %+v %v %s %v", res.Rules, res.RulesErr, res.RuleChanges, res.CapFromRules, res.Body, err)
	}
}

// The body bound: exactly MaxRulesBody is planned, one byte more is not; the
// bound is the router's ParamPlanMaxBody, 1 MiB.
func TestNormalizeWithRulesBodyBoundByte(t *testing.T) {
	if MaxRulesBody != 1<<20 {
		t.Fatalf("MaxRulesBody %d: must stay the router's ParamPlanMaxBody (1 MiB)", MaxRulesBody)
	}
	rs := builtinForTest(t)
	head := `{"parallel_tool_calls":false,"max_tokens":10,"pad":"`
	pad := strings.Repeat("a", MaxRulesBody+1-len(head)-2)
	res, _ := NormalizeWithRules(Request{Body: []byte(head + pad + `"}`), Format: APIFormatOpenAI}, rs, nwrOGM, nwrOnOffRow(), allRules)
	if res.Rules != RulesTooLarge {
		t.Errorf("MaxRulesBody+1: %q", res.Rules)
	}
}

// The Row's other fields survive taking the rules' cap: the request profile
// still judges the body.
func TestNormalizeWithRulesCapKeepsRowFields(t *testing.T) {
	rs := builtinForTest(t)
	row := &Row{SupportedParameters: []string{"max_tokens"}, RequestProfile: RequestProfileSGLang, MaxCompletionTokens: 50000}
	res, err := NormalizeWithRules(Request{Body: []byte(`{"thinking":{"type":"enabled","display":"updates"},"max_tokens":100000}`), Format: APIFormatAnthropic}, rs, nwrOGM, row, allRules)
	if err != nil || !res.CapFromRules || !jsonEq(t, res.Body, `{"thinking":{"type":"enabled"},"max_tokens":32768}`) {
		t.Errorf("%s %v %v", res.Body, res.CapFromRules, err)
	}
}

// Levels follow the rules for the level the request carries, when the rules
// have a verdict on it: minimal marked supported is written as minimal; a
// covered level is the rules' even where another level is unsaid; no level
// in the request, no levels from the rules.
func TestNormalizeWithRulesLevelsPerRequest(t *testing.T) {
	part, err := ParseRules([]byte(`{"schema":1,"version":1,"env":"any","families":[],"rows":[{"address":"` + nwrGLM.Address + `","model":"glm-5.3","endpoint":"chat","params":{"reasoning_effort":{"minimal":"supported","low":"supported","high":"supported"}}}]}`))
	if err != nil {
		t.Fatal(err)
	}
	row := &Row{SupportedParameters: []string{"reasoning_effort", "chat_template_kwargs", "max_tokens"}, ReasoningEffortLevels: []string{"low", "max"}}
	for _, c := range []struct{ in, level string }{{"minimal", "minimal"}, {"high", "high"}} {
		res, err := NormalizeWithRules(Request{Body: []byte(`{"reasoning_effort":"` + c.in + `"}`), Format: APIFormatOpenAI}, part, nwrGLM, row, allRules)
		if err != nil || !res.LevelsFromRules || !strings.Contains(string(res.Body), `"reasoning_effort":"`+c.level+`"`) {
			t.Errorf("%s: %s %v %v", c.in, res.Body, res.LevelsFromRules, err)
		}
	}
	res, err := NormalizeWithRules(Request{Body: []byte(`{"seed":1}`), Format: APIFormatOpenAI}, part, nwrGLM, row, allRules)
	if err != nil || res.LevelsFromRules {
		t.Errorf("no level: %v %v", res.LevelsFromRules, err)
	}
}

// A surface the rules do not cover (Format ""): nothing from the rules, even
// with a family that matches the row.
func TestNormalizeWithRulesUnknownSurface(t *testing.T) {
	fam, err := ParseRules([]byte(`{"schema":1,"version":1,"env":"any","families":[{"identity":"*","models":"some*","params":{"seed":"ignored"}}],"rows":[]}`))
	if err != nil {
		t.Fatal(err)
	}
	res, err := NormalizeWithRules(Request{Body: []byte(`{"seed":1}`)}, fam, nwrOther, &Row{}, allRules)
	if err != nil || res.Rules != RulesNone || !strings.Contains(string(res.Body), "seed") {
		t.Errorf("%q %s %v", res.Rules, res.Body, err)
	}
	res, _ = NormalizeWithRules(Request{Body: []byte(`{"seed":1}`), Format: APIFormatOpenAI}, fam, nwrOther, &Row{}, allRules)
	if res.Rules != RulesPlanned {
		t.Errorf("chat with the family: %q %s", res.Rules, res.Body)
	}
}

// Only levels the rules mark supported make up the list: an ignored or
// rejected level is resolved against them. The level is read as the
// translation reads it: case and spaces folded, the key exact.
func TestNormalizeWithRulesLevelsOnlySupported(t *testing.T) {
	part, err := ParseRules([]byte(`{"schema":1,"version":1,"env":"any","families":[],"rows":[{"address":"` + nwrGLM.Address + `","model":"glm-5.3","endpoint":"chat","params":{"reasoning_effort":{"minimal":"ignored","low":"supported","medium":"rejected","high":"supported"}}}]}`))
	if err != nil {
		t.Fatal(err)
	}
	row := &Row{SupportedParameters: []string{"reasoning_effort", "chat_template_kwargs", "max_tokens"}, ReasoningEffortLevels: []string{"medium", "max"}}
	for _, c := range []struct{ in, level string }{
		{`{"reasoning_effort":"medium"}`, "low"},  // rejected: not in the list, resolved to the nearest below
		{`{"reasoning_effort":" LOW "}`, "low"},   // folded, a supported level
		{`{"reasoning_effort":"High"}`, "high"},   // folded
		{`{"reasoning_effort":"minimal"}`, "low"}, // ignored: the shallowest supported
	} {
		res, err := NormalizeWithRules(Request{Body: []byte(c.in), Format: APIFormatOpenAI}, part, nwrGLM, row, allRules)
		if err != nil || !res.LevelsFromRules || !strings.Contains(string(res.Body), `"reasoning_effort":"`+c.level+`"`) {
			t.Errorf("%s: %s %v %v", c.in, res.Body, res.LevelsFromRules, err)
		}
	}
	// A case variant of the key is not the field: no levels from the rules.
	res, err := NormalizeWithRules(Request{Body: []byte(`{"Reasoning_Effort":"low"}`), Format: APIFormatOpenAI}, part, nwrGLM, row, allRules)
	if err != nil || res.LevelsFromRules {
		t.Errorf("key variant: %s %v %v", res.Body, res.LevelsFromRules, err)
	}
	// The exact key wins over a variant beside it.
	res, err = NormalizeWithRules(Request{Body: []byte(`{"reasoning_effort":"low","REASONING_EFFORT":null}`), Format: APIFormatOpenAI}, part, nwrGLM, row, allRules)
	if err != nil || !res.LevelsFromRules {
		t.Errorf("exact key beside a variant: %s %v %v", res.Body, res.LevelsFromRules, err)
	}
}

// Every built-in level translation targets a level the same row marks
// supported, so the translated level reaches the engine as the rules wrote it
// (with no verdict on the target, the Row's levels would map it again).
func TestBuiltinLevelTranslationsTargetSupported(t *testing.T) {
	rs := builtinForTest(t)
	n := 0
	for _, key := range []RowKey{nwrGLM, nwrFlash, nwrOGM, nwrSIA, nwrOCR} {
		for _, ep := range []Endpoint{EndpointChat, EndpointMessages} {
			for _, level := range ReasoningEffortLadder {
				st := rs.Lookup(key, ep, "reasoning_effort", level)
				target, ok := strings.CutPrefix(st.Translation, TranslationLevelPrefix)
				if st.Kind != StatusTranslate || !ok {
					continue
				}
				n++
				if got := rs.Lookup(key, ep, "reasoning_effort", target).Kind; got != StatusSupported {
					t.Errorf("%s %s: %s translates to %s, which is %v", key.Model, ep, level, target, got)
				}
			}
		}
	}
	if n == 0 {
		t.Fatal("no level translation found: the test reads nothing")
	}
}

// Each surface takes its own row's cap: a messages request is not cut at the
// chat row's limit when the two differ.
func TestNormalizeWithRulesCapPerSurface(t *testing.T) {
	rs, err := ParseRules([]byte(`{"schema":1,"version":1,"env":"any","families":[],"rows":[` +
		`{"address":"` + nwrOGM.Address + `","model":"` + nwrOGM.Model + `","endpoint":"chat","params":{"max_tokens":{"limits":{"max":4000}}}},` +
		`{"address":"` + nwrOGM.Address + `","model":"` + nwrOGM.Model + `","endpoint":"messages","params":{"max_tokens":{"limits":{"max":2000}}}}]}`))
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range []struct {
		format string
		want   string
	}{{APIFormatOpenAI, `{"max_tokens":4000}`}, {APIFormatAnthropic, `{"max_tokens":2000}`}} {
		res, err := NormalizeWithRules(Request{Body: []byte(`{"max_tokens":100000}`), Format: c.format}, rs, nwrOGM, nwrOnOffRow(), allRules)
		if err != nil || !res.CapFromRules || !jsonEq(t, res.Body, c.want) {
			t.Errorf("%s: %s cap %v %v, want %s", c.format, res.Body, res.CapFromRules, err, c.want)
		}
	}
}

// The extra decode of minimalOnOnOffRow keeps numbers as sent; with the
// translation off it changes nothing; the rules' dry run reports what a real
// run does.
func TestNormalizeWithRulesMinimalOnOnOffRowEdges(t *testing.T) {
	rs := builtinForTest(t)
	res, err := NormalizeWithRules(Request{Body: []byte(`{"reasoning_effort":"minimal","seed":12345678901234567890123,"max_tokens":10}`), Format: APIFormatOpenAI},
		rs, nwrGLM, nwrOnOffRow(), allRules)
	if err != nil || !bytes.Contains(res.Body, []byte(`"seed":12345678901234567890123`)) {
		t.Errorf("seed: %s %v", res.Body, err)
	}

	noTranslate := allRules
	noTranslate.Translate = Off
	res, _ = NormalizeWithRules(Request{Body: []byte(`{"reasoning_effort":"minimal","max_tokens":10}`), Format: APIFormatOpenAI},
		rs, nwrGLM, nwrOnOffRow(), noTranslate)
	if !jsonEq(t, res.Body, `{"reasoning_effort":"low","max_tokens":10}`) || len(res.RuleChanges) != 1 {
		t.Errorf("translate off: %s %+v", res.Body, res.RuleChanges)
	}

	dry := allRules
	dry.Rules = DryRun
	res, _ = NormalizeWithRules(Request{Body: []byte(`{"reasoning_effort":"minimal","max_tokens":10}`), Format: APIFormatOpenAI},
		rs, nwrGLM, nwrOnOffRow(), dry)
	if len(res.RuleChanges) != 0 || !res.RulesDryRun {
		t.Errorf("dry run reports %+v, a real run makes none", res.RuleChanges)
	}
}
