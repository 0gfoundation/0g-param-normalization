package paramnorm

import (
	"strings"
	"testing"
)

// tool_choice none asks for nothing when the request offers no tools: a row
// whose rule says it ignores the value serves the request (K105); one with
// no rule, or that refuses it, is still avoided.
func TestPlan_ToolChoiceNoneWithoutTools(t *testing.T) {
	const msgs = `"messages":[{"role":"user","content":"hi"}]`
	const fn = `{"type":"function","function":{"name":"f"}}`
	for _, c := range []struct {
		name     string
		ep       Endpoint
		body     string
		servable bool
	}{
		{"chat", EndpointChat, `{"model":"m",` + msgs + `,"tool_choice":"none"}`, true},
		{"empty tools", EndpointChat, `{"model":"m",` + msgs + `,"tools":[],"tool_choice":"none"}`, true},
		{"null tools", EndpointChat, `{"model":"m",` + msgs + `,"tools":null,"tool_choice":"none"}`, true},
		{"function_call none", EndpointChat, `{"model":"m",` + msgs + `,"function_call":"none"}`, true},
		{"messages", EndpointMessages, `{"model":"m",` + msgs + `,"tool_choice":{"type":"none"}}`, true},
		{"responses", EndpointResponses, `{"model":"m","input":"hi","tool_choice":"none"}`, true},
		{"no messages (a sealed request's preview)", EndpointChat, `{"model":"m","tool_choice":"none"}`, true},

		{"tools", EndpointChat, `{"model":"m",` + msgs + `,"tools":[` + fn + `],"tool_choice":"none"}`, false},
		{"tools of an unknown type", EndpointChat, `{"model":"m",` + msgs + `,"tools":[{"type":"zz"}],"tool_choice":"none"}`, false},
		{"tools under another case", EndpointChat, `{"model":"m",` + msgs + `,"Tools":[` + fn + `],"tool_choice":"none"}`, false},
		{"legacy functions", EndpointChat, `{"model":"m",` + msgs + `,"functions":[{"name":"f"}],"function_call":"none"}`, false},
		{"search", EndpointChat, `{"model":"m",` + msgs + `,"enable_search":true,"tool_choice":"none"}`, false},
		{"search options", EndpointChat, `{"model":"m",` + msgs + `,"search_options":{},"tool_choice":"none"}`, false},
		{"web search options", EndpointChat, `{"model":"m",` + msgs + `,"web_search_options":{},"tool_choice":"none"}`, false},
		{"mcp servers", EndpointMessages, `{"model":"m",` + msgs + `,"mcp_servers":[{"url":"u"}],"tool_choice":{"type":"none"}}`, false},
		{"container", EndpointMessages, `{"model":"m",` + msgs + `,"container":"c","tool_choice":{"type":"none"}}`, false},
		{"stored prompt", EndpointResponses, `{"model":"m","input":"hi","prompt":{"id":"p"},"tool_choice":"none"}`, false},
		{"unknown field", EndpointChat, `{"model":"m",` + msgs + `,"zz_plugins":[1],"tool_choice":"none"}`, false},

		{"required", EndpointChat, `{"model":"m",` + msgs + `,"tool_choice":"required"}`, false},
		{"reasoning_effort none", EndpointChat, `{"model":"m",` + msgs + `,"reasoning_effort":"none"}`, false},
	} {
		for _, status := range []string{"ignored", "", "rejected"} {
			// every tool source is supported, so only the verdicts on none,
			// required and reasoning_effort none (all ignored) can avoid the row
			params := `"tools":{"function":"supported"},"functions":"supported","enable_search":"supported","search_options":"supported",` +
				`"web_search_options":"supported","mcp_servers":"supported","container":"supported","reasoning_effort":{"none":"ignored"}`
			if status != "" {
				params += `,"tool_choice":{"none":"` + status + `","required":"ignored"},"function_call":{"none":"` + status + `"}`
			}
			rs := mustParse(t, bundle(1, "", `{"identity":"a","model":"m","params":{`+params+`}}`))
			for _, rp := range []bool{false, true} {
				p, _ := Plan(rs, []byte(c.body), c.ep, []RowKey{{Identity: "a", Model: "m", Address: "0x1"}}, PlanOptions{RequireParameters: rp})
				want := c.servable && status == "ignored"
				if len(p.Rows) != 1 || p.Rows[0].Servable != want {
					t.Errorf("%s, status %q, require %v: servable %v, want %v", c.name, status, rp, !want, want)
					continue
				}
				if !want {
					continue
				}
				res, err := Apply([]byte(c.body), c.ep, p.Rows[0])
				if err != nil || string(res.Body) != c.body || len(res.Changes)+len(res.Skipped) != 0 {
					t.Errorf("%s: the body must go as sent: %s %v", c.name, res.Body, err)
				}
				for _, d := range p.Rows[0].Decisions {
					if d.Class == "none" && !strings.Contains(d.Reason, "no tools") {
						t.Errorf("%s: decision %+v", c.name, d)
					}
				}
			}
		}
	}
}
