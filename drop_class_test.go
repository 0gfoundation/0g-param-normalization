package paramnorm

import (
	"errors"
	"reflect"
	"slices"
	"testing"
)

// K68 / K69: service_tier, context_management, thinking.display and the
// output formats' plain text are drop class (context_management although
// past its trigger it bills the full input, K72). A row that ignores or refuses
// them is not avoided: the value is removed and the request served. Without a
// rule they go as sent. Under require_parameters they still avoid the row (D7).
func TestDropClassDecide(t *testing.T) {
	values := []Value{
		{Param: "context_management", Class: ClassPresent},
		{Param: "service_tier", Class: "flex"},
		{Param: "service_tier", Class: "priority"},
		{Param: "thinking.display", Class: "omitted"},
		{Param: "response_format", Class: "text"},
		{Param: "text.format", Class: "text"},
		{Param: "output_config.format", Class: "text"},
	}
	ruled := func(status string) RowRules {
		return rowRules(t, `{"identity":"a","model":"m","params":{
			"context_management":"`+status+`",
			"service_tier":{"flex":"`+status+`","priority":"`+status+`"},
			"thinking.display":{"omitted":"`+status+`"},
			"response_format":{"text":"`+status+`"},
			"text.format":{"text":"`+status+`"},
			"output_config.format":{"text":"`+status+`"}}}`)
	}
	none := rowRules(t, `{"identity":"a","model":"m","params":{"temperature":"supported"}}`)
	for _, c := range []struct {
		name   string
		rr     RowRules
		kind   StatusKind
		do     Disposition
		doReq  Disposition // under require_parameters
		noRule bool        // under require_parameters
	}{
		{"ignored", ruled("ignored"), StatusIgnored, Drop, Avoid, false},
		{"rejected", ruled("rejected"), StatusRejected, Drop, Avoid, false},
		{"supported", ruled("supported"), StatusSupported, Forward, Forward, false},
		{"no rule", none, StatusUnknown, Forward, Avoid, true},
	} {
		for _, v := range values {
			for _, req := range []bool{false, true} {
				d := Decide(c.rr, v, PlanOptions{RequireParameters: req})
				want, wantNoRule := c.do, false
				if req {
					want, wantNoRule = c.doReq, c.noRule
				}
				if d.Category != CategoryDrop || d.Status.Kind != c.kind || d.Do != want || d.NoRule != wantNoRule {
					t.Errorf("%s %s/%s require=%v: %+v, want drop class, status %d, %s, NoRule %v",
						c.name, v.Param, v.Class, req, d, c.kind, want, wantNoRule)
				}
			}
		}
	}
}

// The JSON output formats stay avoided: only plain text moved.
func TestDropClassFormatsStayAvoided(t *testing.T) {
	for _, p := range []string{"response_format", "text.format", "output_config.format"} {
		for _, cls := range []string{"json_object", "json_schema", "json_schema_strict"} {
			rr := rowRules(t, `{"identity":"a","model":"m","params":{"`+p+`":{"`+cls+`":"ignored"}}}`)
			if d := Decide(rr, Value{Param: p, Class: cls}, PlanOptions{}); d.Do != Avoid || d.Category != CategoryReject {
				t.Errorf("%s/%s ignored: %+v, want avoid", p, cls, d)
			}
		}
	}
}

// End to end: a row that ignores them serves the request without them.
func TestDropClassPlanApply(t *testing.T) {
	row := `{"identity":"a","model":"m","params":{
		"context_management":"ignored",
		"service_tier":{"flex":"ignored","priority":"rejected"},
		"thinking.type":{"enabled":"supported"},
		"thinking.budget_tokens":"supported",
		"thinking.display":{"omitted":"ignored"}}}`
	body := `{"model":"m","max_tokens":10,"messages":[],"context_management":{"edits":[{"type":"clear_tool_uses_20250919"}]},"service_tier":"priority","thinking":{"type":"enabled","budget_tokens":2048,"display":"omitted"}}`
	rs := mustParse(t, bundle(1, "", row))
	p, err := Plan(rs, []byte(body), EndpointMessages, []RowKey{applyKey}, PlanOptions{})
	if err != nil || !p.Rows[0].Servable {
		t.Fatalf("Plan: %v, servable %v", err, p.Rows[0].Servable)
	}
	r, err := Apply([]byte(body), EndpointMessages, p.Rows[0])
	if err != nil {
		t.Fatalf("Apply: %v", err)
	}
	want := `{"model":"m","max_tokens":10,"messages":[],"thinking":{"type":"enabled","budget_tokens":2048}}`
	if !reflect.DeepEqual(decode(t, r.Body), decode(t, []byte(want))) {
		t.Errorf("body %s, want %s", r.Body, want)
	}
	got := changeStrings(r)
	slices.Sort(got)
	if w := []string{"context_management", "service_tier", "thinking.display"}; !reflect.DeepEqual(got, w) {
		t.Errorf("changes %v, want %v", got, w)
	}

	// chat: service_tier flex on a row that ignores it
	r = planApply(t, `{"identity":"a","model":"m","params":{"service_tier":{"flex":"ignored"}}}`, EndpointChat,
		`{"model":"m","messages":[],"service_tier":"flex"}`, PlanOptions{})
	if string(r.Body) != `{"model":"m","messages":[]}` || !reflect.DeepEqual(changeStrings(r), []string{"service_tier"}) {
		t.Errorf("chat flex: %s %v", r.Body, changeStrings(r))
	}

	// require_parameters: the row is still avoided, and with no other row the
	// request is refused (D7, unchanged)
	strict, err := Plan(rs, []byte(body), EndpointMessages, []RowKey{applyKey}, PlanOptions{RequireParameters: true})
	var reject *RejectError
	if !errors.As(err, &reject) {
		t.Fatalf("require_parameters: %v, want a RejectError", err)
	}
	// avoided for exactly these three values, not for thinking.type or its budget
	var avoided []string
	for _, d := range strict.Rows[0].Decisions {
		if d.Do == Avoid {
			avoided = append(avoided, d.Param)
		}
	}
	slices.Sort(avoided)
	if w := []string{"context_management", "service_tier", "thinking.display"}; !reflect.DeepEqual(avoided, w) {
		t.Errorf("require_parameters avoids for %v, want %v", avoided, w)
	}
}

// Catalog returns a copy: editing what it returns changes no decision, even
// for a class-category map several parameters share (plain text).
func TestCatalogClassCategoryIsACopy(t *testing.T) {
	params, _, _ := Catalog()
	for _, p := range []string{"response_format", "text.format", "output_config.format", "tool_choice"} {
		for c := range params[p].ClassCategory {
			params[p].ClassCategory[c] = CategoryReject
		}
	}
	for _, p := range []string{"response_format", "text.format", "output_config.format"} {
		if got, _ := CategoryOfValue(p, "text"); got != CategoryDrop {
			t.Errorf("%s/text after editing Catalog(): %q", p, got)
		}
	}
	if got, _ := CategoryOfValue("tool_choice", "auto"); got != CategoryDrop {
		t.Errorf("tool_choice/auto after editing Catalog(): %q", got)
	}
}
