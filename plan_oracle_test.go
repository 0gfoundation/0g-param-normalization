package paramnorm

import (
	"encoding/json"
	"errors"
	"fmt"
	"math/rand"
	"sort"
	"strings"
	"testing"
)

// A second, straight-line form of Plan's rules (param-handling.md), checked
// against Plan on seeded random rules and requests. It shares Plan's reading
// of the rules (the unit tests pin that reading); it guards how the branches
// combine:
// which rows are servable and truncated to what, every row's avoid set with
// NoRule, every Drop and Rewrite (with its translation), rows whose keys are
// invalid, the 400's value and Reason, Servable order and no mixed
// truncation. Per-case tests pin single branches; this pins how the branches
// combine (row order, require_parameters, unknown fields, thinking off,
// rows already unservable for another value), which review rounds kept
// finding one guard at a time.

type oAvoid struct {
	Param, Class string
	NoRule       bool
}

func oPick(r *rand.Rand, xs ...string) string { return xs[r.Intn(len(xs))] }

func oGenRow(r *rand.Rand, id string) string {
	params := map[string]any{}
	st := func(name string, opts ...string) {
		s := oPick(r, opts...)
		if s != "" {
			params[name] = s
		}
	}
	st("temperature", "", "supported", "ignored", "rejected")
	st("logprobs", "", "supported", "rejected")
	if s := oPick(r, "", "supported", "rejected"); s != "" {
		params["tools"] = map[string]any{"function": s}
	}
	re := map[string]any{}
	if s := oPick(r, "", "supported", "translate:level:medium", "translate:thinking.budget_tokens"); s != "" {
		re["high"] = s
	}
	if s := oPick(r, "", "supported", "translate:enable_thinking", "rejected"); s != "" {
		re["none"] = s
	}
	if len(re) > 0 {
		params["reasoning_effort"] = re
	}
	tt := map[string]any{}
	if s := oPick(r, "", "supported"); s != "" {
		tt["enabled"] = s
	}
	if s := oPick(r, "", "supported", "rejected", "translate:reasoning_effort"); s != "" {
		tt["disabled"] = s
	}
	if len(tt) > 0 {
		params["thinking.type"] = tt
	}
	lim := func() map[string]any {
		l := map[string]any{}
		switch r.Intn(4) {
		case 1:
			l["max"] = []int{1000, 4096, 8192, 16000, 32768}[r.Intn(5)]
		case 2:
			l["min"] = []int{16, 1024, 2048}[r.Intn(3)]
		case 3:
			l["min"] = []int{16, 1024, 2048}[r.Intn(3)]
			l["max"] = []int{4096, 8192, 16000, 32768}[r.Intn(4)]
		}
		return l
	}
	bt := map[string]any{}
	if s := oPick(r, "", "supported", "translate:reasoning_effort", "translate:output_config.effort", "translate:thinking_budget", "rejected"); s != "" {
		bt["present"] = s
	}
	if l := lim(); len(l) > 0 {
		bt["limits"] = l
	}
	if len(bt) > 0 {
		params["thinking.budget_tokens"] = bt
	}
	st("thinking_budget", "", "supported", "translate:thinking.budget_tokens", "translate:chat_template_kwargs", "translate:reasoning_effort")
	st("chat_template_kwargs.thinking_budget", "", "supported", "translate:thinking.budget_tokens", "translate:reasoning_effort")
	if s := oPick(r, "", "supported", "rejected"); s != "" {
		params["chat_template_kwargs.enable_thinking"] = map[string]any{"false": s, "true": "supported"}
	}
	if s := oPick(r, "", "supported", "rejected"); s != "" {
		params["enable_thinking"] = map[string]any{"false": s}
	}
	mt := map[string]any{}
	if s := oPick(r, "", "supported", "translate:max_completion_tokens", "rejected"); s != "" {
		mt["present"] = s
	}
	if l := lim(); len(l) > 0 {
		mt["limits"] = l
	}
	if len(mt) > 0 {
		params["max_tokens"] = mt
	}
	st("max_completion_tokens", "", "supported", "translate:max_tokens")
	st("max_output_tokens", "", "supported")
	st("top_k", "", "supported", "ignored", "rejected")
	if s := oPick(r, "", "supported", "ignored", "rejected"); s != "" {
		params["tool_choice"] = map[string]any{"auto": s, "required": oPick(r, "supported", "ignored")}
	}
	st("parallel_tool_calls", "", "supported", "ignored", "rejected")
	b, _ := json.Marshal(params)
	out := fmt.Sprintf(`{"identity":%q,"model":"m","params":%s}`, id, b)
	if r.Intn(4) == 0 { // two sites that intersect
		out = fmt.Sprintf(`{"identity":%q,"model":"m","site":"sg","params":%s},{"identity":%q,"model":"m","site":"de","params":{"max_tokens":{"limits":{"min":%d,"max":%d}}}}`, id, b, id, []int{16, 5000, 9000}[r.Intn(3)], []int{6000, 10000, 32768}[r.Intn(3)])
	}
	return out
}

func oGenBody(r *rand.Rand) string {
	m := map[string]any{"model": "m"}
	num := func() any {
		return []any{1, 100, 1000, 1024, 2048, 4096, 5000, 8192, 9000, 16000, 20000, 32768, 40000, 64000, -3, 2.5, "100", []any{}}[r.Intn(18)]
	}
	maybe := func(p float64, k string, v func() any) {
		if r.Float64() < p {
			m[k] = v()
		}
	}
	maybe(0.5, "max_tokens", num)
	maybe(0.3, "max_completion_tokens", num)
	maybe(0.3, "max_output_tokens", num)
	if r.Float64() < 0.5 {
		th := map[string]any{}
		if r.Float64() < 0.7 {
			th["type"] = oPick(r, "enabled", "disabled", "adaptive")
		}
		if r.Float64() < 0.7 {
			th["budget_tokens"] = num()
		}
		m["thinking"] = th
	}
	maybe(0.25, "thinking_budget", num)
	if r.Float64() < 0.3 {
		ck := map[string]any{}
		if r.Float64() < 0.6 {
			ck["thinking_budget"] = num()
		}
		if r.Float64() < 0.5 {
			ck["enable_thinking"] = r.Intn(2) == 0
		}
		m["chat_template_kwargs"] = ck
	}
	maybe(0.3, "reasoning_effort", func() any { return oPick(r, "high", "none", "low") })
	maybe(0.2, "enable_thinking", func() any { return r.Intn(2) == 0 })
	maybe(0.3, "temperature", func() any { return 0.5 })
	maybe(0.2, "logprobs", func() any { return true })
	maybe(0.2, "tools", func() any { return []any{map[string]any{"type": "function"}} })
	maybe(0.15, "top_k", func() any { return 40 }) // judged after the budgets
	if r.Float64() < 0.3 {
		// Anthropic's object (on chat it is ?), with or without the member
		tc := map[string]any{"type": oPick(r, "auto", "any")}
		if r.Intn(2) == 0 {
			tc["disable_parallel_tool_use"] = oPick(r, "true", "false", "str")
			if tc["disable_parallel_tool_use"] == "true" {
				tc["disable_parallel_tool_use"] = true
			} else if tc["disable_parallel_tool_use"] == "false" {
				tc["disable_parallel_tool_use"] = false
			}
		}
		m["tool_choice"] = tc
	} else if r.Float64() < 0.2 {
		m["tool_choice"] = oPick(r, "auto", "required") // chat's string form
	}
	maybe(0.15, "parallel_tool_calls", func() any { return false })
	maybe(0.1, "frobnicate", func() any { return 1 })
	b, _ := json.Marshal(m)
	return string(b)
}

func oDecide(rr RowRules, v Value, req bool) (do Disposition, tr string, noRule bool) {
	cat, known := CategoryOfValue(v.Param, v.Class)
	if !known || v.Class == "?" {
		return Avoid, "", false
	}
	if cat == CategoryPassthrough || cat == CategoryStructural || cat == CategoryContainer {
		return Forward, "", false
	}
	st := rr.Lookup(v.Param, v.Class)
	switch st.Kind {
	case StatusSupported:
		return Forward, "", false
	case StatusTranslate:
		if req && strings.HasPrefix(st.Translation, "level:") {
			return Avoid, st.Translation, false
		}
		return Rewrite, st.Translation, false
	case StatusIgnored, StatusRejected:
		if cat == CategoryDrop && !req {
			return Drop, "", false
		}
		return Avoid, "", false
	}
	if v.Param == "max_tokens" || v.Param == "max_completion_tokens" || v.Param == "max_output_tokens" {
		return Forward, "", false
	}
	if cat == CategoryDrop && !req {
		return Forward, "", false
	}
	return Avoid, "", true
}

func isOff(v Value) bool {
	switch v.Param {
	case "thinking.type":
		return v.Class == "disabled"
	case "enable_thinking", "chat_template_kwargs.enable_thinking", "chat_template_kwargs.thinking":
		return v.Class == "false"
	case "reasoning_effort", "reasoning.effort", "chat_template_kwargs.reasoning_effort":
		return v.Class == "none"
	}
	return false
}

var oLevel = map[string]bool{"reasoning_effort": true, "reasoning.effort": true, "output_config.effort": true, "chat_template_kwargs.reasoning_effort": true}

// oOffWins: some off in the request is written another way on this row, no off
// avoids it, and nothing but levels asks for thinking or is unreadable.
func oOffWins(rr RowRules, cls Classification, req bool) bool {
	rewritten := 0
	for _, v := range cls.Values {
		if v.Class == "?" {
			return false // any value Apply cannot read: the body goes as sent
		}
		onOff := v.Param == "thinking.type" || v.Param == "enable_thinking" || v.Param == "chat_template_kwargs.enable_thinking" || v.Param == "chat_template_kwargs.thinking"
		holder := v.Param == "thinking" || v.Param == "chat_template_kwargs" || v.Param == "reasoning" || v.Param == "output_config"
		if (onOff || oLevel[v.Param] || holder) && v.Class == "?" {
			return false
		}
		if isOff(v) {
			do, _, _ := oDecide(rr, v, req)
			if do == Avoid {
				return false
			}
			if do == Rewrite {
				rewritten++
			}
		} else if onOff {
			return false
		}
	}
	return rewritten > 0
}

var oBudget = map[string]bool{"thinking.budget_tokens": true, "thinking_budget": true, "chat_template_kwargs.thinking_budget": true}
var oCap = map[string]bool{"max_tokens": true, "max_completion_tokens": true, "max_output_tokens": true}

type oRow struct {
	servable bool
	trunc    int64
	invalid  bool
	avoids   []oAvoid
	reasons  []string
	changes  []string // "drop param class" / "rewrite param class translation", one per value decided so
}

func planOracle(rs *Ruleset, cls Classification, ep Endpoint, rows []RowKey, opts PlanOptions) ([]oRow, *RejectError) {
	off := false
	for _, v := range cls.Values {
		if isOff(v) {
			off = true
		}
	}
	var capV *Value
	var caps []Value
	for i, v := range cls.Values {
		if oCap[v.Param] && v.HasNumber {
			caps = append(caps, v)
			if capV == nil || v.Number > capV.Number {
				capV = &cls.Values[i]
			}
		}
	}
	out := make([]oRow, len(rows))
	tooSmall := make([]bool, len(rows))
	maxOf := make([]int64, len(rows))
	rb := make([]int64, len(rows))
	hasRB := make([]bool, len(rows))
	for i, row := range rows {
		o := &out[i]
		if !row.Valid() {
			o.invalid = true // not servable, no decisions
			continue
		}
		rr := rs.ForRow(row, ep)
		av := func(p, c string, nr bool, reason string) {
			o.avoids = append(o.avoids, oAvoid{p, c, nr})
			o.reasons = append(o.reasons, reason)
		}
		type bud struct {
			v      Value
			target string
		}
		var reach []bud
		var rbP Value
		// parallel_tool_calls forwarded on messages: a refused tool_choice
		// cannot be dropped (its object may carry the value), so it avoids
		ptcSent := false
		for _, v := range cls.Values {
			if do, _, _ := oDecide(rr, v, opts.RequireParameters); v.Param == "parallel_tool_calls" && (do == Forward || do == Rewrite) {
				ptcSent = true
			}
		}
		offWins := oOffWins(rr, cls, opts.RequireParameters)
		for _, v := range cls.Values {
			do, tr, nr := oDecide(rr, v, opts.RequireParameters)
			if offWins && oLevel[v.Param] && !isOff(v) {
				do, tr, nr = Drop, "", false
			}
			if ep == EndpointMessages && ptcSent && v.Param == "tool_choice" && do == Drop && rr.Lookup(v.Param, v.Class).Kind == StatusRejected {
				do = Avoid
			}
			if do == Avoid {
				av(v.Param, v.Class, nr, "decide")
			}
			switch do {
			case Drop:
				o.changes = append(o.changes, "drop "+v.Param+" "+v.Class)
			case Rewrite:
				o.changes = append(o.changes, "rewrite "+v.Param+" "+v.Class+" "+tr)
			}
			if off || !oBudget[v.Param] || !v.HasNumber {
				continue
			}
			ok := do == Forward || (do == Rewrite && (oBudget[tr] || tr == "chat_template_kwargs"))
			if ok {
				t := v.Param
				if tr == "thinking.budget_tokens" {
					t = tr
				}
				reach = append(reach, bud{v, t})
				if !hasRB[i] || v.Number > rb[i] {
					rb[i], hasRB[i] = v.Number, true
					rbP = v
				}
			}
		}
		if opts.RefuseUnknownFields && len(cls.Unknown) > 0 {
			av(cls.Unknown[0], "?", false, "unknown")
		}
		for _, b := range reach {
			if l, ok := rr.Limits(b.target); ok {
				if l.Min > 0 && b.v.Number < int64(l.Min) {
					av(b.v.Param, b.v.Class, false, "budgetmin")
				} else if l.Max > 0 && b.v.Number > int64(l.Max) {
					av(b.v.Param, b.v.Class, false, "budgetmax")
				}
			}
		}
		l, ok := rr.Limits("max_tokens")
		if capV == nil {
			if ok && l.Max > 0 {
				if l.Min > l.Max {
					av("max_tokens", "present", false, "nocap")
				} else if hasRB[i] && int64(l.Max)-rb[i] < 1024 {
					av(rbP.Param, rbP.Class, false, "room0")
				}
			}
		} else if ok {
			if l.Max > 0 && l.Min > l.Max {
				av(capV.Param, capV.Class, false, "nocap")
			} else {
				for _, c := range caps {
					if l.Min > 0 && c.Number < int64(l.Min) {
						av(c.Param, c.Class, false, "capmin")
					}
				}
				if l.Max > 0 && capV.Number > int64(l.Max) {
					tooSmall[i], maxOf[i] = true, int64(l.Max)
				}
			}
		}
		o.servable = len(o.avoids) == 0
	}
	if capV != nil {
		any := false
		for i := range out {
			if out[i].servable && !tooSmall[i] {
				any = true
			}
		}
		for i := range out {
			if !tooSmall[i] {
				continue
			}
			o := &out[i]
			switch {
			case any:
				o.avoids, o.reasons = append(o.avoids, oAvoid{capV.Param, capV.Class, false}), append(o.reasons, "fits")
				o.servable = false
			case opts.RequireParameters:
				o.avoids, o.reasons = append(o.avoids, oAvoid{capV.Param, capV.Class, false}), append(o.reasons, "req")
				o.servable = false
			case hasRB[i] && maxOf[i]-rb[i] < 1024:
				o.avoids, o.reasons = append(o.avoids, oAvoid{capV.Param, capV.Class, false}), append(o.reasons, "room")
				o.servable = false
			case o.servable:
				o.trunc = maxOf[i]
			}
		}
	}
	anyServ := false
	for _, o := range out {
		if o.servable {
			anyServ = true
		}
	}
	if anyServ || len(rows) == 0 {
		return out, nil
	}
	// 400: a (param,class) every valid row avoids, in first-seen order; else
	// the first valid row's first. No valid row: no 400 (ErrNoValidRows).
	type pc [2]string
	cnt := map[pc]int{}
	var order []pc
	valid := 0
	for _, o := range out {
		if o.invalid {
			continue
		}
		valid++
		seen := map[pc]bool{}
		for _, a := range o.avoids {
			k := pc{a.Param, a.Class}
			if seen[k] {
				continue
			}
			seen[k] = true
			if cnt[k] == 0 {
				order = append(order, k)
			}
			cnt[k]++
		}
	}
	for _, k := range order {
		if cnt[k] == valid {
			return out, &RejectError{Param: k[0], Class: k[1]}
		}
	}
	if valid == 0 {
		return out, nil
	}
	return out, &RejectError{Param: order[0][0], Class: order[0][1]}
}

func TestPlanAgainstOracle(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	eps := []Endpoint{EndpointChat, EndpointMessages, EndpointResponses}
	n, mism, parsed := 0, 0, 0
	for iter := 0; iter < 40000 && mism < 15; iter++ {
		nr := 1 + r.Intn(4)
		var rowsJ []string
		var keys []RowKey
		for k := 0; k < nr; k++ {
			id := fmt.Sprintf("r%d", k)
			if r.Intn(10) == 0 {
				// a key no rule can name (on-chain identities are free text)
				keys = append(keys, RowKey{Identity: oPick(r, "阿里云", "r 1", "r\u212a", "aliyun/bailian"), Model: "m"})
				continue
			}
			if r.Intn(6) == 0 {
				keys = append(keys, RowKey{Identity: id, Model: "m"}) // no rules
				continue
			}
			rowsJ = append(rowsJ, oGenRow(r, id))
			keys = append(keys, RowKey{Identity: id, Model: "m"})
		}
		rs, err := ParseRules([]byte(fmt.Sprintf(`{"schema":1,"version":1,"env":"test","families":[],"rows":[%s]}`, strings.Join(rowsJ, ","))))
		if err != nil {
			continue
		}
		parsed++
		body := oGenBody(r)
		ep := eps[r.Intn(3)]
		opts := PlanOptions{RequireParameters: r.Intn(4) == 0, RefuseUnknownFields: r.Intn(5) == 0}
		p, perr := Plan(rs, []byte(body), ep, keys, opts)
		var re *RejectError
		noValid := errors.Is(perr, ErrNoValidRows)
		if perr != nil && !errors.As(perr, &re) && !noValid {
			t.Fatalf("err %v", perr)
		}
		n++
		want, wre := planOracle(rs, p.Classification, ep, keys, opts)
		bad := []string{}
		for i, rp := range p.Rows {
			o := want[i]
			if rp.Servable != o.servable || rp.TruncateTo != o.trunc || rp.InvalidKey != o.invalid {
				bad = append(bad, fmt.Sprintf("row %d servable %v/%v trunc %d/%d invalid %v/%v", i, rp.Servable, o.servable, rp.TruncateTo, o.trunc, rp.InvalidKey, o.invalid))
			}
			if o.invalid && len(rp.Decisions) > 0 {
				bad = append(bad, fmt.Sprintf("row %d: invalid key with decisions", i))
			}
			var gotCh []string
			for _, d := range rp.Decisions {
				switch d.Do {
				case Drop:
					gotCh = append(gotCh, "drop "+d.Param+" "+d.Class)
				case Rewrite:
					gotCh = append(gotCh, "rewrite "+d.Param+" "+d.Class+" "+d.Translation)
				}
			}
			if strings.Join(gotCh, ";") != strings.Join(o.changes, ";") {
				bad = append(bad, fmt.Sprintf("row %d drop/rewrite got %v want %v", i, gotCh, o.changes))
			}
			var got []oAvoid
			for _, d := range rp.Decisions {
				if d.Do == Avoid {
					got = append(got, oAvoid{d.Param, d.Class, d.NoRule})
				}
				if d.NoRule && d.Do != Avoid {
					bad = append(bad, "norule on non-avoid")
				}
			}
			s := func(a []oAvoid) string {
				x := []string{}
				for _, v := range a {
					x = append(x, fmt.Sprint(v))
				}
				sort.Strings(x)
				return strings.Join(x, ";")
			}
			if s(got) != s(o.avoids) {
				bad = append(bad, fmt.Sprintf("row %d avoids got %s want %s (%v)", i, s(got), s(o.avoids), o.reasons))
			}
		}
		allInvalid := len(keys) > 0
		for _, o := range want {
			if !o.invalid {
				allInvalid = false
			}
		}
		if noValid != allInvalid {
			bad = append(bad, fmt.Sprintf("ErrNoValidRows %v, every key invalid %v", noValid, allInvalid))
		}
		if (re == nil) != (wre == nil) || (re != nil && (re.Param != wre.Param || re.Class != wre.Class)) {
			bad = append(bad, fmt.Sprintf("reject got %+v want %+v", re, wre))
		}
		// Reason: the first avoiding row's first decision for that value
		if re != nil {
			found := false
			for _, rp := range p.Rows {
				for _, d := range rp.Decisions {
					if d.Do == Avoid && d.Param == re.Param && d.Class == re.Class {
						if d.Reason != re.Reason {
							bad = append(bad, "reason mismatch "+d.Reason+" vs "+re.Reason)
						}
						found = true
						break
					}
				}
				if found {
					break
				}
			}
		}
		// Servable ordering invariant
		sv := p.Servable()
		for k := 1; k < len(sv); k++ {
			if sv[k].TruncateTo > sv[k-1].TruncateTo {
				bad = append(bad, "order")
			}
		}
		tr := 0
		for _, x := range sv {
			if x.TruncateTo > 0 {
				tr++
			}
		}
		if tr != 0 && tr != len(sv) {
			bad = append(bad, "mixed truncation")
		}
		if len(bad) > 0 {
			mism++
			t.Errorf("ep=%s opts=%+v body=%s\nrules=%s\nvalues=%+v\n%s", ep, opts, body, strings.Join(rowsJ, "\n"), p.Classification.Values, strings.Join(bad, "\n"))
		}
	}
	if parsed < 20000 {
		t.Errorf("only %d of the generated bundles parsed", parsed)
	}
	t.Logf("cases %d parsed %d mismatches %d", n, parsed, mism)
}
