package paramnorm

import (
	"errors"
	"fmt"
	"sort"
	"strings"
	"sync"
)

// Disposition is what to do with one value on one row.
type Disposition string

const (
	// Forward: send the value as it is.
	Forward Disposition = "forward"
	// Rewrite: send it after the named translation (Decision.Translation), and
	// notify the caller (D15). The value sits in the body fields
	// BodyFields(ep, Param) names, not always at Param (see BodyFields for
	// fields that hold other values too). A translation writes its target
	// field, which the request may also send itself (max_completion_tokens
	// rewritten to max_tokens beside a max_tokens; a thinking_budget becoming
	// reasoning_effort beside a reasoning_effort): Plan does not judge that
	// collision. The caller must not silently overwrite or drop either value;
	// how it resolves one is the rewriter's decision (Step 4).
	Rewrite Disposition = "rewrite"
	// Drop: remove it and notify (D7), from the body fields
	// BodyFields(ep, Param) names: a parameter may be read from a field of
	// another name (Anthropic's tool_choice.disable_parallel_tool_use is
	// parallel_tool_calls). A field can hold other values too: see
	// BodyFields before removing a whole field.
	Drop Disposition = "drop"
	// Avoid: the row cannot serve the request.
	Avoid Disposition = "avoid"
)

// PlanOptions are the request's routing preferences that change decisions.
type PlanOptions struct {
	// RequireParameters: the caller asked for strict guarantees
	// (provider.require_parameters): a drop-class value the row ignores or
	// refuses, an unknown drop-class value, a level approximation (another
	// level, or a level written as a bare on / off switch), a
	// thinking-mode translation (enabled as adaptive) and an output cap that
	// would need truncating all avoid the row instead (D7, D9, D10, D15).
	RequireParameters bool
	// RefuseUnknownFields: a body field the catalog does not know avoids every
	// row. Off in phase 1, which only records them (design section 3).
	RefuseUnknownFields bool
}

// Decision is what a row does with one value, and why.
type Decision struct {
	Value
	Status      Status
	Category    Category
	Do          Disposition
	Translation string
	// Reason is for people (logs); its wording may change. Use the fields.
	Reason string
	// NoRule: no rule for the row covers the value (Status unknown; rules of
	// the row's sites that conflict on it are folded into unknown too) and that
	// alone avoids the row. A gap in the rules' coverage, not a verdict on
	// the row; a limits check (Status also unknown) does not set it.
	NoRule bool
	// OffWins: a level (Do Drop) the request sends beside a value that turns
	// thinking off, which this row reads only once Apply writes it as the
	// row's own off. Off wins: the level has nothing to set and is removed,
	// whatever the row's rules say of it, so the row gets the request it would
	// get with the off alone. Apply makes the drop only together with the off;
	// where the body is left as it came, the level goes by the row's rules.
	// Status is still what the rules say of the level (unknown when they say
	// nothing): check OffWins before reading a Drop's reason from it.
	OffWins bool
	ruled   *Decision // OffWins: the decision by the row's rules alone
}

// RowPlan is one candidate row's plan for a request.
type RowPlan struct {
	Row RowKey
	// Servable: no value avoids the row, and its key is valid.
	Servable bool
	// InvalidKey: the row's key cannot name rules (RowKey.Valid is false), so
	// nothing can be said about what it serves. The row is not servable,
	// whatever the request carries, and has no Decisions: an invalid key is
	// bad input (see RowKey.Valid: an identity rule data cannot name, such
	// as on-chain text outside ASCII letters, digits and . _ -; no identity
	// and no address rule data can name; an empty model, one with '*', or
	// any value outside visible ASCII), not a row no rule covers yet, and
	// must not read as one with no limits.
	InvalidKey bool
	// Decisions: one per value the request carries (Classification.Values),
	// in that order, then any limits or unknown-field decisions Plan adds (so
	// a (param, class) can appear twice: forwarded by its status, avoided by
	// the row's limits).
	Decisions []Decision
	// TruncateTo, when set, is the output cap the request must be cut to on
	// this row (D10: no candidate fits the request, so it is truncated to the
	// largest cap first and to each fallback's own cap). It is a rewrite to
	// notify (D15) like a Rewrite decision: the cap's own Decision is unchanged
	// (Forward, or Rewrite on a row that respells it).
	// It applies to every cap spelling the request sends (max_tokens,
	// max_completion_tokens, max_output_tokens): the caller cuts each to at most it.
	TruncateTo int64
}

// PlanResult is the plan for a request over its candidate rows, in the order given.
type PlanResult struct {
	Rows           []RowPlan
	Classification Classification
}

// Servable returns the rows that can serve the request. Untruncated rows keep
// the order given; when the request is truncated (D10: no row fits it, so
// every servable row is), they come largest cap first, each cut to its own
// cap, so the caller tries the biggest answer first and falls back to smaller
// ones. Rows with equal caps keep the order given.
func (p PlanResult) Servable() []RowPlan {
	var out []RowPlan
	for _, r := range p.Rows {
		if r.Servable {
			out = append(out, r)
		}
	}
	sort.SliceStable(out, func(i, j int) bool { return out[i].TruncateTo > out[j].TruncateTo })
	return out
}

// RejectError is returned by Plan when no candidate can serve the request: the
// unsupported_parameter error (D11). Param and Class name the value that
// blocked (the one every candidate avoids, when there is one).
type RejectError struct {
	Param  string
	Class  string
	Reason string
}

func (e *RejectError) Error() string {
	return fmt.Sprintf("unsupported_parameter: %s (%s): %s", e.Param, e.Class, e.Reason)
}

// Decide returns what row rr does with value v (the table in rules_catalog.go).
func Decide(rr RowRules, v Value, opts PlanOptions) Decision {
	d := Decision{Value: v}
	cat, known := CategoryOfValue(v.Param, v.Class)
	if !known || v.Class == ClassUnknown {
		d.Category, d.Do, d.Reason = CategoryReject, Avoid, "not a value the catalog knows"
		return d
	}
	d.Category = cat
	if cat == CategoryPassthrough || cat == CategoryStructural || cat == CategoryContainer {
		d.Do = Forward
		return d
	}
	d.Status = rr.Lookup(v.Param, v.Class)
	drop := cat == CategoryDrop
	switch d.Status.Kind {
	case StatusSupported:
		d.Do = Forward
	case StatusTranslate:
		d.Translation = d.Status.Translation
		if opts.RequireParameters && (strings.HasPrefix(d.Translation, TranslationLevelPrefix) ||
			strings.HasPrefix(d.Translation, TranslationThinkingModePrefix)) {
			d.Do, d.Reason = Avoid, "an approximation (another level or thinking mode) under require_parameters"
		} else if opts.RequireParameters && thinkingLevels[v.Param] && v.Class != ClassUnknown && !offClass(v.Class) && onOffSwitches[d.Translation] {
			// a level written as a bare on switch loses the level: the row
			// thinks, at a depth the caller did not choose
			d.Do, d.Reason = Avoid, "an approximation (a level written as an on switch) under require_parameters"
		} else {
			d.Do = Rewrite
		}
	case StatusIgnored, StatusRejected:
		what := map[StatusKind]string{StatusIgnored: "ignored", StatusRejected: "refused"}[d.Status.Kind]
		switch {
		case drop && !opts.RequireParameters:
			d.Do, d.Reason = Drop, "the row "+what+" it"
		case drop:
			d.Do, d.Reason = Avoid, "the row "+what+" it (require_parameters)"
		default:
			d.Do, d.Reason = Avoid, "the row "+what+" it"
		}
	default: // unknown
		switch {
		case isOutputCap(v.Param):
			// Every row takes an output cap: whether it fits is the row's
			// limits' question (D10), not this status's.
			d.Do = Forward
		case drop && !opts.RequireParameters:
			d.Do = Forward // as before rules existed
		case drop:
			d.Do, d.Reason, d.NoRule = Avoid, "no rule says the row serves it (require_parameters)", true
		default:
			d.Do, d.Reason, d.NoRule = Avoid, "no rule says the row serves it", true
		}
	}
	return d
}

// outputCapParams are the spellings of the output cap; Limits answers each
// from max_tokens.
var outputCapParams = []string{"max_tokens", "max_completion_tokens", "max_output_tokens"}

func isOutputCap(param string) bool {
	for _, p := range outputCapParams {
		if p == param {
			return true
		}
	}
	return false
}

// Plan decides, for each candidate row, whether it can serve a request body
// sent on endpoint ep, and what is translated or dropped there. It does not
// change the body. When no candidate can serve the request it returns the
// plan and a *RejectError, or ErrNoValidRows when no candidate's key is valid
// (RowKey.Valid; such rows are never servable, see RowPlan.InvalidKey). Any
// other error is ErrNotObject (the body is not one JSON object) or
// ErrEndpoint (ep is not chat, messages or responses).
//
// A Rewrite decision is a translation for Apply to carry out. Apply carries
// out only those whose result is certain and leaves the rest as sent, listed
// in ApplyResult.Skipped (a translation it does not write, such as thinking
// on to a switch other than enable_thinking, a budget to a level, or between max_tokens and
// max_completion_tokens; an off the request contradicts elsewhere; see
// Skipped). Three such translations Plan turns into Avoid instead, because the
// value would reach the row as sent: a thinking-mode translation outside
// messages, thinking.type between_tools, and stop_sequences to stop outside chat.
//
// Off wins over a level: where the row needs the request's off written as its
// own switch, a level sent beside it is dropped, whatever the rules say of it
// and under require_parameters too (Decision.OffWins), unless the request also
// asks for thinking some other way.
//
// The output cap follows D10 across the candidates: rows whose cap is below
// the request are avoided while another servable row fits it; when none fits,
// every servable row gets TruncateTo (its own cap), so a caller tries the
// largest cap first (refused under require_parameters); a row whose cap would
// leave less than AnswerRoom above the request's thinking budget is avoided
// instead (the upstream refuses budget >= max_tokens, and a thin margin lets
// the thinking use up the cap). With no cap sent, the row's cap (injected, D6)
// must leave the same room. That holds only where the budget
// reaches the upstream as a budget: not on a row that translates it to a
// level, nor when the request turns thinking off. A request below a row's min
// avoids that row; so does a thinking budget outside the row's budget limits.
// A level the row translates into a budget (reasoning_effort to
// thinking.budget_tokens) gets no room check: the budget is the translation's
// own, and the caller that rewrites (Step 4) must pick it below TruncateTo.
//
// The verdicts depend on the set of rows passed: under D10 a row is avoided
// only while another row in the set fits the cap, so removing a row can turn
// another from avoided into truncated-and-served. To choose an error (D11),
// plan twice:
//   - over every candidate, before health and the caller's own routing rules
//     filter them: a RejectError means no row serves the request (400);
//   - again over the rows the filters kept, and route by that plan: a
//     RejectError there, after the first plan found a servable row, means the
//     request is served only by rows the filters removed (503 when they were
//     unhealthy, 403 when the caller's rules excluded them). ErrNoValidRows
//     there (the filters kept only rows with invalid keys) means the same.
//
// Do not read the kept rows' verdicts off the first plan: a kept row it
// avoided because an excluded row fitted may be servable once that row is
// gone. A row with no limits data counts as fitting any cap (nothing measured
// says it does not), so it is preferred over a row whose measured cap is
// below the request. With no rows, Plan returns an empty plan and no error;
// the caller has nothing to route to and answers as it does today.
//
// A request that sends no output cap gets the row's (ForRow(...).Limits)
// injected by the enforcing caller (D6).
func Plan(rs *Ruleset, body []byte, ep Endpoint, rows []RowKey, opts PlanOptions) (PlanResult, error) {
	cls, err := Classify(body, ep)
	if err != nil {
		return PlanResult{}, err
	}
	res := PlanResult{Classification: cls}
	// A budget that reaches the row's upstream as a budget is checked against
	// the limits the rules give it (thinking.budget_tokens, or its translation
	// target's); the largest such budget is the one truncation must leave room
	// for.
	// The cap must stay above a budget only where the budget reaches the
	// upstream as a budget (the upstream refuses budget >= max_tokens): not
	// where the row translates it to a level, or the request turns thinking
	// off. That is decided per row, below.
	var budgets []Value
	thinkingOff := false
	for _, v := range cls.Values {
		if budgetParams[v.Param] && v.HasNumber {
			budgets = append(budgets, v)
		}
		if thinkingOffValue(v) {
			thinkingOff = true
		}
	}
	// Every cap spelling is checked against the row's min (an upstream may
	// read any of them); the largest is the one that must fit under its max.
	var caps []Value
	var capValue *Value
	for i, v := range cls.Values {
		if isOutputCap(v.Param) && v.HasNumber {
			caps = append(caps, v)
			if capValue == nil || v.Number > capValue.Number {
				capValue = &cls.Values[i]
			}
		}
	}
	type capFit struct {
		max      int64
		hasMax   bool
		tooSmall bool
		// budget is the thinking budget that reaches this row's upstream as
		// a budget (nil when none does): the cap must stay above it.
		budget *Value
	}
	fits := make([]capFit, len(rows))
	// The same for every row, and it parses the body: asked once, if at all.
	canMoveStop := sync.OnceValue(func() bool { return canMoveStopSequences(body) })
	for i, row := range rows {
		if !row.Valid() {
			res.Rows = append(res.Rows, RowPlan{Row: row, InvalidKey: true})
			continue // fits[i] stays zero: never truncated, never "fits"
		}
		rr := rs.ForRow(row, ep)
		rp := RowPlan{Row: row, Servable: true}
		var rowBudget *Value
		asBudget := map[string]bool{} // budget spellings that reach this row's upstream as a budget
		decs := make([]Decision, len(cls.Values))
		toAdaptive := false // thinking.type becomes adaptive, which takes no budget: thinking.budget_tokens goes with it
		for j, v := range cls.Values {
			decs[j] = Decide(rr, v, opts)
			if ep != EndpointMessages && decs[j].Do == Rewrite && strings.HasPrefix(decs[j].Translation, TranslationThinkingModePrefix) {
				// Apply writes a thinking mode on messages only: elsewhere the
				// value would go as sent, which the row's rules say it cannot take.
				decs[j].Do, decs[j].Reason = Avoid, "a thinking-mode translation applies on messages only"
			}
			if ep != EndpointChat && v.Param == "stop_sequences" && decs[j].Do == Rewrite {
				// stop is a chat field: elsewhere Apply leaves the value as sent,
				// which the row's rules say it cannot take.
				decs[j].Do, decs[j].Reason = Avoid, "stop_sequences becomes stop on chat only"
			}
			if opts.RequireParameters && v.Param == "stop_sequences" && decs[j].Do == Rewrite && !canMoveStop() {
				// Apply would leave it as sent and the row would drop it: without
				// require_parameters the caller's stop holds, with it nothing is lost.
				decs[j].Do, decs[j].Reason = Avoid, "stop_sequences cannot become stop: stop is sent with other bytes, or it is not a list of non-blank strings (require_parameters)"
			}
			if v.Param == "thinking.type" && v.Class == "between_tools" && decs[j].Do == Rewrite {
				// Apply does not carry out this translation (between_tools is
				// not off, so it cannot become another off switch): the value
				// would go as sent, which the row's rules say it cannot take.
				decs[j].Do, decs[j].Reason = Avoid, "the row cannot take it as sent"
			}
			// Only on messages: Apply writes the mode there alone (chat rows that
			// read thinking.type know enabled / disabled), so elsewhere the
			// budget stays in the body and is judged as sent.
			if ep == EndpointMessages && v.Param == "thinking.type" && decs[j].Do == Rewrite && decs[j].Translation == TranslationThinkingModePrefix+"adaptive" {
				toAdaptive = true
			}
		}
		offWins(body, ep, decs)
		for j, v := range cls.Values {
			// Only where the rules say the row takes the value and ignores it: a
			// row that refuses it refuses it without tools too, and one with no
			// rule may (an OpenAI-style upstream refuses tool_choice without tools).
			if (v.Param == "tool_choice" || v.Param == "function_call") && v.Class == "none" &&
				decs[j].Do == Avoid && decs[j].Status.Kind == StatusIgnored && offersNoTools(cls) {
				decs[j].Do, decs[j].Reason = Forward, "the request offers no tools: there is nothing to turn off"
			}
		}
		for j, v := range cls.Values {
			d := decs[j]
			if toAdaptive && v.Param == "thinking.budget_tokens" && v.Class != ClassUnknown {
				// Removed with the switch (Apply reports it dropped): whatever
				// the row's rules say of a budget, none reaches it. A budget of
				// class ? (a case variant, not a count) keeps its Avoid: Apply
				// then leaves the whole body as it came.
				d.Do, d.Reason, d.NoRule = Forward, "removed with thinking.type adaptive", false
				rp.Decisions = append(rp.Decisions, d)
				continue
			}
			rp.Decisions = append(rp.Decisions, d)
			if d.Do == Avoid {
				rp.Servable = false
			}
			if !thinkingOff && budgetParams[v.Param] && v.HasNumber && reachesAsBudget(d) {
				asBudget[v.Param] = true
				if rowBudget == nil || v.Number > rowBudget.Number {
					rowBudget = &cls.Values[j]
				}
			}
		}
		if ep == EndpointMessages && refusedHolder(&rp) {
			rp.Servable = false
		}
		if opts.RefuseUnknownFields && len(cls.Unknown) > 0 {
			rp.Servable = false
			rp.Decisions = append(rp.Decisions, Decision{
				Value: Value{Param: cls.Unknown[0], Class: ClassUnknown}, Category: CategoryReject, Do: Avoid,
				Reason: "a field the catalog does not know",
			})
		}
		for _, b := range budgets {
			if !asBudget[b.Param] {
				continue // a level, or thinking off: no budget limits apply
			}
			target := b.Param
			if st := rr.Lookup(b.Param, ClassPresent); st.Kind == StatusTranslate && st.Translation == "thinking.budget_tokens" {
				target = st.Translation // a budget sent as another spelling meets the target's limits
			}
			if l, ok := rr.Limits(target); ok {
				switch {
				case l.Min > 0 && b.Number < int64(l.Min):
					rp.Servable = false
					rp.Decisions = append(rp.Decisions, capDecision(b, fmt.Sprintf("below the row's minimum thinking budget %d", l.Min)))
				case l.Max > 0 && b.Number > int64(l.Max):
					rp.Servable = false
					rp.Decisions = append(rp.Decisions, capDecision(b, fmt.Sprintf("above the row's maximum thinking budget %d", l.Max)))
				}
			}
		}
		if capValue == nil {
			// No cap sent: the cap an enforcing caller injects (the row's max,
			// D6) must still fit, and leave room above the thinking budget.
			if l, ok := rr.Limits("max_tokens"); ok && l.Max > 0 {
				switch {
				case l.Min > l.Max:
					rp.Servable = false
					rp.Decisions = append(rp.Decisions, Decision{Value: Value{Param: "max_tokens", Class: ClassPresent}, Category: CategoryTranslate, Do: Avoid,
						Reason: fmt.Sprintf("the row's limits leave no cap (min %d above max %d)", l.Min, l.Max)})
				case rowBudget != nil && int64(l.Max)-rowBudget.Number < AnswerRoom:
					// the budget blocks here, so the decision names it: the
					// request sent no cap
					rp.Servable = false
					rp.Decisions = append(rp.Decisions, capDecision(*rowBudget,
						fmt.Sprintf("the row's cap %d leaves less than %d tokens above the thinking budget %d", l.Max, AnswerRoom, rowBudget.Number)))
				}
			}
		}
		if capValue != nil {
			if l, ok := rr.Limits(capValue.Param); ok {
				switch {
				case l.Max > 0 && l.Min > l.Max:
					// Sites' limits can intersect to nothing: no cap fits the row.
					rp.Servable = false
					rp.Decisions = append(rp.Decisions, capDecision(*capValue, fmt.Sprintf("the row's limits leave no cap (min %d above max %d)", l.Min, l.Max)))
				default:
					for _, cv := range caps {
						if l.Min > 0 && cv.Number < int64(l.Min) {
							rp.Servable = false
							rp.Decisions = append(rp.Decisions, capDecision(cv, fmt.Sprintf("below the row's minimum %d", l.Min)))
						}
					}
					if l.Max > 0 && capValue.Number > int64(l.Max) {
						fits[i] = capFit{max: int64(l.Max), tooSmall: true, budget: rowBudget}
					}
				}
			}
		}
		res.Rows = append(res.Rows, rp)
	}
	if capValue != nil {
		anyFits := false
		for i, rp := range res.Rows {
			if rp.Servable && !fits[i].tooSmall {
				anyFits = true
			}
		}
		for i := range res.Rows {
			// Every cap avoid is recorded, on an already unservable row too
			// (as the min check does), so the 400 can name a cap every row
			// avoids; only truncation needs a servable row.
			if !fits[i].tooSmall {
				continue
			}
			switch {
			case anyFits:
				res.Rows[i].Servable = false
				res.Rows[i].Decisions = append(res.Rows[i].Decisions, capDecision(*capValue,
					fmt.Sprintf("above the row's cap %d while another row fits it", fits[i].max)))
			case opts.RequireParameters:
				res.Rows[i].Servable = false
				res.Rows[i].Decisions = append(res.Rows[i].Decisions, capDecision(*capValue,
					fmt.Sprintf("above the row's cap %d (require_parameters)", fits[i].max)))
			case fits[i].budget != nil && fits[i].max-fits[i].budget.Number < AnswerRoom:
				res.Rows[i].Servable = false
				res.Rows[i].Decisions = append(res.Rows[i].Decisions, capDecision(*capValue,
					fmt.Sprintf("truncating to the row's cap %d leaves less than %d tokens above the thinking budget %d",
						fits[i].max, AnswerRoom, fits[i].budget.Number)))
			case res.Rows[i].Servable:
				res.Rows[i].TruncateTo = fits[i].max
			}
		}
	}
	if len(res.Servable()) == 0 && len(rows) > 0 {
		if rej := rejectFor(res); rej != nil {
			return res, rej
		}
		return res, ErrNoValidRows
	}
	return res, nil
}

// offWins marks the levels an off in the same request overrides on this row
// (Decision.OffWins). Only where the row needs the off written another way:
// left beside a level it would be sent as it came and lost, and the row would
// think and bill for it. Not where anything else asks for thinking (a switch
// on, a thinking mode) or cannot be read, nor where Apply could not write the
// off: such a request goes as before.
func offWins(body []byte, ep Endpoint, decs []Decision) {
	off := false
	for _, d := range decs {
		switch {
		case d.Class == ClassUnknown:
			// Apply forwards a body holding any value it cannot read as
			// sent (overriddenLevels): the level is not dropped there.
			return
		case !thinkingLevels[d.Param] && !thinkingSwitches[d.Param]:
		case offClass(d.Class):
			if d.Do == Avoid {
				return // the row cannot turn thinking off this way: it is avoided for that
			}
			off = off || d.Do == Rewrite
		}
	}
	if !off {
		return
	}
	var rest, levels []Decision
	for _, d := range decs {
		if thinkingLevels[d.Param] && !offClass(d.Class) {
			levels = append(levels, d)
		} else {
			rest = append(rest, d)
		}
	}
	if len(levels) == 0 || !offWritable(body, ep, rest, levels) {
		return // offWritable is false too where a switch asks for thinking
	}
	for i, d := range decs {
		if thinkingLevels[d.Param] && !offClass(d.Class) {
			decs[i].ruled = &d
			decs[i].Do, decs[i].Translation, decs[i].NoRule, decs[i].OffWins = Drop, "", false, true
			decs[i].Reason = "the request turns thinking off, so the level sets nothing"
		}
	}
}

// ErrNoValidRows is returned by Plan, with the plan, when every candidate
// row's key is invalid (RowKey.Valid): nothing was judged, so it is not the
// request's fault (no RejectError, which is a 400). The caller answers as for
// rows it cannot use.
var ErrNoValidRows = errors.New("paramnorm: no candidate row has a valid key")

// toolSources are the parameters that offer the model tools, or a search or
// sandbox an upstream may run as one.
var toolSources = map[string]bool{
	"tools": true, "functions": true, "mcp_servers": true, "container": true,
	"web_search_options": true, "enable_search": true, "search_options": true,
}

// offersNoTools reports whether the request sends none of the parameters that
// offer tools, and no field the catalog does not know (a stored prompt or
// previous_response_id may bring tools). It reads the classification only:
// tools declared inside a message, which no API documents, are not looked for.
func offersNoTools(cls Classification) bool {
	if len(cls.Unknown) > 0 {
		return false
	}
	for _, v := range cls.Values {
		if toolSources[v.Param] {
			return false
		}
	}
	return true
}

// refusedHolder handles the one body field that holds two judged values: on
// /v1/messages, tool_choice carries disable_parallel_tool_use (the
// parallel_tool_calls value). A row that refuses tool_choice "auto" gets a
// Drop for it, but while parallel_tool_calls is forwarded the object cannot
// be removed (BodyFields: the more specific decision wins), so the row would
// receive the value it refuses. Such a row is avoided instead; a row that
// only ignores "auto" keeps the object, harmlessly. Conservative: a
// parallel_tool_calls sent at the top level instead is treated the same.
func refusedHolder(rp *RowPlan) bool {
	held := false
	for _, d := range rp.Decisions {
		if d.Param == "parallel_tool_calls" && d.Do != Drop && d.Do != Avoid {
			held = true
		}
	}
	if !held {
		return false
	}
	for i, d := range rp.Decisions {
		if d.Param == "tool_choice" && d.Do == Drop && d.Status.Kind == StatusRejected {
			rp.Decisions[i].Do = Avoid
			rp.Decisions[i].Reason = "the row refuses it, and parallel_tool_calls (which tool_choice may carry as disable_parallel_tool_use) is forwarded"
			return true
		}
	}
	return false
}

// AnswerRoom is the room, in tokens above a thinking budget that reaches the
// upstream, that a cap Plan chooses must leave for the answer: a truncated
// cap (D10) or the row's cap injected when the request sent none. Otherwise
// the thinking can use up the cap and the client pays for thinking with no
// answer. The request's own cap is not checked: a client may leave itself
// less room. (A truncated cap always leaves less room than the request did,
// so "the request's own room or AnswerRoom, whichever is smaller" is the
// same rule.)
const AnswerRoom = 1024

func capDecision(v Value, reason string) Decision {
	return Decision{Value: v, Category: CategoryTranslate, Do: Avoid, Reason: reason}
}

// rejectFor names the value that blocked: one every row with a valid key
// avoids, else the first such row's first. Rows with invalid keys judged
// nothing and are left out; nil when there are no other rows.
func rejectFor(res PlanResult) *RejectError {
	count := map[[2]string]int{}
	first := map[[2]string]Decision{}
	var order [][2]string
	valid := 0
	for _, rp := range res.Rows {
		if rp.InvalidKey {
			continue
		}
		valid++
		seen := map[[2]string]bool{}
		for _, d := range rp.Decisions {
			if d.Do != Avoid {
				continue
			}
			k := [2]string{d.Param, d.Class}
			if seen[k] {
				continue
			}
			seen[k] = true
			if _, ok := first[k]; !ok {
				first[k] = d
				order = append(order, k)
			}
			count[k]++
		}
	}
	for _, k := range order {
		if count[k] == valid {
			d := first[k]
			return &RejectError{Param: d.Param, Class: d.Class, Reason: d.Reason}
		}
	}
	if len(order) > 0 {
		d := first[order[0]]
		return &RejectError{Param: d.Param, Class: d.Class, Reason: d.Reason}
	}
	if valid == 0 {
		return nil
	}
	return &RejectError{Reason: "no candidate rows"}
}

// budgetParams are the thinking-budget spellings.
var budgetParams = map[string]bool{"thinking.budget_tokens": true, "thinking_budget": true, "chat_template_kwargs.thinking_budget": true}

// reachesAsBudget: the decision sends the value upstream as a thinking
// budget (as sent, or respelled as another budget field), not as a level.
func reachesAsBudget(d Decision) bool {
	switch d.Do {
	case Forward:
		return true
	case Rewrite:
		// thinking.budget_tokens, or chat_template_kwargs (a budget moved into
		// chat_template_kwargs.thinking_budget); reasoning_effort /
		// output_config.effort turn it into a level.
		return budgetParams[d.Translation] || d.Translation == "chat_template_kwargs"
	}
	return false
}

// thinkingOffValue: the request asks for thinking off (D9), so no budget
// takes effect.
func thinkingOffValue(v Value) bool {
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

// onOffSwitches are the translation targets that carry only on / off: a
// level written to one keeps thinking on and loses its depth.
var onOffSwitches = map[string]bool{"enable_thinking": true, "thinking": true, "chat_template_kwargs": true}
