package paramnorm

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"sync"
)

// MaxRulesBody is the largest request body NormalizeWithRules plans. A larger
// one (inline media, mostly) is not planned: the rules' drops and
// translations are not made (RulesTooLarge), and Normalize still runs.
const MaxRulesBody = 1 << 20

// RulesOutcome says what the rules part of NormalizeWithRules did.
type RulesOutcome string

const (
	// RulesNone: the rules were not used (Options.Rules Off; a caller cannot
	// tell this apart from the rest, so it must set Options.Rules itself) or
	// hold nothing for this row on this surface (no ruleset, a key rule data
	// cannot name, no rule row and no matching family rule for the key on
	// the surface, a surface rules do not cover, a plan that did not come
	// back for the row). The request's drops and translations come from the
	// Row alone, as by Normalize (CapFromRules may still be set: the cap is
	// read first).
	RulesNone RulesOutcome = "none"
	// RulesPlanned: the rules hold something for the row and the body was
	// planned on it; RuleChanges lists what was dropped or rewritten and
	// RuleSkipped what was left as sent, either possibly empty. Also a body
	// that is not a JSON object, which has nothing to plan (no changes), and
	// one whose key no plan row could take (ErrNoValidRows).
	RulesPlanned RulesOutcome = "planned"
	// RulesUnreadable: the rules would have dropped or rewritten something,
	// and a value the library cannot read (class ?) stopped all of it (see
	// Apply). The body goes on as it came.
	RulesUnreadable RulesOutcome = "unreadable"
	// RulesTooLarge: the body is over MaxRulesBody and was not planned.
	RulesTooLarge RulesOutcome = "too_large"
	// RulesFailed: planning or applying failed (RulesErr) or panicked
	// (RulesPanicked); the body goes on as it came.
	RulesFailed RulesOutcome = "failed"
)

// RulesResult is what NormalizeWithRules did.
type RulesResult struct {
	// Result is Normalize's, run on the body after the rules: Body is the
	// body to send.
	Result
	// Rules says what the rules part did.
	Rules RulesOutcome
	// RuleChanges are Apply's changes (Step StepRules): the values the row's
	// rules dropped or rewrote.
	RuleChanges []Change
	// RuleSkipped are the rewrites the rules asked for and Apply left as
	// sent (ApplyResult.Skipped).
	RuleSkipped []Decision
	// CapFromRules is true when the output cap Normalize used (CapOutput) is
	// the rules' max_tokens limit for the row on this surface: the Row has no
	// cap, or one not below the rules'. False when Row.MaxCompletionTokens is
	// lower and so is the cap used.
	CapFromRules bool
	// RulesErr is the error behind RulesFailed, when it was an error. Its
	// text comes from the library (a JSON syntax error may quote a byte of
	// the body), so a caller that must not log anything derived from a
	// request should count it, not log it.
	RulesErr error
	// RulesPanicked is true when the rules part panicked (RulesFailed). What
	// was recovered is not kept: it may quote the body.
	RulesPanicked bool
	// LevelsFromRules is true when the request carried a reasoning_effort
	// level the rules have a verdict on and the levels handed to Normalize
	// were the ones the rules say the row supports, in place of
	// Row.ReasoningEffortLevels.
	LevelsFromRules bool
	// RulesDryRun is true when Options.Rules was DryRun: RuleChanges are what
	// the rules would have done; none of it is in Body. A caller that counts
	// RuleChanges as changes made must check it.
	RulesDryRun bool
}

// NormalizeWithRules handles one request for one row from the row's rules
// where they say something, and from the Row (the caller's own config) where
// they do not. It is the broker's entry point for its own row (D16: the broker
// rewrites for the rows it serves; K26: the rules are the one copy of what the
// row can do).
//
// With Options.Rules On, when the rules hold something for key on the
// request's surface (Request.Format: APIFormatOpenAI is chat,
// APIFormatAnthropic is messages):
//
//  1. the body is planned on that row alone (Plan) and the row's explicit
//     drops and translations are carried out (Apply). Nothing is refused: a
//     value the row cannot serve (Plan's RejectError for a single row) is
//     sent as it came; routing around it is not the row's own business;
//  2. the output cap (Options.CapOutput) is the smaller of the rules'
//     max_tokens limit for the row on this surface and
//     Row.MaxCompletionTokens: the rules say the most the row takes, and the
//     caller can lower it (to protect its engine) but not raise it. Where
//     only one of the two is given, that one. It is clamped and
//     injected as Normalize does with the Row's: under max_completion_tokens
//     when the Row declares only that spelling, else max_tokens;
//  3. Normalize runs on the result, with the Row for everything else: the
//     max_tokens spelling, how thinking is written for the engine
//     (SupportedParameters, ReasoningEffortLevels, ThinkingTypes) and the
//     request profile. On a Row that writes a graded level
//     (Row.ReasoningEffortLevels) and a request whose level the rules have a
//     verdict on, the levels are the ones the rules say the row supports
//     (LevelsFromRules): a level the rules mark supported, or translate to a
//     level they mark supported (the built-in rules only do that; a test
//     holds them to it), reaches the engine as it is, whatever the Row
//     lists; one they mark
//     ignored or rejected is resolved against those supported levels. A
//     level no rule covers is resolved against the Row's levels, as before
//     the rules. A Row with no levels writes only on/off, as the config says,
//     and a client's "minimal" there is off even where the rules translate it
//     to a level (Kai 12-15: minimal is off on an on/off row; not where
//     another switch in the request asks for thinking, nor where the client
//     set the row's own switch, see minimalOnOnOffRow); levels are
//     written only through chat_template_kwargs.
//
// Otherwise (Options.Rules Off, or nothing in the rules for the row) the
// request is handled by Normalize from the Row alone, as before rules
// existed. With Options.Rules DryRun the rules part runs and is reported, and
// the request is handled as with Off.
//
// The rules part never fails the request: an error or a panic in it leaves
// the body as it came (RulesFailed), and Normalize still runs (the output
// cap protects the engine and is never skipped): with the same cap (the
// rules' limit is read first) and the Row's levels (with the Row's cap alone
// only if finding
// the row's rules, or reading their cap, is what panicked). An error
// from Normalize is returned as Normalize returns it (its Result then holds
// the body Normalize was given, the rules' changes already made).
func NormalizeWithRules(req Request, rules *Ruleset, key RowKey, row *Row, opts Options) (RulesResult, error) {
	res := RulesResult{Rules: RulesNone}
	body := req.Body
	capRow := row
	if ep, ok := rulesEndpoint(req.Format); ok && opts.Rules != Off && rules != nil && key.Valid() && safeHasRules(&res, rules, key, ep) {
		var max int
		body, max = planAndApply(&res, rules, req.Body, ep, key)
		if res.Rules != RulesFailed && opts.Translate == On {
			// Before the dry run's reset: its RuleChanges then report
			// what a real run would do.
			body = minimalOnOnOffRow(&res, req.Body, body, row)
		}
		if opts.Rules == DryRun {
			// Reported only: the body and the cap stay as without rules.
			body, max = req.Body, 0
			res.RulesDryRun = true
		}
		var levels []string
		if opts.Rules != DryRun && res.Rules != RulesFailed && row != nil && len(row.ReasoningEffortLevels) > 0 {
			levels = safeRulesLevels(&res, rules, key, ep, body)
			if res.Rules == RulesFailed {
				// A panic there: the rules' changes are undone, so the body
				// goes on as it came, as after any failure in the rules part.
				body = req.Body
				res.RuleChanges, res.RuleSkipped = nil, nil
			}
		}
		if (max > 0 && opts.CapOutput != Off) || levels != nil {
			// The Row with only its cap and its levels replaced: every
			// other field (the cap's spelling, how thinking is written for
			// the engine, the request profile) is still the caller's.
			r := Row{}
			if row != nil {
				r = *row
			}
			if max > 0 && opts.CapOutput != Off && (r.MaxCompletionTokens <= 0 || r.MaxCompletionTokens >= max) {
				r.MaxCompletionTokens = max
				res.CapFromRules = true
			}
			if levels != nil {
				r.ReasoningEffortLevels = levels
				res.LevelsFromRules = true
			}
			capRow = &r
		}
	}
	nres, err := Normalize(Request{Body: body, Format: req.Format}, capRow, opts)
	res.Result = nres
	return res, err
}

// minimalOnOnOffRow puts back a client's reasoning_effort "minimal" the rules
// rewrote to a level, on a Row where the reasoning translation writes
// minimal as off (minimalAsOff: no level it can write, a switch that can
// write off): the translation then writes it as off, as without the rules
// (Kai 12-15), where the rules' level would have been written as on. The
// rules' change to it is no longer reported. Only when the reasoning
// translation runs (Options.Translate On). Not where the client set the
// native switch itself (the
// translation then leaves the body alone, and the rules' level is what
// goes), nor where another switch asks for thinking (switchAsksForThinking:
// minimal is on there).
func minimalOnOnOffRow(res *RulesResult, orig, body []byte, row *Row) []byte {
	if row == nil || bytes.Equal(orig, body) {
		return body
	}
	native := nativeReasoningParam(row)
	if native == "" {
		return body
	}
	var o map[string]json.RawMessage
	if json.Unmarshal(orig, &o) != nil {
		return body
	}
	var effort string
	if json.Unmarshal(o[reasoningEffortKey], &effort) != nil || !minimalAsOff(effort, native, row) {
		return body
	}
	var m map[string]interface{}
	dec := json.NewDecoder(bytes.NewReader(body))
	dec.UseNumber()
	if dec.Decode(&m) != nil || m == nil || nativeReasoningParamSet(m, native) || switchAsksForThinking(m) {
		return body
	}
	cur, _ := m[reasoningEffortKey].(string)
	if _, level := ReasoningEffortRank(strings.ToLower(strings.TrimSpace(cur))); !level || cur == effort {
		// Not rewritten to another level: dropped (off wins), or written
		// as off ("none"), or left as sent.
		return body
	}
	m[reasoningEffortKey] = effort
	out, err := json.Marshal(m)
	if err != nil {
		return body
	}
	kept := res.RuleChanges[:0:0]
	for _, ch := range res.RuleChanges {
		if ch.Param != reasoningEffortKey {
			kept = append(kept, ch)
		}
	}
	res.RuleChanges = kept
	return out
}

// planRules and applyRules are Plan and Apply; a test replaces them to make
// the rules part fail or panic.
var (
	planRules  = Plan
	applyRules = Apply
)

// planAndApply is NormalizeWithRules's rules part. It returns the body to
// hand to Normalize and the rules' output cap for the row (0 for none). A
// panic leaves body as it came, with the rules' limit if it was read.
func planAndApply(res *RulesResult, rules *Ruleset, body []byte, ep Endpoint, key RowKey) (out []byte, max int) {
	// The limit is read first and kept through a later panic: the Row may have
	// no cap, or a higher one, and the engine needs the lower.
	capped := 0
	defer func() {
		if r := recover(); r != nil {
			res.Rules, res.RulesPanicked = RulesFailed, true
			res.RuleChanges, res.RuleSkipped = nil, nil
			out, max = body, capped
		}
	}()
	if l, ok := rules.Limits(key, ep, "max_tokens"); ok && l.Max > 0 {
		max, capped = l.Max, l.Max
	}
	if len(body) > MaxRulesBody {
		res.Rules = RulesTooLarge
		return body, max
	}
	plan, err := planRules(rules, body, ep, []RowKey{key}, PlanOptions{})
	var reject *RejectError
	switch {
	case err == nil, errors.As(err, &reject):
		// A RejectError is the verdict for a single row that cannot serve
		// a value: the row's drops and translations are still made.
	case errors.Is(err, ErrNotObject), errors.Is(err, ErrNoValidRows):
		// Nothing to plan: the body goes as it came, for the engine to
		// answer, as it always has.
		res.Rules = RulesPlanned
		return body, max
	default:
		res.Rules, res.RulesErr = RulesFailed, err
		return body, max
	}
	if len(plan.Rows) != 1 || plan.Rows[0].InvalidKey {
		return body, max
	}
	rp := plan.Rows[0]
	res.Rules = RulesPlanned
	acts, unknown := false, false
	for _, d := range rp.Decisions {
		if d.Class == ClassUnknown {
			unknown = true
		}
		if d.Status.Kind != StatusUnknown && (d.Do == Drop || d.Do == Rewrite) {
			acts = true
		}
	}
	if !acts {
		return body, max
	}
	ar, err := applyRules(body, ep, rp)
	if err != nil {
		res.Rules, res.RulesErr = RulesFailed, err
		return body, max
	}
	if unknown && len(ar.Changes) == 0 {
		res.Rules = RulesUnreadable
	}
	res.RuleChanges, res.RuleSkipped = ar.Changes, ar.Skipped
	return ar.Body, max
}

// rulesEndpoint is the rules' endpoint for a request surface.
func rulesEndpoint(format string) (Endpoint, bool) {
	switch format {
	case APIFormatOpenAI:
		return EndpointChat, true
	case APIFormatAnthropic:
		return EndpointMessages, true
	}
	return "", false
}

// hasRules reports whether the rules can say anything about row on ep: a
// row rule for it (with or without an endpoint, by identity or by address),
// or a family rule whose model pattern matches the row's model. A no saves
// parsing the body.
func (r *Ruleset) hasRules(row RowKey, ep Endpoint) bool {
	if r == nil {
		return false
	}
	row, ok := row.norm()
	if !ok {
		return false
	}
	for _, g := range r.familyGroups(row) {
		if len(g) > 0 {
			return true
		}
	}
	for _, id := range rowLayers(row, ep) {
		if _, ok := r.rows[id]; ok {
			return true
		}
	}
	return false
}

var builtinRuleset = sync.OnceValues(func() (*Ruleset, error) {
	rs, err := ParseRules(BuiltinRules())
	if err != nil {
		return nil, fmt.Errorf("paramnorm: built-in rules: %w", err)
	}
	return rs, nil
})

// BuiltinRuleset returns the built-in rules (BuiltinRules), parsed once. The
// library's tests parse them; an error means a broken build.
func BuiltinRuleset() (*Ruleset, error) { return builtinRuleset() }

// rulesLevels is the reasoning_effort levels the rules say the row serves as
// sent (supported), in ladder order, for a body whose reasoning_effort level
// the rules have a verdict on. It is nil when the body carries no level on
// the ladder, when the rules have no verdict on its level (a level no rule
// covers is resolved against the Row's levels, as before the rules), or when
// they name no level supported.
func rulesLevels(rules *Ruleset, key RowKey, ep Endpoint, body []byte) []string {
	// The exact key, as Classify and the reasoning translation read it (a
	// struct tag would also take a case variant of the key).
	var top map[string]json.RawMessage
	var effort string
	if json.Unmarshal(body, &top) != nil || json.Unmarshal(top[reasoningEffortKey], &effort) != nil {
		return nil
	}
	level := strings.ToLower(strings.TrimSpace(effort))
	if _, ok := ReasoningEffortRank(level); !ok || rules.Lookup(key, ep, "reasoning_effort", level).Kind == StatusUnknown {
		return nil
	}
	var out []string
	for _, l := range ReasoningEffortLadder {
		if rules.Lookup(key, ep, "reasoning_effort", l).Kind == StatusSupported {
			out = append(out, l)
		}
	}
	return out
}

// safeHasRules is hasRules; a panic in it counts as the rules part failing
// (RulesFailed), and the request is handled from the Row.
func safeHasRules(res *RulesResult, rules *Ruleset, key RowKey, ep Endpoint) (ok bool) {
	defer func() {
		if r := recover(); r != nil {
			res.Rules, res.RulesPanicked, ok = RulesFailed, true, false
		}
	}()
	return hasRulesFn(rules, key, ep)
}

// hasRulesFn and rulesLevelsFn are hasRules and rulesLevels; a test replaces
// them to make those parts panic.
var (
	hasRulesFn    = (*Ruleset).hasRules
	rulesLevelsFn = rulesLevels
)

// safeRulesLevels is rulesLevels; a panic in it counts as the rules part
// failing (RulesFailed) and leaves the Row's levels.
func safeRulesLevels(res *RulesResult, rules *Ruleset, key RowKey, ep Endpoint, body []byte) (levels []string) {
	defer func() {
		if r := recover(); r != nil {
			res.Rules, res.RulesPanicked, levels = RulesFailed, true, nil
		}
	}()
	return rulesLevelsFn(rules, key, ep, body)
}
