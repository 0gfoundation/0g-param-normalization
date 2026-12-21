package paramnorm

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"slices"
	"sort"
	"strings"
)

// Apply executes one row's plan on a request body: it removes the values the
// row's rules drop (D7) and writes the translations they ask for (D9), and
// reports each change so the caller can tell its client (D15). Plan decides;
// Apply only carries out explicit verdicts, so the router and the broker
// (D16: the broker rewrites for its own rows) change bodies the same way.
//
// What Apply leaves as sent:
//   - values no rule covers (Status unknown): the caller forwards them as
//     before rules existed (except a level an off overrides,
//     Decision.OffWins, which is removed whatever its Status);
//   - Avoid decisions: the row cannot serve the value, which is routing's
//     business (a request pinned to the row keeps today's behaviour);
//   - RowPlan.TruncateTo: the output cap (D10) is not applied here yet;
//   - a translation whose result is not certain, reported in Skipped (see
//     ApplyResult.Skipped);
//   - the whole body, when the plan holds any value Plan could not read
//     (class ?): no drop and no rewrite is made (the rewrites are listed in
//     Skipped).
//
// rp must be the plan Plan returned for this body on ep (the RowPlan of the
// row the request goes to; not one decoded from JSON, which loses the
// unexported part of an OffWins decision), with all its Decisions, not only
// the ones to carry out: whether an off may be written is decided from the
// other values' decisions (see ApplyResult.Skipped), so a plan cut down by
// hand loses that check. When
// nothing changes, Body is body itself. An error (ErrNotObject)
// means the body is not one JSON object; the caller sends it as it came.
func Apply(body []byte, ep Endpoint, rp RowPlan) (ApplyResult, error) {
	res := ApplyResult{Body: body}
	if rp.InvalidKey {
		return res, nil
	}
	decs, overridden := overriddenLevels(body, ep, rp.Decisions)
	var acts []Decision
	for _, d := range decs {
		if d.Status.Kind == StatusUnknown {
			continue
		}
		if d.Do == Drop || d.Do == Rewrite {
			acts = append(acts, d)
		}
	}
	if len(acts) == 0 {
		return res, nil
	}
	// A value Plan could not read (class ?: a case variant such as
	// Temperature, a value of the wrong JSON type) means the upstream may
	// read the body differently from Plan: a relay that matches field names
	// without case can pick the variant over the field a rule names. Any
	// drop or rewrite would then be reported while the upstream still sees
	// the value, so the body is left exactly as it came. Plan avoids the row
	// for such a value; only a request sent to it regardless gets here.
	for _, d := range decs {
		if d.Class == ClassUnknown {
			for _, a := range acts {
				if a.Do == Rewrite {
					res.Skipped = append(res.Skipped, a)
				}
			}
			return res, nil
		}
	}
	doc, err := parseDoc(body)
	if err != nil {
		return res, err
	}
	// The thinking object's dropped members, then its budget, then the rest:
	// a switch takes the object away, and only once nothing else is in it.
	sort.SliceStable(acts, func(i, j int) bool { return applyOrder(acts[i]) < applyOrder(acts[j]) })
	// First, so that the off finds its field free.
	for _, d := range removeLevels(ep, doc, overridden) {
		res.Changes = append(res.Changes, Change{Step: StepRules, Param: d.Param, Action: ActionDropped, From: d.Class})
	}
	for _, d := range acts {
		switch d.Do {
		case Drop:
			if doc.drop(ep, d, decs) {
				res.Changes = append(res.Changes, Change{Step: StepRules, Param: d.Param, Action: ActionDropped, From: d.Class})
			}
		case Rewrite:
			if d.Translation == TranslationLevelPrefix+d.Class {
				continue // a level to itself: nothing to change or report
			}
			if to, ok := doc.translate(ep, d, decs); ok {
				res.Changes = append(res.Changes, Change{Step: StepRules, Param: d.Param, Action: ActionTranslated, From: d.Class, To: to})
			} else {
				res.Skipped = append(res.Skipped, d)
			}
		}
	}
	for _, p := range doc.alsoDropped {
		res.Changes = append(res.Changes, Change{Step: StepRules, Param: p, Action: ActionDropped, From: ClassPresent})
		// A value a translation removed was not sent as it came, whatever
		// its own decision said.
		kept := res.Skipped[:0]
		for _, d := range res.Skipped {
			if d.Param != p {
				kept = append(kept, d)
			}
		}
		res.Skipped = kept
	}
	if len(res.Changes) == 0 {
		return res, nil
	}
	out, err := doc.marshal()
	if err != nil {
		return ApplyResult{Body: body}, err
	}
	res.Body = out
	return res, nil
}

// overriddenLevels resolves the levels an off in the request overrides
// (Decision.OffWins). Where the off can be written once they are gone, it
// returns the decisions without them, and them apart, to remove. Where it
// cannot, or the body is to be left as it came (a value of class ?), it
// returns every decision with the levels' own ones, by the row's rules.
func overriddenLevels(body []byte, ep Endpoint, all []Decision) (decs, levels []Decision) {
	var rest, ruled []Decision
	unknown := false
	for _, d := range all {
		unknown = unknown || d.Class == ClassUnknown
		if !d.OffWins {
			rest, ruled = append(rest, d), append(ruled, d)
			continue
		}
		levels = append(levels, d)
		if d.ruled != nil {
			ruled = append(ruled, *d.ruled)
		}
	}
	if len(levels) == 0 {
		return all, nil
	}
	if unknown {
		return ruled, nil
	}
	if !offWritable(body, ep, rest, levels) {
		return ruled, nil // Plan checked: a plan of another body
	}
	return rest, levels
}

// offWritable reports whether Apply can write one of the request's offs as the
// row's own once levels are removed. rest are the other decisions.
func offWritable(body []byte, ep Endpoint, rest, levels []Decision) bool {
	doc, err := parseDoc(body)
	if err != nil {
		return false
	}
	removeLevels(ep, doc, levels)
	for _, d := range rest { // as Apply does: they leave the object an off may be written in
		if applyOrder(d) == dropsFirst {
			doc.drop(ep, d, rest)
		}
	}
	for _, d := range rest {
		if d.Do == Rewrite && offClass(d.Class) && (thinkingLevels[d.Param] || thinkingSwitches[d.Param]) {
			if _, ok := doc.translate(ep, d, rest); ok {
				return true
			}
		}
	}
	return false
}

// drop removes the value d (Do Drop) names and reports whether it did. all are
// the plan's decisions: a value another decision keeps stays.
func (doc *jsonDoc) drop(ep Endpoint, d Decision, all []Decision) bool {
	if keepsForwardedValue(ep, d, all, doc) || unknownSpelling(d.Param, all) {
		return false
	}
	removed := false
	for _, f := range BodyFields(ep, d.Param) {
		removed = doc.del(f) || removed
	}
	return removed
}

// removeLevels deletes levels from doc and returns those that were there.
func removeLevels(ep Endpoint, doc *jsonDoc, levels []Decision) []Decision {
	var gone []Decision
	for _, d := range levels {
		removed := false
		for _, f := range BodyFields(ep, d.Param) {
			removed = doc.del(f) || removed
		}
		if removed {
			gone = append(gone, d)
		}
	}
	return gone
}

// ApplyResult is what Apply did to a body.
type ApplyResult struct {
	// Body is the body to send: body itself when nothing changed.
	Body []byte
	// Changes are the drops (ActionDropped) and rewrites (ActionTranslated)
	// made, Step StepRules: the levels an off overrides first, the rest in
	// the plan's order, except that dropped thinking.* members come first and
	// a budget written as thinking_budget next, then any value a
	// translation removed with it (thinking.budget_tokens when thinking
	// enabled becomes adaptive). From is the value's class ("present" for a
	// member a translation removed with it); To, for a
	// rewrite, is what it became: a level ("high"), a switch written off
	// or on ("enable_thinking:off", "enable_thinking:on"), a mode
	// ("adaptive"), or the value's other name
	// ("thinking_budget", "stop"). Report them to the
	// client (D15).
	Changes []Change
	// Skipped are Rewrite decisions not applied, their values sent as they
	// came: every one when the plan holds a value of class ? (the body is
	// then not touched at all, drops included); otherwise a translation
	// Apply does not carry out (only levels, a thinking
	// switch written as another off, thinking asked for written as
	// enable_thinking true, thinking enabled as adaptive,
	// thinking.budget_tokens as thinking_budget, and stop_sequences as stop
	// are),
	// a target the request already sends with another value, an off the
	// request contradicts elsewhere (as Plan classified the request's other
	// values: a level that is not off (only where Plan did not mark it
	// OffWins), a switch that is not off, thinking.type enabled,
	// adaptive or between_tools, or a value Plan cannot read on a thinking
	// field or its container; a budget does not count), an on the request
	// contradicts the same way (another value off, or one Plan cannot
	// read), thinking enabled sent with other members in the thinking
	// object (a display mode, a budget not written as thinking_budget), a
	// budget whose switch is left so, or beside an off or a thinking.type the
	// row does not take, or that is outside the
	// row's limits, or sent where the plan avoids the row for its output cap
	// (no room above the budget, or a cap sent outside the row's limits; its
	// switch is left too), a level to be written as another
	// level sent in
	// more than one spelling (reasoning_effort, reasoning.effort,
	// chat_template_kwargs.reasoning_effort, output_config.effort), or a
	// target container sent as something other than an object. Callers log
	// them; they are not errors. (thinking.type between_tools is normally
	// not here: Plan avoids a row that would translate it. A Rewrite for it
	// built by hand would be listed here and sent as it came.)
	Skipped []Decision
}

// Changed reports whether Apply changed the body.
func (r ApplyResult) Changed() bool { return len(r.Changes) > 0 }

// unknownSpelling reports whether the plan also holds a value of class ? for
// param (a case variant, a value of the wrong type): dropping the exact field
// would leave that spelling in the body while reporting the value gone. The
// row is avoided for it anyway; a request sent to it regardless keeps both.
func unknownSpelling(param string, all []Decision) bool {
	for _, o := range all {
		if o.Param == param && o.Class == ClassUnknown {
			return true
		}
	}
	return false
}

// keepsForwardedValue reports whether dropping d's field would also remove a
// value that is forwarded: on messages, tool_choice carries
// parallel_tool_calls as disable_parallel_tool_use (BodyFields), so a dropped
// tool_choice ("auto" the row ignores) stays while that value is not dropped
// itself. Not dropped, it is not reported either.
func keepsForwardedValue(ep Endpoint, d Decision, all []Decision, doc *jsonDoc) bool {
	if ep != EndpointMessages || d.Param != "tool_choice" || !doc.has("tool_choice.disable_parallel_tool_use") {
		return false
	}
	for _, o := range all {
		if o.Param == "parallel_tool_calls" && o.Do == Drop && o.Status.Kind != StatusUnknown {
			return false
		}
	}
	return true
}

// offClass reports whether a value class turns thinking off. between_tools
// (off except between tool calls) is not: written as plain off it would lose
// the thinking between tool calls the caller asked for.
func offClass(class string) bool {
	switch class {
	case "none", "false", "disabled":
		return true
	}
	return false
}

// translate applies d's translation and returns what the value became. It
// applies only translations whose result is certain: a level to another
// level, thinking off written as another switch (D9: off only ever becomes
// another off), thinking asked for written as enable_thinking true (on only
// ever becomes another on), thinking enabled as adaptive on messages, a
// budget under the row's own name, and stop_sequences as stop on chat.
// Anything else is left as sent (false). A target the request already sends
// is not overwritten: if it already says the same, the source is just
// removed; if it says something else, nothing changes (the caller's
// conflicting values stay theirs to resolve).
func (doc *jsonDoc) translate(ep Endpoint, d Decision, all []Decision) (string, bool) {
	fields := BodyFields(ep, d.Param)
	if len(fields) != 1 || !doc.has(fields[0]) {
		return "", false
	}
	src := fields[0]
	t := d.Translation
	if strings.HasPrefix(t, TranslationLevelPrefix) {
		if doc.otherEffortSent(src) {
			return "", false // another level spelling sent: changing one would leave them disagreeing
		}
		level := strings.TrimPrefix(t, TranslationLevelPrefix)
		raw, _ := json.Marshal(level)
		if !doc.set(src, raw) {
			return "", false
		}
		return level, true
	}
	if strings.HasPrefix(t, TranslationThinkingModePrefix) {
		return doc.translateThinkingMode(ep, d, strings.TrimPrefix(t, TranslationThinkingModePrefix))
	}
	if respellsBudget(d) {
		return doc.translateBudget(src, d, all)
	}
	if d.Param == "stop_sequences" && t == "stop" {
		return t, ep == EndpointChat && doc.stopSequencesAsStop(src)
	}
	if !offClass(d.Class) {
		return doc.translateThinkingOn(src, d, all)
	}
	if asksForThinking(d, all) {
		return "", false
	}
	var target string
	var off json.RawMessage
	switch t {
	case "thinking":
		target, off = "thinking", json.RawMessage(`{"type":"disabled"}`)
	case "enable_thinking":
		target, off = "enable_thinking", json.RawMessage(`false`)
	case "reasoning_effort":
		target, off = "reasoning_effort", json.RawMessage(`"none"`)
	case "chat_template_kwargs":
		target, off = "chat_template_kwargs.enable_thinking", json.RawMessage(`false`)
	default:
		return "", false
	}
	to := t + ":off"
	if target == src || strings.HasPrefix(src, target+".") {
		// Defensive: no catalog translation of an off class targets its own
		// field or container today (thinking.type's "thinking" is only for
		// between_tools, which offClass excludes). Were one added, the value
		// is written off in place and the object's other members go with it,
		// reported dropped.
		doc.reportOtherMembers(target, src)
		if !doc.set(target, off) {
			return "", false
		}
		return to, true
	}
	if doc.has(target) {
		if !doc.isOff(target) {
			return "", false // conflicting values: left as sent
		}
		doc.removeSource(src)
		return to, true
	}
	// The target first: the source goes only once off is written (a container
	// sent as something other than an object cannot take the member).
	if !doc.set(target, off) {
		return "", false
	}
	doc.removeSource(src)
	return to, true
}

const dropsFirst = 0

// applyOrder is when Apply carries d out (see there).
func applyOrder(d Decision) int {
	switch {
	case d.Do == Drop && strings.HasPrefix(d.Param, "thinking."):
		return dropsFirst
	case respellsBudget(d):
		return 1
	}
	return 2
}

// respellsBudget reports whether d writes Anthropic's thinking budget as
// Aliyun's (thinking.budget_tokens as thinking_budget): the same number under
// the row's own name.
func respellsBudget(d Decision) bool {
	return d.Do == Rewrite && d.Param == "thinking.budget_tokens" && d.Translation == "thinking_budget"
}

// translateBudget moves thinking.budget_tokens to thinking_budget. It goes
// with the switch beside it or not at all: where the row cannot take the
// thinking.type sent, or needs it written as enable_thinking and that cannot
// be done (see translateThinkingOn), both stay as they came. Also left as sent: a request
// that turns thinking off or holds a thinking value Plan could not read, and
// a thinking_budget sent with another value.
//
// Only the rules' output cap is seen here: a lower Row.MaxCompletionTokens
// (NormalizeWithRules) is not, so settle that before a broker rule asks for
// this translation.
//
// Rules should ask for it on chat only (nothing checks it): on /v1/messages an upstream that takes
// thinking.type enabled wants budget_tokens beside it.
func (doc *jsonDoc) translateBudget(src string, d Decision, all []Decision) (string, bool) {
	const target = "thinking_budget"
	if asksForNoThinking(d, all) {
		return "", false
	}
	for _, o := range all {
		if o.Do == Avoid && (o.Param == src || slices.Contains(outputCapParams, o.Param)) {
			// outside the row's limits (upstream may refuse it under its own
			// name), or the row's output cap does not fit the request: Plan
			// names the budget or the cap sent, and upstream may refuse a
			// budget with no room below the cap
			return "", false
		}
		if o.Param != "thinking.type" || o.Do == Forward {
			continue
		}
		if o.Do != Rewrite || !doc.canTurnOn("thinking.type", o, all, src) {
			return "", false
		}
	}
	if !doc.rename(src, target) {
		return "", false
	}
	if !doc.hasOtherMembers("thinking") {
		doc.del("thinking") // nothing but null members left
	}
	return target, true
}

// rename moves the value at src to target as it is. False, with nothing
// changed, when the request sends target with another value (the caller's
// conflict stays theirs) or target cannot be written.
func (doc *jsonDoc) rename(src, target string) bool {
	v, _ := doc.get(src)
	if doc.has(target) {
		if t, _ := doc.get(target); !bytes.Equal(bytes.TrimSpace(t), bytes.TrimSpace(v)) {
			return false
		}
	} else if !doc.set(target, v) {
		return false
	}
	doc.del(src)
	return true
}

// stopSequencesAsStop moves stop_sequences to stop, chat's name for the same
// list. A stop that asks for nothing (null, []) gives way to it. Left as sent:
// a value that is not a string or a list of strings, or holds a blank one (an
// upstream that ignored it as stop_sequences may refuse the request over it as
// stop: Anthropic takes no blank stop), and one sent
// beside a stop that is not the same bytes (that stop holds); under
// require_parameters Plan avoids the row for both.
//
// Rules should ask for it only where they call stop supported (nothing checks
// it): the value then goes by the row's stop.
func (doc *jsonDoc) stopSequencesAsStop(src string) bool {
	v, _ := doc.get(src)
	var one string
	list := []*string{&one}
	if json.Unmarshal(v, &one) != nil && json.Unmarshal(v, &list) != nil {
		return false
	}
	if slices.ContainsFunc(list, func(s *string) bool { return s == nil || strings.TrimSpace(*s) == "" }) {
		return false
	}
	if t, ok := doc.get("stop"); ok && noOp("stop", t) {
		doc.del("stop")
	}
	return doc.rename(src, "stop")
}

// canMoveStopSequences reports whether Apply would move body's stop_sequences to stop.
func canMoveStopSequences(body []byte) bool {
	doc, err := parseDoc(body)
	return err == nil && doc.stopSequencesAsStop("stop_sequences")
}

// translateThinkingOn writes a value that asks for thinking as the row's own
// on switch (on stays on, as off stays off): a level on a row whose upstream
// has only on / off, or thinking enabled on a row that reads enable_thinking.
// Only enable_thinking is written; an on translated to another switch is left
// as sent. Also left as sent: a class that is not a plain on (adaptive,
// between_tools); a request that also turns thinking off or sends a thinking
// value Plan could not read; enable_thinking sent as anything but true; and a
// thinking object that carries anything besides its type (a display mode, a
// budget the row's rules do not write as thinking_budget: see
// translateBudget): removing the object would take those with it, and Plan
// judged them as sent, so the object goes as it came and the row's rules for
// its members stand.
func (doc *jsonDoc) translateThinkingOn(src string, d Decision, all []Decision) (string, bool) {
	if !doc.canTurnOn(src, d, all) {
		return "", false
	}
	const target = "enable_thinking"
	if doc.has(target) {
		doc.removeSource(src)
		return target + ":on", true
	}
	if !doc.set(target, json.RawMessage(`true`)) {
		return "", false
	}
	doc.removeSource(src)
	return target + ":on", true
}

// canTurnOn reports whether translateThinkingOn can write d, the value at src.
// moved are members of the thinking object that leave it first.
func (doc *jsonDoc) canTurnOn(src string, d Decision, all []Decision, moved ...string) bool {
	if d.Translation != "enable_thinking" || !onClass(d) || asksForNoThinking(d, all) {
		return false
	}
	if strings.HasPrefix(src, "thinking.") && doc.hasOtherMembers("thinking", append(moved, src)...) {
		return false
	}
	if doc.has("enable_thinking") {
		v, _ := doc.get("enable_thinking")
		return string(bytes.TrimSpace(v)) == "true" // else conflicting or unreadable: left as sent
	}
	return true
}

// onClass reports whether d asks for thinking with a class whose meaning is
// plainly on: a level other than none, a switch true, thinking enabled.
// adaptive and between_tools are modes of their own and are not written as a
// bare on.
func onClass(d Decision) bool {
	if d.Class == ClassUnknown || offClass(d.Class) {
		return false
	}
	switch {
	case thinkingLevels[d.Param]:
		return true
	case d.Param == "thinking.type":
		return d.Class == "enabled"
	case thinkingSwitches[d.Param]:
		return d.Class == "true"
	}
	return false
}

// asksForNoThinking is asksForThinking's mirror: whether the request, as Plan
// read it, has a value other than d that turns thinking off, or one Plan
// cannot read.
func asksForNoThinking(d Decision, all []Decision) bool {
	for _, o := range all {
		if o.Param == d.Param && o.Class == d.Class {
			continue
		}
		switch {
		case thinkingLevels[o.Param] || thinkingSwitches[o.Param]:
			if o.Class == ClassUnknown || offClass(o.Class) {
				return true
			}
		case thinkingContainers[o.Param]:
			if o.Class == ClassUnknown {
				return true
			}
		}
	}
	return false
}

// translateThinkingMode rewrites thinking.type enabled to adaptive, on
// messages only (Anthropic's modes; chat rows that read thinking.type know
// enabled / disabled). adaptive takes no budget, so a budget_tokens goes with
// the switch, reported as dropped (Plan does not judge it then: on messages
// its decision is Forward, "removed with thinking.type adaptive").
func (doc *jsonDoc) translateThinkingMode(ep Endpoint, d Decision, mode string) (string, bool) {
	if ep != EndpointMessages || d.Param != "thinking.type" || d.Class != "enabled" || mode != "adaptive" {
		return "", false
	}
	if !doc.set("thinking.type", json.RawMessage(`"adaptive"`)) {
		return "", false
	}
	if doc.del("thinking.budget_tokens") {
		doc.alsoDropped = append(doc.alsoDropped, "thinking.budget_tokens")
	}
	return "adaptive", true
}

// thinkingLevels and thinkingSwitches are the params that set thinking
// (Plan's names); thinkingContainers hold them. A budget is not here: it
// sizes thinking rather than turning it on (thinking {"type":"disabled",
// "budget_tokens":...} is off).
var (
	thinkingLevels     = map[string]bool{"reasoning_effort": true, "reasoning.effort": true, "output_config.effort": true, "chat_template_kwargs.reasoning_effort": true}
	thinkingSwitches   = map[string]bool{"enable_thinking": true, "chat_template_kwargs.enable_thinking": true, "chat_template_kwargs.thinking": true, "thinking.type": true}
	thinkingContainers = map[string]bool{"thinking": true, "reasoning": true, "output_config": true, "chat_template_kwargs": true}
)

// asksForThinking reports whether the request, as Plan read it, has a value
// other than d that may ask for thinking: a level or switch that is not off
// (thinking enabled, adaptive, between_tools, a level, a switch on), or one
// Plan cannot read (class ?: a case variant of the field or of its
// container, a string "true", a number, an unknown mode), which an upstream
// matching keys case-insensitively or reading any non-empty string as true
// may take as on. Reading Plan's classes rather than the body keeps Apply's
// view of the request the same as Plan's, whatever the JSON spelling.
func asksForThinking(d Decision, all []Decision) bool {
	for _, o := range all {
		if o.Param == d.Param && o.Class == d.Class {
			continue
		}
		switch {
		case thinkingLevels[o.Param] || thinkingSwitches[o.Param]:
			if o.Class == ClassUnknown || !offClass(o.Class) {
				return true
			}
		case thinkingContainers[o.Param]:
			if o.Class == ClassUnknown {
				return true
			}
		}
	}
	return false
}

// str returns the string at path, decoded (so "\u0065nabled" reads as Plan
// classifies it: "enabled"); false when absent or not a string.
func (d *jsonDoc) str(path string) (string, bool) {
	v, ok := d.get(path)
	if !ok {
		return "", false
	}
	var s string
	if json.Unmarshal(v, &s) != nil {
		return "", false
	}
	return s, true
}

// effortFields are the spellings of a thinking level.
var effortFields = []string{"reasoning_effort", "reasoning.effort", "chat_template_kwargs.reasoning_effort", "output_config.effort"}

// otherEffortSent reports whether src is a level spelling and the body sends
// another one too.
func (doc *jsonDoc) otherEffortSent(src string) bool {
	isEffort := false
	for _, f := range effortFields {
		if f == src {
			isEffort = true
		}
	}
	if !isEffort {
		return false
	}
	for _, f := range effortFields {
		if f != src && doc.has(f) {
			return true
		}
	}
	return false
}

// removeSource removes a translated value. A thinking.* source takes the
// whole thinking object: Apply would otherwise leave a typeless
// {"display":...} or {"budget_tokens":...} it made itself, which Anthropic
// refuses (a budget the caller sends without a type is theirs and is left
// alone). The other members it takes are reported dropped.
func (doc *jsonDoc) removeSource(src string) {
	if strings.HasPrefix(src, "thinking.") {
		doc.reportOtherMembers("thinking", src)
		doc.del("thinking")
		return
	}
	doc.del(src)
}

// hasOtherMembers reports whether container holds a member besides those
// named that is not null.
func (doc *jsonDoc) hasOtherMembers(container string, named ...string) bool {
	for k, v := range doc.open(container, false) {
		if !slices.Contains(named, container+"."+k) && string(bytes.TrimSpace(v)) != "null" {
			return true
		}
	}
	return false
}

// reportOtherMembers records, as dropped with a translation, the members of
// container other than src, sorted.
func (doc *jsonDoc) reportOtherMembers(container, src string) {
	m := doc.open(container, false)
	if m == nil {
		return
	}
	var others []string
	for k, v := range m {
		if container+"."+k != src && string(bytes.TrimSpace(v)) != "null" {
			others = append(others, container+"."+k)
		}
	}
	sort.Strings(others)
	doc.alsoDropped = append(doc.alsoDropped, others...)
}

// jsonDoc is a request body as top-level fields, with container objects
// opened on demand (one level: "head.member"). Values are kept as raw JSON,
// so what Apply does not touch is sent as it came.
type jsonDoc struct {
	top    map[string]json.RawMessage
	sub    map[string]map[string]json.RawMessage // opened containers
	dirty  map[string]bool                       // opened containers changed: re-encoded on marshal
	keys   []string                              // top-level order: as received, then fields added
	listed map[string]bool                       // keys already in keys
	// alsoDropped are fields a translation removed along with it.
	alsoDropped []string
}

// list records a top-level key's place once: a key deleted and set again
// keeps its first place, so it is never written twice.
func (d *jsonDoc) list(k string) {
	if !d.listed[k] {
		d.listed[k] = true
		d.keys = append(d.keys, k)
	}
}

func parseDoc(body []byte) (*jsonDoc, error) {
	dec := json.NewDecoder(bytes.NewReader(body))
	tok, err := dec.Token()
	if err != nil || tok != json.Delim('{') {
		return nil, ErrNotObject
	}
	doc := &jsonDoc{top: map[string]json.RawMessage{}, sub: map[string]map[string]json.RawMessage{}, dirty: map[string]bool{}, listed: map[string]bool{}}
	for dec.More() {
		kt, err := dec.Token()
		if err != nil {
			return nil, fmt.Errorf("%w: %v", ErrNotObject, err)
		}
		k, _ := kt.(string)
		var v json.RawMessage
		if err := dec.Decode(&v); err != nil {
			return nil, fmt.Errorf("%w: %v", ErrNotObject, err)
		}
		doc.list(k)
		doc.top[k] = v
	}
	if tok, err := dec.Token(); err != nil || tok != json.Delim('}') {
		return nil, ErrNotObject
	}
	if _, err := dec.Token(); err != io.EOF {
		return nil, ErrNotObject // trailing data after the object
	}
	return doc, nil
}

func splitPath(path string) (string, string) {
	if i := strings.IndexByte(path, '.'); i >= 0 {
		return path[:i], path[i+1:]
	}
	return path, ""
}

// open returns a container's members, or nil when it is absent or not an object.
func (d *jsonDoc) open(name string, create bool) map[string]json.RawMessage {
	if m, ok := d.sub[name]; ok {
		return m
	}
	raw, ok := d.top[name]
	var m map[string]json.RawMessage
	if ok {
		if json.Unmarshal(raw, &m) != nil || m == nil {
			return nil
		}
	} else if create {
		m = map[string]json.RawMessage{}
		d.list(name)
		d.dirty[name] = true
	} else {
		return nil
	}
	d.sub[name] = m
	return m
}

func (d *jsonDoc) get(path string) (json.RawMessage, bool) {
	head, member := splitPath(path)
	if member == "" {
		if m, opened := d.sub[head]; opened {
			// An opened container is read as it now is, not as it came.
			if _, sent := d.top[head]; !sent && len(m) == 0 {
				return nil, false
			}
			raw, err := encodeNoEscape(m)
			return raw, err == nil
		}
		v, ok := d.top[head]
		return v, ok
	}
	m := d.open(head, false)
	if m == nil {
		return nil, false
	}
	v, ok := m[member]
	return v, ok
}

func (d *jsonDoc) has(path string) bool {
	v, ok := d.get(path)
	return ok && string(bytes.TrimSpace(v)) != "null"
}

// set writes path and reports whether it could: a member cannot be written
// into a container sent as something other than an object (null counts as
// not sent and becomes one).
func (d *jsonDoc) set(path string, v json.RawMessage) bool {
	head, member := splitPath(path)
	if member == "" {
		d.list(head)
		delete(d.sub, head)
		delete(d.dirty, head)
		d.top[head] = v
		return true
	}
	if raw, ok := d.top[head]; ok && string(bytes.TrimSpace(raw)) == "null" {
		delete(d.top, head)
	}
	m := d.open(head, true)
	if m == nil {
		return false
	}
	m[member] = v
	d.dirty[head] = true
	return true
}

func (d *jsonDoc) del(path string) bool {
	head, member := splitPath(path)
	if member == "" {
		_, inTop := d.top[head]
		_, opened := d.sub[head]
		delete(d.top, head)
		delete(d.sub, head)
		return inTop || opened
	}
	m := d.open(head, false)
	if m == nil {
		return false
	}
	_, ok := m[member]
	delete(m, member)
	if ok {
		d.dirty[head] = true
	}
	if ok && len(m) == 0 {
		// A container left empty carries nothing, and some are invalid
		// empty (thinking {}): it goes too.
		delete(d.top, head)
		delete(d.sub, head)
	}
	return ok
}

// isOff reports whether a thinking switch or level already says off.
func (d *jsonDoc) isOff(path string) bool {
	v, _ := d.get(path)
	s := string(bytes.TrimSpace(v))
	switch path {
	case "thinking":
		// exact key, decoded value (a struct decode would also take "TYPE",
		// which an upstream reading exact keys does not see)
		t, ok := d.str("thinking.type")
		return ok && t == "disabled"
	case "reasoning_effort", "reasoning.effort", "output_config.effort", "chat_template_kwargs.reasoning_effort":
		l, ok := d.str(path)
		return ok && l == "none"
	}
	return s == "false"
}

func (d *jsonDoc) marshal() ([]byte, error) {
	var buf bytes.Buffer
	buf.WriteByte('{')
	first := true
	for _, k := range d.keys {
		v, ok := d.top[k]
		if m, opened := d.sub[k]; opened && d.dirty[k] {
			if len(m) == 0 && !ok {
				continue // a container Apply created and left empty
			}
			raw, err := encodeNoEscape(m)
			if err != nil {
				return nil, err
			}
			v, ok = raw, true
		}
		if !ok {
			continue
		}
		if !first {
			buf.WriteByte(',')
		}
		first = false
		kb, _ := encodeNoEscape(k)
		buf.Write(kb)
		buf.WriteByte(':')
		buf.Write(v)
	}
	buf.WriteByte('}')
	return buf.Bytes(), nil
}

// encodeNoEscape marshals without escaping <, > and & (json.Marshal does),
// so text Apply does not touch keeps its bytes.
func encodeNoEscape(v any) ([]byte, error) {
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(v); err != nil {
		return nil, err
	}
	return bytes.TrimRight(buf.Bytes(), "\n"), nil
}
