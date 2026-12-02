package paramnorm

import (
	"bytes"
	"encoding/json"
	"errors"
	"io"
	"math"
	"sort"
	"strings"
	"sync"
	"unicode"
)

// Value is one parameter value a request carries, in the catalog's terms: the
// parameter's name (dotted for a container member) and its value class. The
// name is not always where the body carries it: see BodyFields (a
// ClassUnknown value read from a case variant, such as Temperature, sits
// under that spelling).
// Number holds the value when it is a whole number (HasNumber); Plan reads it
// for the output cap and thinking budgets only.
type Value struct {
	Param     string
	Class     string
	Number    int64
	HasNumber bool
}

// BodyFields returns the body fields, as dotted paths from the top level,
// that a request on endpoint ep sends parameter param in, for a value of a
// known class (a ClassUnknown value is always avoided, and a case variant
// sits under its own spelling). Almost always that is the parameter's own
// name; on /v1/messages, parallel_tool_calls is also read from Anthropic's
// tool_choice.disable_parallel_tool_use (true there is parallel_tool_calls
// false), and both spellings fold into one Value.
//
// Fields can overlap: on /v1/messages, tool_choice holds
// disable_parallel_tool_use, the parallel_tool_calls value. A caller acting
// on a decision must not remove a field that holds another value it
// forwards: the more specific decision wins. Dropping tool_choice "auto" that
// the row ignores (no different from not sending it) while
// parallel_tool_calls is forwarded keeps the tool_choice object; Plan avoids
// a row that refuses "auto" in that case, since the kept object would carry
// it. A Drop kept this way removed nothing: do not notify it as dropped.
// Dropping parallel_tool_calls removes the member
// tool_choice.disable_parallel_tool_use (and a top-level parallel_tool_calls),
// not the whole tool_choice.
func BodyFields(ep Endpoint, param string) []string {
	if ep == EndpointMessages && param == "parallel_tool_calls" {
		return []string{"parallel_tool_calls", "tool_choice.disable_parallel_tool_use"}
	}
	return []string{param}
}

// ClassUnknown is the class of a value the catalog has no class for (a tool
// type, a tool_choice form or a level it does not know): rules never answer
// it, so callers treat it as refused.
const ClassUnknown = "?"

// Classification is what a request body carries.
type Classification struct {
	// Values are the parameter values sent, one per (parameter, class), in a
	// stable order. Values that change nothing are left out: null, an empty
	// list for a list parameter or a presence-judged one (a scalar
	// class-valued parameter, a cap or a budget sent as [] is ?), an empty
	// logit_bias (a map of overrides; an empty options object
	// such as web_search_options {} turns its feature on and is judged),
	// logprobs false, top_logprobs 0, n 1, parallel_tool_calls true, a switch
	// already in its default state (enable_search / reasoning_split /
	// preserve_thinking false, clear_thinking true), truncation "disabled",
	// verbosity "medium", a plain-text output format, and service_tier
	// "default" or "auto".
	Values []Value
	// Unknown are the body fields the catalog does not know. Phase 1 records
	// them; an enforcing caller refuses the request (design section 3). A
	// container sent as something other than an object, a non-null case
	// variant of a judged field, a cap or thinking budget that is no count, and
	// a switch or count sent as another JSON type are Values of ClassUnknown
	// instead: refused on every row.
	Unknown []string
}

// ErrNotObject is returned for a body that is not a JSON object.
var ErrNotObject = errors.New("paramnorm: request body is not a JSON object")

// ErrEndpoint is returned for an endpoint other than chat, messages or
// responses: every lookup would answer unknown, which forwards drop-class
// values and fits any cap, so a caller's slip must not read as "no rules".
var ErrEndpoint = errors.New("paramnorm: endpoint must be chat, messages or responses")

// Classify returns the parameter values a request body carries on endpoint
// ep. Spellings follow the endpoint: on /v1/messages an Anthropic client tool
// (no type, or "custom") is a function tool and tool_choice "any" is
// "required"; on chat and /v1/responses "custom" is OpenAI's freeform tool.
// Output-cap spellings and tool / tool_choice forms are checked against the
// endpoint (another endpoint's is ?), except provider-run tools, which are
// "hosted" by type name on every endpoint; other parameters are classified by name
// on every endpoint, so rules state endpoint-specific parameters on entries
// naming their endpoints (see the README).
func Classify(body []byte, ep Endpoint) (Classification, error) {
	if !validEndpoint(ep) {
		return Classification{}, ErrEndpoint
	}
	var top map[string]json.RawMessage
	dec := json.NewDecoder(bytes.NewReader(body))
	dec.UseNumber()
	if err := dec.Decode(&top); err != nil || top == nil {
		return Classification{}, ErrNotObject
	}
	if _, err := dec.Token(); err != io.EOF {
		return Classification{}, ErrNotObject // data after the object
	}
	c := &classifier{ep: ep, seen: map[[2]string]bool{}}
	for key, raw := range top {
		cat, known := CategoryOf(key)
		if strings.Contains(key, ".") {
			known = false // a dotted name is a container member, never a top-level field
		}
		switch {
		case !known:
			// A case variant of a catalog field (Response_Format, N): a
			// case-insensitive decoder upstream (new-api is Go) may take it for
			// the field, so the field is sent with a value nobody can judge. A
			// null variant asks for nothing: a Go decoder leaves the field as
			// it was, a Python one never reads it.
			if name, ok := foldCatalog(key); ok {
				if !isNull(raw) {
					c.add(Value{Param: name, Class: ClassUnknown})
				}
				continue
			}
			if isNull(raw) || foldUnjudged(key) {
				continue // null counts as not sent; a case variant of a passthrough or structural field is never judged
			}
			c.unknown = append(c.unknown, key)
		case cat == CategoryStructural || cat == CategoryPassthrough:
		case cat == CategoryContainer:
			c.container(key, raw)
		default:
			c.field(key, raw)
		}
	}
	sort.Slice(c.values, func(i, j int) bool {
		if c.values[i].Param != c.values[j].Param {
			return c.values[i].Param < c.values[j].Param
		}
		return c.values[i].Class < c.values[j].Class
	})
	sort.Strings(c.unknown)
	return Classification{Values: c.values, Unknown: c.unknown}, nil
}

type classifier struct {
	ep      Endpoint
	values  []Value
	unknown []string
	seen    map[[2]string]bool
}

func (c *classifier) add(v Value) {
	if v.Class == ClassUnknown {
		v.Number, v.HasNumber = 0, false // one unknown value per parameter, whichever was read first
	}
	k := [2]string{v.Param, v.Class}
	if c.seen[k] {
		return
	}
	c.seen[k] = true
	c.values = append(c.values, v)
}

// foldCatalog returns the top-level catalog field key is a case variant of.
// A passthrough field's variant changes nothing anyone judges.
func foldCatalog(key string) (string, bool) {
	name, ok := foldIndex()[foldKey(key)]
	if !ok || strings.Contains(name, ".") {
		return "", false // a member name is never a top-level field
	}
	return name, true
}

// foldUnjudged reports whether key is a case variant of a passthrough or
// structural field (User, Model, Messages): never judged, in any spelling.
func foldUnjudged(key string) bool {
	return unjudgedFoldIndex()[foldKey(key)]
}

var unjudgedFoldIndex = sync.OnceValue(func() map[string]bool {
	idx := map[string]bool{}
	for name, spec := range catalog {
		if spec.category == CategoryPassthrough {
			idx[foldKey(name)] = true
		}
	}
	for name := range structural {
		idx[foldKey(name)] = true
	}
	return idx
})

// foldKey maps s to a key equal for every string strings.EqualFold matches
// with it: each rune becomes the smallest rune of its simple-folding orbit
// (so "ſtop" and "STOP" meet "stop").
func foldKey(s string) string {
	var b strings.Builder
	b.Grow(len(s))
	for _, r := range s {
		m := r
		for f := unicode.SimpleFold(r); f != r; f = unicode.SimpleFold(f) {
			if f < m {
				m = f
			}
		}
		b.WriteRune(m)
	}
	return b.String()
}

// foldIndex maps foldKey of each judged catalog name (top-level fields,
// containers, and "container.member" names) to the name, so a case variant is
// found in one lookup however many unknown keys a body has.
var foldIndex = sync.OnceValue(func() map[string]string {
	idx := map[string]string{}
	for name, spec := range catalog {
		if spec.category != CategoryPassthrough {
			idx[foldKey(name)] = name
		}
	}
	for name := range containers {
		idx[foldKey(name)] = name
	}
	return idx
})

// member returns obj[key] read by its exact name, as a Python upstream reads
// it. ambiguous is set when another member differs from key only in case and
// is not null: a Go decoder upstream may read that one instead (a null one
// leaves the field as it was).
func member(obj map[string]json.RawMessage, key string) (raw json.RawMessage, ok, ambiguous bool) {
	raw, ok = obj[key]
	for k, v := range obj {
		if k != key && strings.EqualFold(k, key) && !isNull(v) {
			ambiguous = true
		}
	}
	return raw, ok, ambiguous
}

func isNull(raw json.RawMessage) bool {
	return len(bytes.TrimSpace(raw)) == 0 || string(bytes.TrimSpace(raw)) == "null"
}

func (c *classifier) container(key string, raw json.RawMessage) {
	if isNull(raw) {
		return
	}
	var members map[string]json.RawMessage
	if err := json.Unmarshal(raw, &members); err != nil {
		// Not an object: nothing to judge member by member, so it is refused,
		// never forwarded unjudged.
		c.add(Value{Param: key, Class: ClassUnknown})
		return
	}
	for m, mraw := range members {
		name := key + "." + m
		if _, ok := catalog[name]; !ok {
			if folded, ok := foldMember(key, m); ok {
				if !isNull(mraw) { // a null variant asks for nothing
					c.add(Value{Param: folded, Class: ClassUnknown})
				}
				continue
			}
			if cat, known := CategoryOf(name); known && cat == CategoryPassthrough {
				continue
			}
			if !isNull(mraw) {
				c.unknown = append(c.unknown, name) // null counts as not sent
			}
			continue
		}
		c.field(name, mraw)
	}
}

// field classifies one catalog parameter's value.
func (c *classifier) field(name string, raw json.RawMessage) {
	if isNull(raw) {
		return
	}
	spec := catalog[name]
	switch name {
	case "tools":
		c.tools(raw)
		return
	case "tool_choice":
		c.toolChoice(raw)
		return
	case "function_call":
		c.functionCall(raw)
		return
	case "response_format", "text.format", "output_config.format":
		c.outputFormat(name, raw)
		return
	}
	// A parameter with value classes other than "present": the class is the value.
	if !(len(spec.classes) == 1 && spec.classes[0] == ClassPresent) {
		class := classOf(spec, raw)
		if name == "service_tier" && c.ep == EndpointMessages {
			// Anthropic's spelling: auto, standard_only (as default).
			var s string
			_ = json.Unmarshal(raw, &s)
			if s == "standard_only" {
				class = "default"
			}
		}
		if name == "service_tier" && (class == "default" || class == "auto") {
			// the default tier asks for nothing, and auto is what an upstream
			// does when service_tier is not sent (OpenAI and Anthropic alike)
			return
		}
		c.add(Value{Param: name, Class: class})
		return
	}
	if !numericParams[name] && noOp(name, raw) { // a cap or budget of [] is no count
		return
	}
	v := Value{Param: name, Class: ClassPresent}
	if n, ok := intValue(raw); ok {
		v.Number, v.HasNumber = n, true
	}
	if numericParams[name] && (!v.HasNumber || v.Number < 0) {
		v.Class = ClassUnknown // a cap or budget that is no count: nobody can say it fits
	}
	if t := string(bytes.TrimSpace(raw)); booleanSwitches[name] && t != "true" && t != "false" {
		// "false" as a string, 0, ...: an upstream may read any non-empty
		// string as on (enable_search "false" would run a billed search)
		v.Class = ClassUnknown
	}
	if countParams[name] && !v.HasNumber {
		v.Class = ClassUnknown // n "2": read either way upstream
	}
	if isOutputCap(name) && !capSpellings[c.ep][name] {
		// another endpoint's cap spelling: this endpoint's upstream may refuse
		// it or ignore it, so it is no cap the request can be held to
		v.Class = ClassUnknown
	}
	c.add(v)
}

// capSpellings are the output cap spellings each endpoint takes as its own.
var capSpellings = map[Endpoint]map[string]bool{
	EndpointChat:      {"max_tokens": true, "max_completion_tokens": true},
	EndpointMessages:  {"max_tokens": true},
	EndpointResponses: {"max_output_tokens": true},
}

// classOf maps a scalar value to one of the parameter's classes: booleans to
// "true" / "false", strings as sent (an upstream may not fold " None " or
// "HIGH" to a level), anything else unknown. The strings "true" and "false"
// are never the boolean classes: a template tests `enable_thinking is false`
// and Python reads any non-empty string as true, so {"enable_thinking":
// "false"} keeps thinking on there while a typed upstream refuses it.
func classOf(spec paramSpec, raw json.RawMessage) string {
	var b bool
	if json.Unmarshal(raw, &b) == nil {
		if b {
			return pick(spec, "true")
		}
		return pick(spec, "false")
	}
	var s string
	if json.Unmarshal(raw, &s) == nil {
		if s == "true" || s == "false" {
			return ClassUnknown
		}
		return pick(spec, s)
	}
	return ClassUnknown
}

func pick(spec paramSpec, class string) string {
	if spec.hasClass(class) {
		return class
	}
	return ClassUnknown
}

// numericParams are the parameters whose value is a token count checked
// against a row's limits.
var numericParams = map[string]bool{
	"max_tokens": true, "max_completion_tokens": true, "max_output_tokens": true,
	"thinking.budget_tokens": true, "thinking_budget": true, "chat_template_kwargs.thinking_budget": true,
}

// foldMember returns the catalog member name a container member is a case
// variant of.
func foldMember(container, m string) (string, bool) {
	name, ok := foldIndex()[foldKey(container+"."+m)]
	if !ok || !strings.HasPrefix(name, container+".") {
		return "", false
	}
	return name, true
}

// booleanSwitches are the presence-judged parameters an upstream reads as a
// boolean; countParams those it reads as a count.
var booleanSwitches = map[string]bool{
	"logprobs": true, "enable_search": true, "reasoning_split": true, "preserve_thinking": true,
	"chat_template_kwargs.preserve_thinking": true, "chat_template_kwargs.clear_thinking": true,
	"thinking.clear_thinking": true, "parallel_tool_calls": true,
}

var countParams = map[string]bool{"n": true, "top_logprobs": true}

// noOp reports a presence-judged value that changes nothing. An empty object
// asks for nothing only where it is a map of overrides (logit_bias): an
// options object such as web_search_options {} turns its feature on.
func noOp(name string, raw json.RawMessage) bool {
	t := string(bytes.TrimSpace(raw))
	if len(t) > 0 && (t[0] == '[' || t[0] == '{') {
		// Empty however it is spaced: [ ], [\n], { }.
		var list []json.RawMessage
		if t[0] == '[' && json.Unmarshal(raw, &list) == nil && len(list) == 0 {
			return true
		}
		var obj map[string]json.RawMessage
		if t[0] == '{' && json.Unmarshal(raw, &obj) == nil && len(obj) == 0 {
			return name == "logit_bias"
		}
	}
	switch name {
	case "logprobs", "enable_search", "reasoning_split", "preserve_thinking", "chat_template_kwargs.preserve_thinking":
		return t == "false" // switches off by default
	case "chat_template_kwargs.clear_thinking", "thinking.clear_thinking", "parallel_tool_calls":
		return t == "true" // on by default: only false asks for something
	case "truncation":
		return t == `"disabled"` // Responses' default
	case "text.verbosity", "verbosity":
		return t == `"medium"` // the default verbosity
	case "top_logprobs":
		n, ok := intValue(raw)
		return ok && n == 0
	case "n":
		n, ok := intValue(raw)
		return ok && n == 1
	}
	return false
}

func intValue(raw json.RawMessage) (int64, bool) {
	if t := bytes.TrimSpace(raw); len(t) == 0 || t[0] == '"' {
		return 0, false // json.Number would take a quoted number
	}
	var n json.Number
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	if dec.Decode(&n) != nil {
		return 0, false
	}
	if i, err := n.Int64(); err == nil {
		return i, true
	}
	// A whole number written as a float (1024.0, 1e6), or one too large for int64.
	f, err := n.Float64()
	switch {
	case err != nil && !math.IsInf(f, 0):
		return 0, false
	case f >= math.MaxInt64:
		return math.MaxInt64, true // above every limit
	case f <= math.MinInt64:
		return math.MinInt64, true
	case f != math.Trunc(f):
		return 0, false
	}
	return int64(f), true
}

// Hosted (provider-run) tool types: Responses built-ins and Anthropic server
// tools. Tools a vendor defines but the client runs (Anthropic bash,
// text_editor, computer, memory; Responses computer_use_preview, shell,
// apply_patch) are no class the catalog has: unknown. Responses local_shell
// is its own class (local_shell), judged before these prefixes.
var hostedToolPrefixes = []string{
	"web_search", "file_search", "code_interpreter", "image_generation", "mcp", "code_execution", "web_fetch",
	"tool_search_tool", // Anthropic tool search (regex, bm25)
}

func (c *classifier) tools(raw json.RawMessage) {
	var tools []map[string]json.RawMessage
	if err := json.Unmarshal(raw, &tools); err != nil {
		c.add(Value{Param: "tools", Class: ClassUnknown})
		return
	}
	for _, t := range tools {
		if t == nil {
			c.add(Value{Param: "tools", Class: ClassUnknown}) // a null element is no tool
			continue
		}
		r, has, amb := member(t, "type")
		var typ string
		if has && !isNull(r) && json.Unmarshal(r, &typ) != nil {
			amb = true // a type that is not a string
		}
		if amb {
			c.add(Value{Param: "tools", Class: ClassUnknown})
			continue
		}
		c.add(Value{Param: "tools", Class: c.toolClass(typ)})
	}
}

func (c *classifier) toolClass(typ string) string {
	switch {
	case typ == "function" && c.ep != EndpointMessages:
		return "function" // OpenAI's spelling; an Anthropic upstream refuses it
	case c.ep == EndpointMessages && (typ == "" || typ == "custom"):
		return "function" // an Anthropic client tool
	case typ == "custom" && c.ep != EndpointMessages:
		return "custom" // OpenAI freeform tool
	case typ == "local_shell" && c.ep == EndpointResponses:
		return "local_shell"
	}
	for _, p := range hostedToolPrefixes {
		if strings.HasPrefix(typ, p) {
			return "hosted"
		}
	}
	return ClassUnknown
}

func (c *classifier) toolChoice(raw json.RawMessage) {
	var s string
	if json.Unmarshal(raw, &s) == nil {
		switch {
		case c.ep != EndpointMessages && (s == "none" || s == "auto" || s == "required"):
			// the string modes are Chat Completions / Responses spellings;
			// Anthropic takes only the object form
			c.add(Value{Param: "tool_choice", Class: s})
		default:
			c.add(Value{Param: "tool_choice", Class: ClassUnknown})
		}
		return
	}
	var obj map[string]json.RawMessage
	if json.Unmarshal(raw, &obj) != nil || obj == nil {
		c.add(Value{Param: "tool_choice", Class: ClassUnknown})
		return
	}
	typRaw, _, amb := member(obj, "type")
	var typ string
	_ = json.Unmarshal(typRaw, &typ)
	class := ClassUnknown
	switch {
	case amb:
	case typ == "function" && c.ep != EndpointMessages:
		class = "function" // OpenAI's spelling; Anthropic's is {"type":"tool"}
	case c.ep == EndpointMessages && typ == "tool":
		class = "function"
	case c.ep == EndpointMessages && typ == "any":
		class = "required"
	case c.ep == EndpointMessages && (typ == "auto" || typ == "none"):
		class = typ
	}
	c.add(Value{Param: "tool_choice", Class: class})
	if c.ep == EndpointMessages {
		dp, ok, amb := member(obj, "disable_parallel_tool_use")
		switch {
		case amb:
			c.add(Value{Param: "parallel_tool_calls", Class: ClassUnknown})
		case ok:
			switch string(bytes.TrimSpace(dp)) {
			case "true":
				c.add(Value{Param: "parallel_tool_calls", Class: ClassPresent})
			case "false", "null":
			default: // "true" as a string, 1, ...: read either way upstream
				c.add(Value{Param: "parallel_tool_calls", Class: ClassUnknown})
			}
		}
	}
}

func (c *classifier) functionCall(raw json.RawMessage) {
	var s string
	if json.Unmarshal(raw, &s) == nil {
		// only the mode strings: "function" names no function
		class := ClassUnknown
		if s == "none" || s == "auto" {
			class = s
		}
		c.add(Value{Param: "function_call", Class: class})
		return
	}
	// The legacy spelling names a function as {"name": "..."}; anything else
	// (a number, {}, a name that is not a string) is no spelling we know.
	// The name is read by its exact key, like every other member: a case
	// variant beside it may be read instead by a Go decoder.
	var obj map[string]json.RawMessage
	if json.Unmarshal(raw, &obj) == nil && obj != nil {
		nraw, ok, amb := member(obj, "name")
		var name string
		if ok && !amb && json.Unmarshal(nraw, &name) == nil && name != "" {
			c.add(Value{Param: "function_call", Class: "function"})
			return
		}
	}
	c.add(Value{Param: "function_call", Class: ClassUnknown})
}

// outputFormat classifies response_format (chat), text.format (Responses) and
// output_config.format (Messages). A json_schema is strict when it says so;
// Anthropic structured output is always enforced.
func (c *classifier) outputFormat(name string, raw json.RawMessage) {
	var f map[string]json.RawMessage
	if json.Unmarshal(raw, &f) != nil || f == nil {
		c.add(Value{Param: name, Class: ClassUnknown})
		return
	}
	typRaw, _, amb := member(f, "type")
	var typ string
	_ = json.Unmarshal(typRaw, &typ)
	// strict at the top (Responses text.format) or inside json_schema (chat)
	strict, strictAmb := false, false
	isTrue := func(obj map[string]json.RawMessage) {
		r, ok, a := member(obj, "strict")
		t := string(bytes.TrimSpace(r))
		// anything but a JSON boolean ("true", 1) may be read either way upstream
		strictAmb = strictAmb || a || (ok && t != "true" && t != "false" && t != "null")
		strict = strict || (ok && t == "true")
	}
	isTrue(f)
	if js, ok, a := member(f, "json_schema"); a {
		strictAmb = true
	} else if ok {
		var inner map[string]json.RawMessage
		if json.Unmarshal(js, &inner) == nil && inner != nil {
			isTrue(inner)
		} else if !isNull(js) {
			strictAmb = true // json_schema that is not an object: read either way
		}
	}
	class := ClassUnknown
	switch {
	case amb:
	case typ == "text", typ == "json_object":
		class = typ
	case typ == "json_schema" && strictAmb:
	case typ == "json_schema" && (strict || name == "output_config.format"):
		class = "json_schema_strict"
	case typ == "json_schema":
		class = "json_schema"
	}
	if class == "text" {
		return // plain text is the default: nothing asked for
	}
	c.add(Value{Param: name, Class: class})
}
