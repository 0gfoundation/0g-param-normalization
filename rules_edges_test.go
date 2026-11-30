package paramnorm

import (
	"errors"
	"fmt"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
)

// Edge cases pinned by a mutation campaign over rules.go, rules_store.go and
// rules_catalog.go: character-class boundaries, exact limits, error messages
// that name the refused field, and orders that must not matter.

func TestNilRulesetEveryEntryPoint(t *testing.T) {
	var r *Ruleset
	if r.Env() != "" || r.Version() != 0 || r.Hash() != "" {
		t.Errorf("nil Ruleset: env %q version %d hash %q", r.Env(), r.Version(), r.Hash())
	}
	rr := r.ForRow(RowKey{Identity: "a", Model: "m"}, EndpointChat)
	if got := rr.Lookup("stop", ClassPresent); got != unknown {
		t.Errorf("nil Ruleset ForRow: %+v", got)
	}
	if _, ok := rr.Limits("max_tokens"); ok {
		t.Error("nil Ruleset ForRow has limits")
	}
}

func TestStatusUnknownIsTheZeroStatus(t *testing.T) {
	rs := mustParse(t, bundle(1, "", `{"identity":"a","model":"m","params":{"stop":"supported"}}`))
	if got := rs.Lookup(RowKey{Identity: "a", Model: "m"}, EndpointChat, "n", ClassPresent); got != (Status{Kind: StatusUnknown}) {
		t.Errorf("no rule: %+v, want StatusUnknown", got)
	}
	if (Status{}).Kind != StatusUnknown {
		t.Error("the zero Status is not StatusUnknown")
	}
}

func TestTrailingWhitespaceIsFine(t *testing.T) {
	good := `{"schema":1,"version":1,"env":"test","families":[],"rows":[]}`
	for _, tail := range []string{" ", "\t", "\n", "\r", " \t\r\n "} {
		if _, err := ParseRules([]byte(good + tail)); err != nil {
			t.Errorf("trailing %q refused: %v", tail, err)
		}
	}
}

// Each refusal names what is wrong, not a later check the value happens to
// fail too.
func TestRefusalsNameTheirReason(t *testing.T) {
	cases := []struct {
		name string
		b    []byte
		want string
	}{
		{"family without identity", bundle(1, `{"identity":"","models":"*","params":{"stop":"supported"}}`, ""), "identity and models are required"},
		{"family without models", bundle(1, `{"identity":"a","models":"","params":{"stop":"supported"}}`, ""), "identity and models are required"},
		{"row without model", bundle(1, "", `{"identity":"a","model":"","params":{"stop":"supported"}}`), "model is required"},
		{"row identity *", bundle(1, "", `{"identity":"*","model":"m","params":{"stop":"supported"}}`), "for families only"},
		{"unknown parameter", bundle(1, "", `{"identity":"a","model":"m","params":{"bogus":"supported"}}`), `parameter "bogus" is not one rules may name`},
		{"status not a string", bundle(1, "", `{"identity":"a","model":"m","params":{"stop":{"present":1}}}`), "want a status string"},
		{"status null", bundle(1, "", `{"identity":"a","model":"m","params":{"stop":{"present":null}}}`), "status"},
	}
	for _, c := range cases {
		_, err := ParseRules(c.b)
		if err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: err %v, want it to say %q", c.name, err, c.want)
		}
	}
}

// Site sets are compared as sets of whole names: {ab, c} is not {a, bc}.
func TestSiteSetsCompareWholeNames(t *testing.T) {
	b := bundle(1, "", `{"identity":"a","model":"m","site":"ab","params":{"stop":"supported"}},
		{"identity":"a","model":"m","site":"c","params":{"stop":"supported"}},
		{"identity":"a","model":"m","endpoint":"chat","site":"a","params":{"stop":"supported"}},
		{"identity":"a","model":"m","endpoint":"chat","site":"bc","params":{"stop":"supported"}}`)
	if _, err := ParseRules(b); err == nil {
		t.Error("sites {ab, c} and {a, bc} accepted as the same set")
	}
}

// TestSiteSetsCheckedWhateverTheMapOrder: an address layer naming other sites
// than the identity layer below it is refused on every parse. The check walks
// layers out of a map; with one identity layer and many address layers, an
// order-dependent check would miss the conflict whenever the identity layer
// came last, so 40 parses make a miss vanishingly unlikely (about 16^-40).
func TestSiteSetsCheckedWhateverTheMapOrder(t *testing.T) {
	rows := []string{`{"identity":"vod","model":"m","site":"sg","params":{"temperature":"supported"}}`}
	for i := 0; i < 15; i++ {
		rows = append(rows, fmt.Sprintf(`{"identity":"vod","model":"m","address":"0x%040x","site":"de","params":{"temperature":"supported"}}`, i+1))
	}
	b := bundle(1, "", strings.Join(rows, ","))
	for i := 0; i < 40; i++ {
		if _, err := ParseRules(b); err == nil {
			t.Fatalf("parse %d: an address layer naming other sites than its identity layer was accepted", i)
		}
	}
	// The same with the address layers first in the file.
	b = bundle(1, "", strings.Join(append(rows[1:], rows[0]), ","))
	for i := 0; i < 40; i++ {
		if _, err := ParseRules(b); err == nil {
			t.Fatalf("parse %d (address rows first): accepted", i)
		}
	}
}

func TestIdentityCharacters(t *testing.T) {
	// Every boundary of the allowed set: a z A Z 0 9 . _ -
	const id = "Az.aZ_09-"
	b := []byte(fmt.Sprintf(`{"schema":1,"version":1,"env":%q,"families":[{"identity":%q,"models":"f*","params":{"stop":"rejected"}}],
		"rows":[{"identity":%q,"model":"m","site":%q,"params":{"stop":"supported"}}]}`, id, id, id, id))
	rs := mustParse(t, b)
	if rs.Env() != strings.ToLower(id) {
		t.Errorf("env %q", rs.Env())
	}
	// Lookups fold ASCII case, Z included.
	for _, key := range []string{id, "AZ.AZ_09-", "az.az_09-"} {
		if got := rs.Lookup(RowKey{Identity: key, Model: "m"}, EndpointChat, "stop", ClassPresent); got != supported {
			t.Errorf("row identity %q: %+v", key, got)
		}
		if got := rs.Lookup(RowKey{Identity: key, Model: "f1"}, EndpointChat, "stop", ClassPresent); got != rejected {
			t.Errorf("family identity %q: %+v", key, got)
		}
	}
	// The neighbours of each range, and other punctuation, are refused.
	for _, c := range []string{"`", "{", "@", "[", "/", ":", "+", "!", "~", ","} {
		v := "a" + c + "b"
		for name, b := range map[string][]byte{
			"env":             []byte(fmt.Sprintf(`{"schema":1,"version":1,"env":%q,"families":[],"rows":[]}`, v)),
			"family identity": bundle(1, fmt.Sprintf(`{"identity":%q,"models":"*","params":{"stop":"supported"}}`, v), ""),
			"row identity":    bundle(1, "", fmt.Sprintf(`{"identity":%q,"model":"m","params":{"stop":"supported"}}`, v)),
			"site":            bundle(1, "", fmt.Sprintf(`{"identity":"a","model":"m","site":%q,"params":{"stop":"supported"}}`, v)),
		} {
			if _, err := ParseRules(b); err == nil {
				t.Errorf("%s %q accepted", name, v)
			}
		}
	}
}

func TestModelCharacters(t *testing.T) {
	// '!' (0x21) and '~' (0x7e) are the ends of visible ASCII.
	rs := mustParse(t, bundle(1, `{"identity":"*","models":"!f*~","params":{"n":"rejected"}}`,
		`{"identity":"a","model":"!m~","params":{"stop":"supported"}}`))
	if got := rs.Lookup(RowKey{Identity: "a", Model: "!m~"}, EndpointChat, "stop", ClassPresent); got != supported {
		t.Errorf("model !m~: %+v", got)
	}
	if got := rs.Lookup(RowKey{Identity: "b", Model: "!fx~"}, EndpointChat, "n", ClassPresent); got != rejected {
		t.Errorf("family !f*~: %+v", got)
	}
	for _, m := range []string{"m\x7f", "m\x20x", "m\x1f"} {
		for name, b := range map[string][]byte{
			"row model":      bundle(1, "", fmt.Sprintf(`{"identity":"a","model":"%s","params":{"stop":"supported"}}`, m)),
			"family pattern": bundle(1, fmt.Sprintf(`{"identity":"a","models":"%s*","params":{"stop":"supported"}}`, m), ""),
		} {
			if _, err := ParseRules(b); err == nil {
				t.Errorf("%s %q accepted", name, m)
			}
		}
	}
}

// A lookup key outside visible ASCII, in any of its three parts, names no
// rule, not even a "*" family's.
func TestLookupKeyCharacters(t *testing.T) {
	rs := mustParse(t, bundle(1, `{"identity":"*","models":"*","params":{"stop":"supported","max_tokens":{"limits":{"max":9}}}}`, ""))
	addr := "0x" + strings.Repeat("a", 40)
	for _, k := range []RowKey{
		{Identity: "a b", Model: "m"},
		{Identity: "a\x7f", Model: "m"},
		{Identity: "a", Model: "m\x7f"},
		{Identity: "a", Model: "m x"},
		{Identity: "a", Model: "m", Address: addr[:41] + "\x7f"},
		{Identity: "a", Model: "m", Address: addr[:41] + " "},
		{Identity: "a", Model: "m", Address: addr[:40] + "é"},
	} {
		if got := rs.Lookup(k, EndpointChat, "stop", ClassPresent); got != unknown {
			t.Errorf("%q: %+v", k, got)
		}
		if got := rs.ForRow(k, EndpointChat).Lookup("stop", ClassPresent); got != unknown {
			t.Errorf("ForRow %q: %+v", k, got)
		}
		if _, ok := rs.Limits(k, EndpointChat, "max_tokens"); ok {
			t.Errorf("%q got limits", k)
		}
	}
	// '!' and '~' are visible ASCII: such a key reaches the families.
	if got := rs.Lookup(RowKey{Identity: "a~!", Model: "~m!", Address: addr}, EndpointChat, "stop", ClassPresent); got != supported {
		t.Errorf("visible ASCII key: %+v", got)
	}
}

func TestModelIsCaseSensitive(t *testing.T) {
	rs := mustParse(t, bundle(1, `{"identity":"a","models":"Qwen*","params":{"n":"rejected"}}`,
		`{"identity":"a","model":"GPT-5","params":{"stop":"supported"}}`))
	if got := rs.Lookup(RowKey{Identity: "a", Model: "GPT-5"}, EndpointChat, "stop", ClassPresent); got != supported {
		t.Errorf("exact model: %+v", got)
	}
	if got := rs.Lookup(RowKey{Identity: "a", Model: "gpt-5"}, EndpointChat, "stop", ClassPresent); got != unknown {
		t.Errorf("model case folded: %+v", got)
	}
	if got := rs.Lookup(RowKey{Identity: "a", Model: "qwen3"}, EndpointChat, "n", ClassPresent); got != unknown {
		t.Errorf("family pattern case folded: %+v", got)
	}
	if got := rs.ForRow(RowKey{Identity: "a", Model: "qwen3"}, EndpointChat).Lookup("n", ClassPresent); got != unknown {
		t.Errorf("ForRow family pattern case folded: %+v", got)
	}
}

func TestAddressCharacters(t *testing.T) {
	// Every boundary of the hex ranges: 0 9 a f A F, after 0x or 0X.
	body := "09afAF" + strings.Repeat("0", 34)
	for _, prefix := range []string{"0x", "0X"} {
		a := prefix + body
		rs, err := ParseRules(bundle(1, "", `{"model":"m","address":"`+a+`","params":{"stop":"rejected"}}`))
		if err != nil {
			t.Errorf("address %s refused: %v", a, err)
			continue
		}
		for _, k := range []string{a, "0x" + strings.ToLower(body), "0X" + strings.ToUpper(body)} {
			if got := rs.Lookup(RowKey{Model: "m", Address: k}, EndpointChat, "stop", ClassPresent); got != rejected {
				t.Errorf("rule %s, key %s: %+v", a, k, got)
			}
		}
	}
	for _, c := range []string{"g", "G", "/", ":", "`", "@"} {
		a := "0x" + c + strings.Repeat("0", 39)
		if _, err := ParseRules(bundle(1, "", `{"model":"m","address":"`+a+`","params":{"stop":"rejected"}}`)); err == nil {
			t.Errorf("address %s accepted", a)
		}
	}
	for _, p := range []string{"1x", "0y", "00"} {
		a := p + strings.Repeat("0", 40)
		if _, err := ParseRules(bundle(1, "", `{"model":"m","address":"`+a+`","params":{"stop":"rejected"}}`)); err == nil {
			t.Errorf("address %s accepted", a)
		}
	}
}

// Nesting is counted for objects and arrays alike: 32 levels pass the depth
// check (and fail later, on the unknown field), 33 do not.
func TestDepthLimitExactly(t *testing.T) {
	nest := func(open, close string, n int) []byte {
		// The bundle object is level 1.
		inner := "1"
		for i := 0; i < n-1; i++ {
			inner = open + inner + close
		}
		return []byte(`{"schema":1,"version":1,"env":"test","families":[],"rows":[],"x":` + inner + `}`)
	}
	for _, k := range []struct{ name, open, close string }{{"arrays", "[", "]"}, {"objects", `{"a":`, "}"}} {
		_, err := ParseRules(nest(k.open, k.close, maxDepth))
		if err == nil || strings.Contains(err.Error(), "nested deeper") {
			t.Errorf("%s, %d levels: err %v, want the unknown field", k.name, maxDepth, err)
		}
		_, err = ParseRules(nest(k.open, k.close, maxDepth+1))
		if err == nil || !strings.Contains(err.Error(), "nested deeper") {
			t.Errorf("%s, %d levels: err %v, want the depth limit", k.name, maxDepth+1, err)
		}
	}
	if maxDepth != 32 {
		t.Errorf("maxDepth %d: update the README and PR text (32)", maxDepth)
	}
}

// Keys may use a-z 0-9 _ . : - only: an allowed key reaches the parameter
// check, any other is refused as a key.
func TestKeyCharacters(t *testing.T) {
	for _, k := range []string{"a", "z", "0", "9", "_", ".", ":", "-", "a:b-c_d.e9"} {
		_, err := ParseRules(bundle(1, "", fmt.Sprintf(`{"identity":"a","model":"m","params":{%q:"supported"}}`, k)))
		if err == nil || !strings.Contains(err.Error(), "is not one rules may name") {
			t.Errorf("key %q: err %v, want the parameter check", k, err)
		}
	}
	for _, k := range []string{"`", "{", "/", ";", "@", "[", "A", "Z", "aB", "a/", "a b", "é"} {
		_, err := ParseRules(bundle(1, "", fmt.Sprintf(`{"identity":"a","model":"m","params":{%q:"supported"}}`, k)))
		if err == nil || !strings.Contains(err.Error(), "keys use only") {
			t.Errorf("key %q: err %v, want the key check", k, err)
		}
	}
}

func TestLimitsMinEqualsMax(t *testing.T) {
	rs := mustParse(t, bundle(1, "", `{"identity":"a","model":"m","params":{"max_tokens":{"limits":{"min":64,"max":64}}}}`))
	if l, ok := rs.Limits(RowKey{Identity: "a", Model: "m"}, EndpointChat, "max_tokens"); !ok || l != (Limits{Min: 64, Max: 64}) {
		t.Errorf("min = max: %+v %v", l, ok)
	}
}

// A '*' at the end of a pattern may match nothing, and the literal after the
// last '*' must end the model id.
func TestPatternAnchoring(t *testing.T) {
	rs := mustParse(t, bundle(1, `{"identity":"a","models":"gpt-5*-mini","params":{"stop":"rejected"}},{"identity":"a","models":"glm*","params":{"n":"rejected"}}`, ""))
	cases := []struct {
		model, param string
		want         Status
	}{
		{"gpt-5.1-mini", "stop", rejected},
		{"gpt-5-mini", "stop", rejected},
		{"gpt-5.1-mini-x", "stop", unknown},
		{"gpt-5-minix", "stop", unknown},
		{"glm", "n", rejected},
		{"xglm", "n", unknown},
	}
	for _, c := range cases {
		row := RowKey{Identity: "a", Model: c.model}
		if got := rs.Lookup(row, EndpointChat, c.param, ClassPresent); got != c.want {
			t.Errorf("%s: %+v, want %+v", c.model, got, c.want)
		}
		if got := rs.ForRow(row, EndpointChat).Lookup(c.param, ClassPresent); got != c.want {
			t.Errorf("ForRow %s: %+v, want %+v", c.model, got, c.want)
		}
	}
}

// Sites intersect even when only a later site sets a bound and nothing below
// does: the row takes that site's bounds.
func TestSiteLimitsSetByALaterSiteOnly(t *testing.T) {
	rs := mustParse(t, bundle(1, "", `{"identity":"a","model":"m","site":"x","params":{"stop":"supported"}},
		{"identity":"a","model":"m","site":"y","params":{"max_tokens":{"limits":{"min":5,"max":50}}}}`))
	if l, ok := rs.Limits(RowKey{Identity: "a", Model: "m"}, EndpointChat, "max_tokens"); !ok || l != (Limits{Min: 5, Max: 50}) {
		t.Errorf("Limits: %+v %v", l, ok)
	}
	if l, ok := rs.ForRow(RowKey{Identity: "a", Model: "m"}, EndpointChat).Limits("max_tokens"); !ok || l != (Limits{Min: 5, Max: 50}) {
		t.Errorf("ForRow: %+v %v", l, ok)
	}
}

func TestEmptyRulesIsVersionOneForEveryEnv(t *testing.T) {
	rs := mustParse(t, EmptyRules())
	if rs.Version() != 1 || rs.Env() != EnvAny {
		t.Errorf("EmptyRules: version %d env %q", rs.Version(), rs.Env())
	}
	if len(rs.families) != 0 || len(rs.rows) != 0 {
		t.Error("EmptyRules has rules")
	}
	// Version 1 is the lowest: a store with floor 1 serves it, floor 2 does not.
	s, err := NewStore(EmptyRules(), StoreOptions{Env: "test", MinVersion: 1})
	if err != nil || s.Rules() == nil {
		t.Errorf("floor 1: %v %v", s.Rules(), err)
	}
	s, err = NewStore(EmptyRules(), StoreOptions{Env: "test", MinVersion: 2})
	if err != nil || s.Rules() != nil {
		t.Errorf("floor 2: %v %v", s.Rules(), err)
	}
}

func TestNewStoreRefusesAnInvalidInitialBundle(t *testing.T) {
	for _, b := range [][]byte{nil, []byte(`{}`), []byte(`{"schema":1,"version":0,"env":"any","families":[],"rows":[]}`)} {
		if s, err := NewStore(b, StoreOptions{Env: "test"}); err == nil || s != nil {
			t.Errorf("initial %q: store %v err %v", b, s, err)
		}
	}
}

type sigCheckingVerifier struct{ want []byte }

func (v sigCheckingVerifier) Verify(_, sig []byte) (string, error) {
	if string(sig) != string(v.want) {
		return "", errors.New("signature does not match")
	}
	return "0x1", nil
}

func TestLoadHandsTheVerifierTheSignature(t *testing.T) {
	s, err := NewStore(EmptyRules(), StoreOptions{Env: "test"})
	if err != nil {
		t.Fatal(err)
	}
	if err := s.Load(bundle(2, "", ""), []byte("sig"), sigCheckingVerifier{want: []byte("sig")}, "0x1"); err != nil {
		t.Errorf("load with the right signature: %v", err)
	}
	if err := s.Load(bundle(3, "", ""), []byte("other"), sigCheckingVerifier{want: []byte("sig")}, "0x1"); err == nil {
		t.Error("load with the wrong signature accepted")
	}
}

func TestZeroStoreRefusesAsNotMadeByNewStore(t *testing.T) {
	var zero Store
	for _, b := range [][]byte{bundle(1, "", ""), EmptyRules()} {
		err := zero.LoadUnsigned(b)
		if err == nil || !strings.Contains(err.Error(), "NewStore") || errors.Is(err, ErrWrongEnv) {
			t.Errorf("zero store: %v", err)
		}
	}
}

func TestCategoryOfUnknownParameter(t *testing.T) {
	for _, p := range []string{"bogus", "", "Stop", "reasoning.bogus"} {
		if c, ok := CategoryOf(p); ok || c != "" {
			t.Errorf("CategoryOf(%q) = %q %v", p, c, ok)
		}
		if c, ok := CategoryOfValue(p, ClassPresent); ok || c != "" {
			t.Errorf("CategoryOfValue(%q) = %q %v", p, c, ok)
		}
	}
}

// TestLoadsNeverGoBackwards: under concurrent loads, a reader never sees the
// version in force drop, and the highest version ends in force. A load that
// checked against a stale version and then stored over a newer one would
// show here as a drop.
func TestLoadsNeverGoBackwards(t *testing.T) {
	bundles := make([][]byte, 400)
	for v := range bundles {
		bundles[v] = bundle(v+1, "", "")
	}
	for round := 0; round < 20; round++ {
		s, err := NewStore(EmptyRules(), StoreOptions{Env: "test"})
		if err != nil {
			t.Fatal(err)
		}
		var stop atomic.Bool
		var dropped atomic.Uint64
		var readers sync.WaitGroup
		for r := 0; r < 2; r++ {
			readers.Add(1)
			go func() {
				defer readers.Done()
				var last uint64
				for !stop.Load() {
					v := s.Rules().Version()
					if v < last {
						dropped.Store(last)
					}
					last = v
				}
			}()
		}
		var wg sync.WaitGroup
		next := atomic.Int64{}
		for w := 0; w < 8; w++ {
			wg.Add(1)
			go func() {
				defer wg.Done()
				for {
					i := next.Add(1) - 1
					if i >= int64(len(bundles)) {
						return
					}
					_ = s.LoadUnsigned(bundles[i])
				}
			}()
		}
		wg.Wait()
		stop.Store(true)
		readers.Wait()
		if v := s.Rules().Version(); v != uint64(len(bundles)) {
			t.Fatalf("round %d: version %d in force, want %d", round, v, len(bundles))
		}
		if d := dropped.Load(); d != 0 {
			t.Fatalf("round %d: the version in force dropped below %d", round, d)
		}
	}
}

// A note is checked whether or not the entry also carries sources, and each
// source is checked whether or not there is a note.
func TestNoteAndSourcesCheckedTogether(t *testing.T) {
	for name, b := range map[string][]byte{
		"row note beside a source":      bundle(1, "", "{\"identity\":\"a\",\"model\":\"m\",\"note\":\"x‮y\",\"source\":{\"stop\":\"probe\"},\"params\":{\"stop\":\"supported\"}}"),
		"family note beside a source":   bundle(1, "{\"identity\":\"a\",\"models\":\"*\",\"note\":\"x‮y\",\"source\":{\"stop\":\"probe\"},\"params\":{\"stop\":\"supported\"}}", ""),
		"row source beside a note":      bundle(1, "", "{\"identity\":\"a\",\"model\":\"m\",\"note\":\"ok\",\"source\":{\"stop\":\"x‮y\"},\"params\":{\"stop\":\"supported\"}}"),
		"family source beside a note":   bundle(1, "{\"identity\":\"a\",\"models\":\"*\",\"note\":\"ok\",\"source\":{\"stop\":\"x‮y\"},\"params\":{\"stop\":\"supported\"}}", ""),
		"second source of two, no note": bundle(1, "", "{\"identity\":\"a\",\"model\":\"m\",\"source\":{\"stop\":\"ok\",\"n\":\"x\u0007\"},\"params\":{\"stop\":\"supported\",\"n\":\"rejected\"}}"),
	} {
		if _, err := ParseRules(b); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
}
