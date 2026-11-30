package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"flag"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	paramnorm "github.com/0gfoundation/0g-param-normalization"
)

func write(t *testing.T, name, body string) string {
	t.Helper()
	p := filepath.Join(t.TempDir(), name)
	if err := os.WriteFile(p, []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
	return p
}

func TestValidate(t *testing.T) {
	good := write(t, "good.json", `{"schema":1,"version":3,"env":"staging","families":[],"rows":[{"identity":"a","model":"m","endpoint":"chat","params":{"stop":"rejected"}}]}`)
	bad := write(t, "bad.json", `{"schema":1,"version":3,"env":"staging","families":[],"rows":[{"identity":"a","model":"m","params":{"messages":"rejected"}}]}`)
	var out, errb bytes.Buffer
	if code := run([]string{good}, &out, &errb); code != 0 || !strings.Contains(out.String(), "ok version 3 env staging") {
		t.Fatalf("good: %d %q %q", code, out.String(), errb.String())
	}
	out.Reset()
	errb.Reset()
	if code := run([]string{good, bad}, &out, &errb); code != 1 || !strings.Contains(errb.String(), "bad.json") {
		t.Fatalf("bad: %d %q", code, errb.String())
	}
	errb.Reset()
	if code := run([]string{"-env", "mainnet", good}, &out, &errb); code != 1 || !strings.Contains(errb.String(), `want "mainnet"`) {
		t.Fatalf("env: %d %q", code, errb.String())
	}
	if code := run(nil, &out, &errb); code != 2 {
		t.Fatalf("no files: %d", code)
	}
}

func TestCatalog(t *testing.T) {
	var out, errb bytes.Buffer
	if code := run([]string{"-catalog"}, &out, &errb); code != 0 {
		t.Fatalf("%d %s", code, errb.String())
	}
	var got struct {
		Params map[string]struct {
			Category      string              `json:"category"`
			Classes       []string            `json:"classes"`
			ClassCategory map[string]string   `json:"class_category"`
			Translations  map[string][]string `json:"translations"`
			Limits        bool                `json:"limits"`
		} `json:"params"`
		Structural []string `json:"structural"`
		Containers []string `json:"containers"`
	}
	if err := json.Unmarshal(out.Bytes(), &got); err != nil {
		t.Fatal(err)
	}
	if p := got.Params["reasoning_effort"]; p.Category != "translate" || p.ClassCategory["none"] != "reject" || len(p.Translations["none"]) == 0 {
		t.Errorf("reasoning_effort: %+v", p)
	}
	if p := got.Params["max_tokens"]; !p.Limits {
		t.Errorf("max_tokens: %+v", p)
	}
	if p, ok := got.Params["user"]; !ok || p.Category != "passthrough" || len(p.Classes) != 0 {
		t.Errorf("user: %+v %v", p, ok)
	}
	if len(got.Structural) == 0 || len(got.Containers) == 0 {
		t.Errorf("structural %v containers %v", got.Structural, got.Containers)
	}
}

// Exit codes on the paths CI depends on: an unreadable file must fail (a
// typo'd path in CI would otherwise pass), usage errors are 2, -env folds
// case, and a bundle for "any" passes only without -env (Store.Load refuses
// it for a named environment).
func TestExitCodes(t *testing.T) {
	good := write(t, "good.json", `{"schema":1,"version":3,"env":"staging","families":[],"rows":[]}`)
	anyEnv := write(t, "any.json", `{"schema":1,"version":1,"env":"any","families":[],"rows":[]}`)
	cases := []struct {
		args []string
		code int
	}{
		{[]string{filepath.Join(t.TempDir(), "missing.json")}, 1},
		{[]string{good, filepath.Join(t.TempDir(), "missing.json")}, 1},
		{[]string{"-catalog", good}, 2},
		{[]string{"-bogus", good}, 2},
		{[]string{"-env", "STAGING", good}, 0},
		{[]string{"-env", "staging", anyEnv}, 1},
		{[]string{"-env", "any", anyEnv}, 2},
		{[]string{"-env", "stag ing", good}, 2},
		{[]string{anyEnv}, 0},
	}
	for _, c := range cases {
		var out, errb bytes.Buffer
		if code := run(c.args, &out, &errb); code != c.code {
			t.Errorf("%v: exit %d, want %d (%s)", c.args, code, c.code, errb.String())
		}
	}
}

// TestMain lets TestMainExitStatus run the real main in a child process.
func TestMain(m *testing.M) {
	if args := os.Getenv("RULES_CHECK_RUN_MAIN"); args != "" {
		var a []string
		if err := json.Unmarshal([]byte(args), &a); err != nil {
			panic(err)
		}
		os.Args = append([]string{"rules-check"}, a...)
		main()
		os.Exit(0) // main exits itself; reaching here is a bug the test reports as 0
	}
	os.Exit(m.Run())
}

// The process exit status, which CI (rules-gen.py --rules-check) reads: run's
// result must reach os.Exit, with main's own arguments.
func TestMainExitStatus(t *testing.T) {
	good := write(t, "good.json", `{"schema":1,"version":3,"env":"staging","families":[],"rows":[]}`)
	bad := write(t, "bad.json", `{"schema":1,"version":3,"env":"staging","families":[],"rows":[{"identity":"a","model":"m","params":{"messages":"supported"}}]}`)
	for _, c := range []struct {
		args           []string
		code           int
		stdout, stderr string // substrings each stream must carry ("" = must be empty)
	}{
		{[]string{"-env", "staging", good}, 0, good + ": ok", ""},
		{[]string{"-env", "staging", bad}, 1, "", bad + ":"},
		{[]string{"-bogus"}, 2, "", "-bogus"},
		{[]string{"-catalog"}, 0, `"params"`, ""},
	} {
		a, _ := json.Marshal(c.args)
		cmd := exec.Command(os.Args[0], "-test.run=^$")
		cmd.Env = append(os.Environ(), "RULES_CHECK_RUN_MAIN="+string(a))
		var stdout, stderr bytes.Buffer
		cmd.Stdout, cmd.Stderr = &stdout, &stderr
		err := cmd.Run()
		for _, st := range []struct {
			name, want string
			got        *bytes.Buffer
		}{{"stdout", c.stdout, &stdout}, {"stderr", c.stderr, &stderr}} {
			if st.want == "" && st.got.Len() != 0 || st.want != "" && !strings.Contains(st.got.String(), st.want) {
				t.Errorf("%v: %s %q, want %q", c.args, st.name, st.got.String(), st.want)
			}
		}
		code := 0
		var ee *exec.ExitError
		if errors.As(err, &ee) {
			code = ee.ExitCode()
		} else if err != nil {
			t.Fatalf("%v: %v", c.args, err)
		}
		if code != c.code {
			t.Errorf("%v: process exit %d, want %d", c.args, code, c.code)
		}
	}
}

// The exported table's classes, class categories and limits match the
// library's own answers (the generator expands rules per class and validates
// limits from them).
func TestCatalogClassesAndLimits(t *testing.T) {
	var out, errb bytes.Buffer
	if code := run([]string{"-catalog"}, &out, &errb); code != 0 {
		t.Fatalf("exit %d: %s", code, errb.String())
	}
	var got struct {
		Params map[string]map[string]json.RawMessage `json:"params"`
	}
	if err := json.Unmarshal(out.Bytes(), &got); err != nil {
		t.Fatal(err)
	}
	if len(got.Params) == 0 {
		t.Fatal("no params")
	}
	for name, p := range got.Params {
		var classes []string
		if raw, ok := p["classes"]; ok {
			if err := json.Unmarshal(raw, &classes); err != nil {
				t.Fatalf("%s classes: %v", name, err)
			}
		}
		if want := paramnorm.ValueClasses(name); !reflect.DeepEqual(classes, want) && !(len(classes) == 0 && len(want) == 0) {
			t.Errorf("%s: classes %v, library %v", name, classes, want)
		}
		var cc map[string]paramnorm.Category
		if raw, ok := p["class_category"]; ok {
			_ = json.Unmarshal(raw, &cc)
		}
		var cat paramnorm.Category
		_ = json.Unmarshal(p["category"], &cat)
		for _, cl := range classes {
			want, _ := paramnorm.CategoryOfValue(name, cl)
			gotCat := cat
			if c, ok := cc[cl]; ok {
				gotCat = c
			}
			if gotCat != want {
				t.Errorf("%s %s: category %s, library %s", name, cl, gotCat, want)
			}
		}
		limits := false
		if raw, ok := p["limits"]; ok {
			_ = json.Unmarshal(raw, &limits)
		}
		if len(classes) == 0 {
			continue // passthrough: rules may not name it
		}
		_, err := paramnorm.ParseRules([]byte(`{"schema":1,"version":1,"env":"test","families":[],"rows":[{"identity":"a","model":"m","params":{"` + name + `":{"limits":{"max":10}}}}]}`))
		if accepted := err == nil; accepted != limits {
			t.Errorf("%s: exported limits %v, but ParseRules accepts limits: %v (%v)", name, limits, accepted, err)
		}
	}
	if !strings.Contains(out.String(), `"limits": true`) {
		t.Error("no parameter exported with limits")
	}
}

// No class exports a null or empty translation list.
func TestCatalogHasNoEmptyTranslations(t *testing.T) {
	var out, errb bytes.Buffer
	if code := run([]string{"-catalog"}, &out, &errb); code != 0 {
		t.Fatalf("exit %d", code)
	}
	if strings.Contains(out.String(), "null") {
		t.Error("catalog JSON contains null")
	}
	var got struct {
		Params map[string]struct {
			Translations map[string][]string `json:"translations"`
		} `json:"params"`
	}
	if err := json.Unmarshal(out.Bytes(), &got); err != nil {
		t.Fatal(err)
	}
	for name, p := range got.Params {
		for class, tr := range p.Translations {
			if len(tr) == 0 {
				t.Errorf("%s %s: empty translation list", name, class)
			}
		}
	}
}

// A failing file does not stop the files after it; its message goes to stderr.
func TestEveryFileChecked(t *testing.T) {
	good := write(t, "good.json", `{"schema":1,"version":3,"env":"staging","families":[],"rows":[]}`)
	bad := write(t, "bad.json", `{"schema":1,"version":3,"env":"staging","families":[],"rows":[{"identity":"a","model":"m","params":{"messages":"supported"}}]}`)
	mainnet := write(t, "mainnet.json", `{"schema":1,"version":3,"env":"mainnet","families":[],"rows":[]}`)
	missing := filepath.Join(t.TempDir(), "missing.json")
	for _, first := range []string{bad, missing, mainnet} {
		var out, errb bytes.Buffer
		code := run([]string{"-env", "staging", first, good}, &out, &errb)
		if code != 1 {
			t.Errorf("%s first: exit %d", filepath.Base(first), code)
		}
		if !strings.Contains(out.String(), good+": ok") {
			t.Errorf("%s first: the good file after it was not checked: %q", filepath.Base(first), out.String())
		}
		if strings.Contains(out.String(), first) {
			t.Errorf("%s first: reported on stdout: %q", filepath.Base(first), out.String())
		}
		if !strings.Contains(errb.String(), first+":") {
			t.Errorf("%s first: no message on stderr: %q", filepath.Base(first), errb.String())
		}
	}
}

// Usage errors exit 2 with a message on stderr and nothing on stdout.
func TestUsageErrorsOnStderr(t *testing.T) {
	good := write(t, "good.json", `{"schema":1,"version":3,"env":"staging","families":[],"rows":[]}`)
	for _, c := range []struct {
		args []string
		msg  string
	}{
		{[]string{"-catalog", good}, "-catalog takes no files"},
		{[]string{"-env", "any", good}, "want an environment name"},
		{[]string{}, "usage: rules-check"},
	} {
		var out, errb bytes.Buffer
		if code := run(c.args, &out, &errb); code != 2 {
			t.Errorf("%v: exit %d", c.args, code)
		}
		if out.Len() != 0 {
			t.Errorf("%v: stdout %q", c.args, out.String())
		}
		if !strings.Contains(errb.String(), c.msg) {
			t.Errorf("%v: stderr %q, want %q", c.args, errb.String(), c.msg)
		}
	}
}

// Flag errors go to stderr, not stdout.
func TestFlagErrorsOnStderr(t *testing.T) {
	for _, args := range [][]string{{"-bogus"}, {"-env"}} {
		var out, errb bytes.Buffer
		if code := run(args, &out, &errb); code != 2 {
			t.Errorf("%v: exit %d", args, code)
		}
		if out.Len() != 0 || errb.Len() == 0 {
			t.Errorf("%v: stdout %q stderr %q", args, out.String(), errb.String())
		}
	}
}

// -catalog prints the library's structural and container field lists, each
// under its own key.
func TestCatalogFieldLists(t *testing.T) {
	var out, errb bytes.Buffer
	if code := run([]string{"-catalog"}, &out, &errb); code != 0 {
		t.Fatalf("exit %d", code)
	}
	var got struct {
		Structural []string `json:"structural"`
		Containers []string `json:"containers"`
	}
	if err := json.Unmarshal(out.Bytes(), &got); err != nil {
		t.Fatal(err)
	}
	_, structural, containers := paramnorm.Catalog()
	if !reflect.DeepEqual(got.Structural, structural) || !reflect.DeepEqual(got.Containers, containers) {
		t.Errorf("structural %v / %v, containers %v / %v", got.Structural, structural, got.Containers, containers)
	}
}

type failWriter struct{}

func (failWriter) Write([]byte) (int, error) { return 0, errors.New("disk full") }

// A failed -catalog write exits 1 with the error on stderr.
func TestCatalogWriteFailure(t *testing.T) {
	var errb bytes.Buffer
	if code := run([]string{"-catalog"}, failWriter{}, &errb); code != 1 {
		t.Errorf("exit %d", code)
	}
	if !strings.Contains(errb.String(), "disk full") {
		t.Errorf("stderr %q", errb.String())
	}
}

// Every character a bundle's env may carry is accepted in -env.
func TestEnvCharacters(t *testing.T) {
	for _, env := range []string{"stage-0.a_9", "zeta", "a9"} {
		f := write(t, env+".json", `{"schema":1,"version":1,"env":"`+env+`","families":[],"rows":[]}`)
		var out, errb bytes.Buffer
		if code := run([]string{"-env", env, f}, &out, &errb); code != 0 {
			t.Errorf("%s: exit %d: %s", env, code, errb.String())
		}
	}
	// a character a bundle's env cannot carry, anywhere in the name, is a usage error
	good := write(t, "good.json", `{"schema":1,"version":3,"env":"staging","families":[],"rows":[]}`)
	for _, env := range []string{"staging ", " staging", "stag/ing", "{staging", "a^b", "a[b", "a`b", `a\b`, "a]b", "a@b", "a:b"} {
		var out, errb bytes.Buffer
		if code := run([]string{"-env", env, good}, &out, &errb); code != 2 {
			t.Errorf("%q: exit %d", env, code)
		}
	}
}

// Without -env too, a refused or unreadable bundle prints nothing on stdout and
// exactly one message on stderr; the catalog leaves false limits out.
func TestFailuresWithoutEnv(t *testing.T) {
	good := write(t, "good.json", `{"schema":1,"version":3,"env":"staging","families":[],"rows":[]}`)
	bad := write(t, "bad.json", `{"schema":1,"version":3,"env":"staging","families":[],"rows":[{"identity":"a","model":"m","params":{"messages":"supported"}}]}`)
	missing := filepath.Join(t.TempDir(), "missing.json")
	for _, first := range []string{bad, missing} {
		var out, errb bytes.Buffer
		if code := run([]string{first, good}, &out, &errb); code != 1 {
			t.Errorf("%s: exit %d", filepath.Base(first), code)
		}
		if strings.Contains(out.String(), first) || !strings.Contains(out.String(), good+": ok") {
			t.Errorf("%s: stdout %q", filepath.Base(first), out.String())
		}
		if n := strings.Count(errb.String(), "\n"); n != 1 {
			t.Errorf("%s: %d stderr lines, want 1: %q", filepath.Base(first), n, errb.String())
		}
	}
	var out, errb bytes.Buffer
	run([]string{"-catalog"}, &out, &errb)
	if strings.Contains(out.String(), `"limits": false`) {
		t.Error("catalog prints limits false")
	}
}

// -env any is a usage error in any case; an unreadable file reports why; every
// passthrough parameter is exported as passthrough.
func TestRoundGGaps(t *testing.T) {
	anyEnv := write(t, "any.json", `{"schema":1,"version":1,"env":"any","families":[],"rows":[]}`)
	for _, env := range []string{"any", "ANY", "Any"} {
		var out, errb bytes.Buffer
		if code := run([]string{"-env", env, anyEnv}, &out, &errb); code != 2 || out.Len() != 0 {
			t.Errorf("-env %s: exit %d, stdout %q", env, code, out.String())
		}
	}
	missing := filepath.Join(t.TempDir(), "missing.json")
	var out, errb bytes.Buffer
	run([]string{missing}, &out, &errb)
	if !strings.Contains(errb.String(), "no such file") {
		t.Errorf("unreadable file: %q", errb.String())
	}
	params, _, _ := paramnorm.Catalog()
	for _, p := range []string{"user", "store", "metadata", "prompt_cache_key", "safety_identifier", "cache_control"} {
		if params[p].Category != paramnorm.CategoryPassthrough {
			t.Errorf("%s: %q", p, params[p].Category)
		}
	}
}

var updateCatalog = flag.Bool("update", false, "rewrite testdata/catalog.json from -catalog")

// The -catalog output byte for byte: key names (rules-gen.py reads them by
// exact name), tags, order and formatting. It is the file #1716 copies to
// supply-lines/newapi/config/rules-catalog.json; a change here must show up in
// review (go test -run TestCatalogOutputGolden -update).
func TestCatalogOutputGolden(t *testing.T) {
	var out, errb bytes.Buffer
	if code := run([]string{"-catalog"}, &out, &errb); code != 0 {
		t.Fatalf("exit %d: %s", code, errb.String())
	}
	if *updateCatalog {
		if err := os.WriteFile("testdata/catalog.json", out.Bytes(), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	want, err := os.ReadFile("testdata/catalog.json")
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(out.Bytes(), want) {
		t.Error("-catalog output differs from testdata/catalog.json")
	}
}

// A parse failure says why; the env check compares whole names; any character
// a bundle's env cannot carry is a usage error.
func TestParseReasonAndEnvNames(t *testing.T) {
	bad := write(t, "bad.json", `{"schema":1,"version":3,"env":"staging","families":[],"rows":[{"identity":"a","model":"m","params":{"messages":"supported"}}]}`)
	var out, errb bytes.Buffer
	run([]string{bad}, &out, &errb)
	if !strings.Contains(errb.String(), "messages") {
		t.Errorf("parse failure does not say why: %q", errb.String())
	}
	good := write(t, "good.json", `{"schema":1,"version":3,"env":"staging","families":[],"rows":[]}`)
	for _, env := range []string{"stag", "stagingx", "taging", "xstaging", "mainnet"} {
		out.Reset()
		errb.Reset()
		if code := run([]string{"-env", env, good}, &out, &errb); code != 1 || out.Len() != 0 {
			t.Errorf("-env %s on a staging bundle: exit %d, stdout %q", env, code, out.String())
		}
		if !strings.Contains(errb.String(), `"staging"`) {
			t.Errorf("-env %s: message does not name the bundle's env: %q", env, errb.String())
		}
	}
	for _, env := range []string{"a*b", "a!b", "a~b", "stagé", "a\x00b", "A\tB"} {
		out.Reset()
		errb.Reset()
		if code := run([]string{"-env", env, good}, &out, &errb); code != 2 {
			t.Errorf("-env %q: exit %d", env, code)
		}
	}
}
