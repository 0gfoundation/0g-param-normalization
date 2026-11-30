// Command rules-check validates rule bundles against this library's
// parameter table, and prints that table for tools that generate rules.
//
//	rules-check [-env ENV] FILE...   validate bundles (flags before the files)
//	rules-check -catalog             print the parameter table as JSON
//
// A bundle passes when ParseRules accepts it and, with -env, it names ENV
// (case-insensitive), as Store.Load requires: a bundle for "any" (the
// compiled-in rules) passes only without -env, since a Store loads it only as
// its initial bundle. What only a running Store knows is not checked: the
// version against the one in force and the store's minimum version. It
// exits 1 if any bundle fails or cannot be read, or the catalog cannot be
// written; 2 on a usage error.
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"strings"

	paramnorm "github.com/0gfoundation/0g-param-normalization"
)

func main() {
	os.Exit(run(os.Args[1:], os.Stdout, os.Stderr))
}

func run(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("rules-check", flag.ContinueOnError)
	fs.SetOutput(stderr)
	env := fs.String("env", "", "require each bundle to be for this environment")
	catalog := fs.Bool("catalog", false, "print the parameter table as JSON and exit")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	if e := strings.ToLower(*env); e != "" && (e == paramnorm.EnvAny || !validEnv(e)) {
		// No Store has env "any" (it is the compiled-in rules' marker) or a
		// name a bundle cannot carry.
		fmt.Fprintf(stderr, "rules-check: -env %q: want an environment name such as staging or mainnet\n", *env)
		return 2
	}
	if *catalog {
		if fs.NArg() > 0 {
			fmt.Fprintln(stderr, "rules-check: -catalog takes no files")
			return 2
		}
		params, structural, containers := paramnorm.Catalog()
		out := map[string]any{"params": params, "structural": structural, "containers": containers}
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		if err := enc.Encode(out); err != nil {
			fmt.Fprintln(stderr, "rules-check:", err)
			return 1
		}
		return 0
	}
	if fs.NArg() == 0 {
		fmt.Fprintln(stderr, "usage: rules-check [-env ENV] FILE... | rules-check -catalog")
		return 2
	}
	failed := false
	for _, path := range fs.Args() {
		data, err := os.ReadFile(path)
		if err != nil {
			fmt.Fprintf(stderr, "%s: %v\n", path, err)
			failed = true
			continue
		}
		rs, err := paramnorm.ParseRules(data)
		if err != nil {
			fmt.Fprintf(stderr, "%s: %v\n", path, err)
			failed = true
			continue
		}
		if want := strings.ToLower(*env); want != "" && rs.Env() != want { // rs.Env() is lower-cased by ParseRules
			fmt.Fprintf(stderr, "%s: bundle is for %q, want %q\n", path, rs.Env(), want)
			failed = true
			continue
		}
		fmt.Fprintf(stdout, "%s: ok version %d env %s sha256 %s\n", path, rs.Version(), rs.Env(), rs.Hash())
	}
	if failed {
		return 1
	}
	return 0
}

// validEnv is the spelling a bundle's env may take (ParseRules: ASCII
// letters, digits, . _ -).
func validEnv(e string) bool {
	for i := 0; i < len(e); i++ {
		c := e[i]
		if !(c >= 'a' && c <= 'z' || c >= '0' && c <= '9' || c == '.' || c == '_' || c == '-') {
			return false
		}
	}
	return true
}
