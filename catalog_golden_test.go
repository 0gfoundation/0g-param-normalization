package paramnorm

import (
	"bytes"
	"encoding/json"
	"flag"
	"os"
	"testing"
)

var updateGolden = flag.Bool("update", false, "rewrite testdata/catalog.json from the catalog")

// catalogEntry is one parameter as rule data sees it: every class with the
// category it is handled by and the translations a rule may pick for it.
type catalogEntry struct {
	Category Category                `json:"category"`
	Classes  map[string]catalogClass `json:"classes,omitempty"`
	Limits   bool                    `json:"limits,omitempty"`
}

type catalogClass struct {
	Category     Category `json:"category"`
	Translations []string `json:"translations,omitempty"`
}

// TestCatalogGolden pins the whole parameter table (design section 3): every
// parameter, value class, per-class category, translation list and limits
// flag. Changing what signed rules can express must show up as a change to
// testdata/catalog.json in review (go test -run TestCatalogGolden -update).
func TestCatalogGolden(t *testing.T) {
	got := map[string]catalogEntry{}
	for name, s := range catalog {
		e := catalogEntry{Category: s.category, Limits: s.limits}
		for _, c := range s.classes {
			if e.Classes == nil {
				e.Classes = map[string]catalogClass{}
			}
			cat, _ := CategoryOfValue(name, c)
			e.Classes[c] = catalogClass{Category: cat, Translations: s.translationsFor(c)}
		}
		got[name] = e
	}
	b, err := json.MarshalIndent(got, "", "  ")
	if err != nil {
		t.Fatal(err)
	}
	b = append(b, '\n')
	if *updateGolden {
		if err := os.WriteFile("testdata/catalog.json", b, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	want, err := os.ReadFile("testdata/catalog.json")
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(b, want) {
		t.Error("the catalog differs from testdata/catalog.json: review the change, then rerun with -update")
	}
}
