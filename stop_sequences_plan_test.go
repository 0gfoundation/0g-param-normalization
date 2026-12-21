package paramnorm

import "testing"

// A row whose rules support stop_sequences as sent is served on every
// endpoint, under require_parameters too, whatever the stop beside it: only
// the rename to stop is limited to chat and to lists that can move.
func TestPlan_StopSequencesSupportedIsServed(t *testing.T) {
	rs := mustParse(t, bundle(1, "", `{"identity":"a","model":"m","params":{"stop":"supported","stop_sequences":"supported"}}`))
	row := []RowKey{{Identity: "a", Model: "m", Address: "0x1"}}
	for _, ep := range []Endpoint{EndpointChat, EndpointMessages, EndpointResponses} {
		for _, body := range []string{
			`{"model":"m","stop_sequences":["7"]}`,
			`{"model":"m","stop":["8"],"stop_sequences":["7"]}`,
			`{"model":"m","stop_sequences":[" "]}`,
		} {
			for _, rp := range []bool{false, true} {
				p, err := Plan(rs, []byte(body), ep, row, PlanOptions{RequireParameters: rp})
				if err != nil || !p.Rows[0].Servable {
					t.Errorf("%s %s require %v: not served: %v %+v", ep, body, rp, err, p.Rows[0].Decisions)
				}
			}
		}
	}
}
