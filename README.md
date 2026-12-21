# 0g-param-normalization

Shared request-parameter normalization for 0G inference: one definition of how
each upstream row (model × upstream identity) handles each request parameter and
value, used by every enforcement point.

| Consumer | Handles |
|---|---|
| 0G router | plaintext requests: route around unsupported upstreams, rewrite, reject; encrypted requests: route on their cleartext parameters and the gateway's type signals, never rewrite |
| serving broker | encrypted requests: rewrite after decrypting, inside the TEE |

The E2EE gateway does not use this library: it seals the request and sends the
router type-only signals for the sealed fields it routes on.

## Handling categories

| Category | When | Action |
|---|---|---|
| Translate | An equivalent spelling exists | Rewrite for the target upstream and report it |
| Reject / avoid | Not taking effect makes the caller pay more or breaks what they asked for (thinking off, `stop`, JSON, tool calls, `n`) | Skip upstreams that can't serve it; fail before dispatch if none can |
| Drop and notify | As the catalog judges it, not taking effect costs the caller nothing and breaks nothing they asked for (sampling, `service_tier`, `thinking.display`). A judgment, not a guarantee: a few values kept here can still cost somewhat more or go unheeded (for example `context_management`, whose ignored edits bill the full input past their trigger) | Remove it, serve the request, report it |

Unknown parameters and values are treated as reject / avoid.

## Usage

One entry point does all parameter handling for one upstream row:

```go
res, err := paramnorm.Normalize(
	paramnorm.Request{Body: body, Format: paramnorm.APIFormatOpenAI},
	row, // *paramnorm.Row: the declaration of the row the request goes to
	paramnorm.Options{Translate: paramnorm.On, CapOutput: paramnorm.On},
)
// res.Body: the body to send
// res.Applied: what was changed (for response headers / trace)
// res.Skipped: what a DryRun category would have changed
```

Each category (`Translate`, `Drop`, `CapOutput`) is `Off`, `DryRun` or `On`,
so every enforcement point turns categories on one at a time, and can measure
first. The zero `Options` changes nothing. The order of the steps is fixed
inside the library. Resolving which row a request targets is the caller's job.

Each `Change` names the `Step` that produced it. An error is a `*StepError`
naming the step that failed; a `DryRun` category never fails the request.

`Sanitize` (engine-control fields; independent of the row) and
`AdvertisedSupportedParameters` (what a row lists in `/v1/models`) are the
other entry points.

## Rules

Rules record, per row and per parameter value, one of: supported, rejected,
ignored (accepted, no effect), translate (to a translation defined in this
library), or nothing (unknown: a drop-class value is forwarded as sent, and so is
an output cap, whose fit the row's limits decide; any other is treated as refused). They come from collected
provider capabilities, admission probes and human review. One ignored value
does not avoid a row: `tool_choice` (or `function_call`) `none` in a request
that sends no `tools`, `functions`, search, MCP or `container` parameter and no field the
catalog does not know, where there is nothing to turn off.

The data is JSON (`rules/builtin.json` is compiled in):

```json
{"schema": 1, "version": 2, "env": "mainnet",
 "families": [{"identity": "*", "models": "gpt-5*", "params": {"max_tokens": {"limits": {"min": 16}}}},
              {"identity": "up1", "models": "gpt-5*", "params": {"top_k": "rejected"}}],
 "rows": [{"identity": "up1", "model": "gpt-5.1", "params": {
   "tool_choice": {"auto": "supported", "required": "ignored"},
   "reasoning_effort": {"none": "translate:enable_thinking"},
   "max_tokens": {"limits": {"max": 65536}}}}]}
```

- A row is (upstream identity, model); a row that publishes no identity is
  named by `address` alone.
- A row entry may name an `endpoint` (`chat`, `messages`, `responses`): a
  supply line's conversion layer can make one row serve a parameter on one
  endpoint and not another. `Lookup` / `Limits` take the request's endpoint
  (required; anything else answers unknown); in each row layer the entries
  for every endpoint apply first, then those naming the request's endpoint.
  Families hold for every endpoint. How a conversion layer combines with the
  vendor's capability is computed by the generator that writes the rules
  (one entry per row and endpoint), not by layering in the bundle. A
  lower layer's answer is inherited and cannot be cleared, so when rows share
  (identity, model), each row's final answer goes on its own `address`
  entries.
- Parameters are judged by name, whatever the endpoint: only output-cap
  spellings and tool / tool_choice forms are checked against the request's
  endpoint (another endpoint's spelling is `?`; provider-run tools are
  `hosted` by type name on any endpoint). So a status for a parameter
  that only some endpoints take (`stop` on chat, `stop_sequences` on
  Messages, `text.format` on Responses) belongs on entries naming those
  endpoints: written for every endpoint (a family, or a row entry with no
  `endpoint`), it would also answer a request that sent the parameter on an
  endpoint whose upstream does not take it.
- `ForRow(row, endpoint)` merges a row's families once; Plan asks it for every
  parameter of a request. `RowKey.Valid` tells whether a row rule can be
  written for a key at all (an identity rule data accepts, or with none an
  address it accepts; a model without `*`; visible ASCII): Plan never serves
  a row whose key is invalid, rather than read it as "no rule written yet".
- Families give defaults by model-id pattern (`*` matches any characters);
  `"identity": "*"` families hold on every upstream and apply first. Among
  matching families of one layer the most specific pattern decides (two
  points per literal character, less one per `*`: an exact id beats `id*`,
  which beats `*id*`), so the order they are written in never matters; equally specific ones that disagree are
  joined: `rejected` on either side wins, `supported` with `ignored` gives
  `ignored`, and any other disagreement gives unknown. A row's own rules override families; an optional `address` layer
  overrides those (for a row that publishes an identity, an address rule must
  name it too). Limits layer bound by bound.
  Several `site`s of one row are joined the same way: if any site rejects a
  value the row rejects it, so a drop-class value is never forwarded to a
  site that refuses it. A site without its own rule in a layer inherits the
  row's joined answer from the layer below, not its own: with sg rejecting
  and ca supporting a value for every endpoint, a chat entry where only sg
  supports it still answers rejected; give every site its own rule in the
  layer that changes it. The inherited answer can also be less strict than a
  site's own (an inherited unknown forwards a drop-class value the site
  itself ignores), so the rule matters both ways.
- The parameters, value classes and translations rules may name are a fixed
  table in code (`rules_catalog.go`), down to which translations each value
  may use (`none` can only become a native thinking-off switch). It covers the
  Chat Completions, Anthropic Messages and Responses spellings (`stop_sequences`,
  `text.format`, `reasoning.effort`, ...); `CategoryOf` / `CategoryOfValue`
  give each parameter's handling (request structure such as `messages` or
  `stream` reports `structural`; `IsContainer` names the objects such as
  `reasoning` whose members are judged as `reasoning.effort`), and the passthrough ones (`user`, `store`,
  `metadata`, `prompt_cache_key`, `safety_identifier`, `cache_control`) cannot be named by rules at all. Only the
  thinking-off spellings (`none`, `thinking.type: disabled`, `enable_thinking:
  false`, `chat_template_kwargs.enable_thinking` /
  `chat_template_kwargs.thinking: false`) turn thinking off and may only become
  another off switch, never a level; `thinking.type: between_tools` (thinking
  only between tool calls) is held to the same translation limit but is not
  off, so a thinking budget still counts; `minimal` is the
  lowest level (for rules and for `Normalize` alike); `Normalize` writes it
  as off on a row with only an on / off switch (no level it can write), the
  nearer of the two, and as on where the row cannot write off (a
  `thinking` row whose declared types lack `disabled`) or where another
  switch in the request asks for thinking (`thinking.type` enabled,
  `enable_thinking: true`, …). Anything
  else fails to load, as do duplicate keys, rows, sites and families, keys
  that are not lower-case and any backslash escape, so rule data can never target `messages`, `model`, media,
  engine controls or any other field, and reads the same to a reviewer as to
  the parser. (A translation such as `enable_thinking` does write into the
  engine's thinking switch: that is code in this library, picked by name,
  never a field the data chooses.)
- `Store` serves the rules in force: `NewStore(BuiltinRules(),
  StoreOptions{Env, MinVersion})`, then `Load` a signed bundle (the caller
  supplies the `Verifier`, e.g. EIP-191) or `LoadUnsigned` one it already
  trusts. A loaded bundle replaces the rules in force as a whole (built-in
  family defaults included: a bundle repeats the families it needs). It must
  validate, name the store's `env` (ASCII case aside; a
  staging bundle never loads on mainnet), carry a higher `version` than the
  bundle loaded before it (the bundle in force delivered again, same version
  and same bytes, is a no-op success) and be at least `MinVersion`; on any
  failure the rules in force stay. `Loaded()` tells whether any bundle has
  been loaded since the store was made, so a caller can refuse to enforce
  before the first delivery. The built-in rules (`"env": "any"`) take no part in the
  version check, so a library upgrade never locks out signed bundles, and are
  not served when their version is below `MinVersion`: the store then serves
  nothing (every value unknown) until a bundle at the floor arrives, so a
  restart cannot bring back rules the floor retired. Unknown is handled as
  for a value no rule covers: a drop-class value is forwarded as sent, and
  so is an output cap (its limits decide); any other is refused. The caller keeps `Env`
  and `MinVersion` in trusted configuration, and raises `MinVersion` with a
  library upgrade whose built-in rules must not be replaced by older signed
  bundles. `Ruleset.Hash` is the bundle's
  SHA-256, for logs.
- The built-in rules (`rules/builtin.json`) are the 0G Foundation broker
  rows of publicly listed models, keyed by address with no identity (as the
  router stores broker rows): chat for all five models, `/v1/messages` for
  the three measured there, and a second glm-5.3-flash broker on both (none
  serves `/v1/responses`). A translation written
  here is one the broker performs for its own row (D16) from its release that
  calls `NormalizeWithRules` (v0.4.0 or later); an older broker does not.
  The router judges broker rows only under enforce on a request with
  `require_parameters` (elsewhere it only counts them in its dry run, and
  may take any version first); for that judgement it takes a version that
  adds a translation, or changes what `Plan` counts as served on such a row
  (off wins over a level), only after that broker release, or the value has
  no effect there until then. A Store that holds other rules
  starts from `EmptyRules()`, not from them. The router uses no Store: it
  adds the built-in rows to its supply-line bundle and calls `ParseRules` on
  the result, so its `Ruleset.Hash` is of that merged bundle, not of either
  file. The output cap is one per row: it is
  written on `max_tokens` only (even on a row that rejects the `max_tokens`
  spelling; `thinking.budget_tokens` takes its own limits), and `Limits` answers `max_completion_tokens` /
  `max_output_tokens` from it.
- A container field (`thinking`, `reasoning`, ...) sent as anything but a
  JSON object (or null, which counts as not sent) is unknown and refused.
- `go run github.com/0gfoundation/0g-param-normalization/cmd/rules-check@VERSION
  [-env ENV] FILE...` (a released version that has the command; inside a
  module that already requires one, without `@VERSION`) validates bundles as
  `ParseRules` and, with `-env`, `Store.Load` check them (not the signature,
  which it is not given, nor the version against the one in force or the
  version floor, which only a running Store knows);
  `-catalog` prints the parameter table as JSON (`Catalog()`), so tools that
  generate rules use this table, not a copy.
- `rules/builtin.json` is public: only models already listed in the public
  mainnet `/v1/providers` belong in it.

## Plan

`Plan(rules, body, endpoint, rows, PlanOptions{RequireParameters, RefuseUnknownFields})`
decides, for each candidate row, whether it can serve a request and what is
translated or dropped there, without changing the body:

- `Classify` lists the values the body carries in the catalog's terms (one
  per parameter and value class), per endpoint spelling, leaving out values
  that ask for nothing (null, empty lists for list or presence-judged
  parameters, `logprobs: false`, `n: 1`, ...; a scalar class-valued
  parameter, a cap or a budget sent as `[]` is `?`);
  separately, it lists the fields the catalog does not know.
- `Decide` applies the status x category table in `rules_catalog.go` to each
  value on each row: forward, rewrite (a named translation, to be notified),
  drop (and notify), or avoid the row. Exceptions sit in `Plan`: the
  output cap (its limits decide, D10); on `/v1/messages` a refused
  `tool_choice` "auto" while `parallel_tool_calls` is forwarded (avoided:
  the object cannot be removed); a thinking-mode translation
  (`thinking:adaptive`) avoids the row off `/v1/messages`, and on it the
  request's `thinking.budget_tokens` is forwarded unjudged (it goes with the
  switch; a budget of class `?` keeps its avoid); a level sent beside an off
  the row needs written another way is dropped (off wins, see Apply).
- The output cap follows D10 across the candidates: rows whose cap is below
  the request are avoided while another servable row fits; when none fits, each row
  gets `TruncateTo`, its own cap (refused instead under
  `require_parameters`). A truncated cap, or the row's cap injected when the
  request sent none, must leave `AnswerRoom` (1024) tokens above a thinking
  budget that reaches that row's upstream; a row that cannot is avoided.
- When no row can serve the request, `Plan` returns `*RejectError`
  (`unsupported_parameter`, D11) naming the value that blocked. A row whose
  key cannot name rules (`RowKey.Valid` false: an identity rule data does not
  accept, or no identity and no address it accepts; an empty model or one
  with `*`; text outside visible ASCII) is `RowPlan.InvalidKey`
  and never servable; when every candidate is such a row, `Plan` returns
  `ErrNoValidRows` instead (nothing was judged: not a 400).
- A decision names a parameter, not always where the body carries it:
  `BodyFields(ep, param)` gives the fields to drop or rewrite, and says what
  to keep where fields overlap (Anthropic `tool_choice` holds
  `disable_parallel_tool_use`).

A router in dry-run mode records the plan and routes as before.

## Apply

`Apply(body, endpoint, rowPlan)` carries out one row's plan on the body sent
to that row, so the router and the broker (which rewrites for its own rows,
D16) change bodies the same way:

- it removes the values the row's rules drop, from every field
  `BodyFields` names (on `/v1/messages` a dropped `tool_choice` that still
  carries a forwarded `disable_parallel_tool_use` stays), and writes the
  translations whose result is certain: a level to another level, thinking
  off written as another switch (off only becomes another off), thinking
  asked for written as `enable_thinking: true` (a level other than `none`, a
  switch `true`, or `thinking.type: enabled`, on a row whose upstream has
  only that switch; on only becomes on; a `thinking` object that carries
  anything besides its `type`, such as `display` or a `budget_tokens` the
  row's rules do not write as `thinking_budget`, is
  left as sent, since those would go with it; `adaptive` and
  `between_tools` are not written this way; under `require_parameters`
  `Plan` avoids a row that would write a level as a bare on / off switch); `thinking.type: enabled` as `adaptive` on
  `/v1/messages` (its `budget_tokens` goes with it, reported as dropped); and
  `thinking.budget_tokens` as `thinking_budget`, the same number (together
  with the switch beside it, or both stay as sent; a budget outside the
  limits the rules give, or on a row the plan avoids for its output cap, is not
  moved. Write this rule on `chat` entries only: nothing here checks it, and a
  `/v1/messages` upstream that takes `enabled` wants `budget_tokens` beside it);
  and, on `/v1/chat/completions`, `stop_sequences` as `stop`, the same list (a
  `stop` that is null or `[]` gives way to it, one with the same bytes is kept
  in its place, any other holds; a value
  that is not a string or a list of strings, none blank, stays as sent; under
  `require_parameters` `Plan` avoids the row in both cases. Write this rule only
  where the row's `stop` is supported: nothing here checks it);
- off wins over a level: where the row needs the request's off written as its
  own switch, a level sent beside it (any spelling, whatever the rules say of
  it, also under `require_parameters`) is dropped and reported
  (`Decision.OffWins`), so the row gets what it would get with the off alone.
  Not where the request also asks for thinking with a switch, where an off in
  it is one the row cannot take, or where the off cannot be written; and
  where every off is one the row reads as sent, the level is left to the
  row's rules;
- it leaves as sent: other values no rule covers, avoided values (routing's
  business), the output cap (`TruncateTo`, D10, not applied yet), and any
  translation it does not carry out or whose target the request already sends
  with another value, contradicts elsewhere, or cannot hold
  (`ApplyResult.Skipped`, for the caller to log);
- `ApplyResult.Changes` lists each drop and rewrite as a `Change` with
  `Step: StepRules` (`From` the value's class, `present` for a member a
  translation removed with it; `To` what a rewrite wrote), for
  the caller's notice (D15). With no change, `Body` is the input. Otherwise
  top-level fields keep their order and values' bytes (keys are re-encoded);
  members of a container Apply changed are re-encoded (sorted, duplicates
  merged); a container it only read keeps its bytes. Turning thinking off
  removes the whole `thinking` object, its other members reported dropped.
  A level sent in more than one spelling is not written as another level
  (the spellings would disagree); written as `enable_thinking: true`, each
  spelling a rule translates is removed.
- `thinking:adaptive` applies on `/v1/messages` only, and `stop_sequences` as
  `stop` on `/v1/chat/completions` only; on other endpoints `Plan` avoids a row
  whose rule asks for it.
- `Plan` counts a row with a `Rewrite` decision as able to serve the value;
  `Apply` carries out only the translations above. Any other translation a
  rule names (other budget and level respellings, cap respellings) is not done:
  the value goes as sent and is listed in `Skipped`. The exception is
  `thinking.type: between_tools` to `thinking` (which rule data uses today):
  `Plan` avoids a row whose rule asks for it, since the value would reach a
  row that cannot take it; a request sent to such a row anyway (pinned, or
  a caller that does not route by `Plan`) goes as sent and is not listed in
  `Skipped`, so it shows only as that `Avoid` decision.
- When the plan holds any value of class `?` (a case variant of a field or
  of its container, a value of the wrong type), the body is not touched at
  all: changing only the exact fields would report a value gone or rewritten
  while another spelling of it is still sent. Class `?` also covers values
  that are not spellings (an unknown level such as `"HIGH"`, an unknown tool
  type or `tool_choice` form, another endpoint's cap field), and an unknown
  field under `RefuseUnknownFields`: any of them leaves the body as it came,
  which is what the row gets with no rules. The rewrites not made are listed
  in `Skipped`; the drops not made are not listed.
- Duplicate top-level keys are written once, at the first key's place with
  the last value (as `Classify` reads them).

## NormalizeWithRules

`NormalizeWithRules(req, rules, key, row, opts)` is one row's whole handling,
for the broker's own row (D16) with the rules as the one copy of what the row
can do (K26). With `Options.Rules` on, when `rules` hold something for `key` on the
request's surface (chat for
`APIFormatOpenAI`, messages for `APIFormatAnthropic`):

1. the body is planned on that row alone and `Apply` makes the row's drops
   and translations; nothing is refused (a single row's `RejectError` is not
   an error here: the value goes as sent);
2. the output cap is the smaller of the rules' `max_tokens` limit for the
   row on that surface and `Row.MaxCompletionTokens` (where only one is
   given, that one), clamped and injected as `Normalize` does with the
   `Row`'s: the caller can lower the rules' cap, not raise it;
   `CapFromRules` is false when the `Row`'s is the lower;
3. on a `Row` that writes a graded level (`ReasoningEffortLevels`), for a
   level the rules have a verdict on, the levels are the ones the rules say
   the row supports, so the rules' level reaches the engine as it is; a
   level no rule covers is resolved against the `Row`'s, as before; on a
   `Row` with only an on / off switch a client's `minimal` is written as off,
   even where the rules translate it to a level (with `Translate` on; not where another switch in
   the request asks for thinking, nor where the client set the row's own
   switch: the rules' level then goes as written);
4. `Normalize` runs on the result with the `Row` for everything else (the
   `max_tokens` spelling, how thinking is written for the engine, the request
   profile).

Otherwise it is `Normalize` from the `Row` alone. A body over `MaxRulesBody`
(1 MiB) is not planned (`RulesTooLarge`; the cap and the rules' levels still hold). An
error or a panic in the rules part never fails the request: the body goes to
`Normalize` as it came (`RulesFailed`), with the same cap still in force
(the `Row`'s alone only if finding the row's rules, or reading their cap, is what
failed). With
`Options.Rules` set to `DryRun` the rules part is reported
(`RulesDryRun`, its `RuleChanges` are what it would have done) and the request
is handled as with it off; the zero value is off.
`RulesResult` reports the outcome, the rule changes and whether the cap was
the rules' (and the levels), for the caller's counters. `BuiltinRuleset()` is the built-in
rules, parsed once.

## Constraints

- Standard library only (CI enforces it), so importing it never pulls a
  dependency into the router or the broker (a TEE image).
- Consumers pin a released version.

## Development

```sh
go test ./...
```

## License

Apache-2.0
