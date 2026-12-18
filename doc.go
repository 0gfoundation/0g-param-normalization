// Package paramnorm decides, for each request parameter and value, how a given
// upstream row (model × upstream identity) handles it, and rewrites requests
// accordingly.
//
// Every parameter value falls into one of three categories:
//   - translate: an equivalent spelling exists; rewrite it for the target upstream;
//   - reject / avoid: a value that, not taking effect, makes the caller pay
//     more or breaks what they explicitly asked for (thinking off, stop, JSON,
//     tool calls, n); skip upstreams that cannot serve it, and fail before
//     dispatch if none can;
//   - drop and notify: a value that, as the catalog judges it, not taking
//     effect costs the caller nothing and breaks nothing they asked for
//     (sampling, service_tier, thinking.display); remove it and tell the
//     caller. This is a judgment, not a guarantee: a few values kept here can
//     still cost somewhat more or go unheeded (see CategoryDrop).
//
// Two more categories are never judged: passthrough (user, store, metadata,
// prompt_cache_key, safety_identifier, cache_control: forwarded as sent) and
// structural (model, messages, stream, ...: the request itself); a container
// (reasoning, thinking, ...) is judged member by member. Rules for each row
// come from rule bundles (ParseRules, Store) and are applied per value by
// category (rules_catalog.go).
//
// Separately, Sanitize removes engine-control fields (a request chat template,
// template kwargs beyond the thinking switches, a pickled logit processor, a
// LoRA path): a security step that does not depend on the upstream row.
//
// The router (plaintext requests) and the serving broker (encrypted requests,
// after decrypting) import the same version, so the rules are defined once.
// This module depends only on the standard library.
package paramnorm
