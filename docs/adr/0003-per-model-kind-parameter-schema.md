# Generation parameters are declared per Model Kind as a schema, not a typed struct

`generate` used to take a typed `GenOverrides` struct whose 14 fields were all OmniVoice-specific. With a second model arriving, each Model Kind now declares a parameter **schema** (id, type, range, step, default); the command receives a generic parameter map and hands it to the active engine, and the UI renders controls from the schema and persists values per Model Kind.

## Considered Options

- **Keep the typed struct and add Higgs fields** — rejected: every new model would grow a shared struct and the UI would have to know which fields apply to which model.
- **Hide OmniVoice-only sliders when Higgs is active** — rejected by the product owner: each model should get its own dedicated configuration instead of a shared panel with holes.

## Consequences

- OmniVoice's schema must reproduce today's 14 controls exactly (same ids, ranges, clamping); this is protected by a byte-identical regression check.
- Parameter labels live in i18n resources keyed by parameter id; Rust carries only ids and ranges.
