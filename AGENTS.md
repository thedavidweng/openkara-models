# openkara-models

- Run `mise run gate` before every push (`hk.pkl` enforces this on `pre-push`).
- Keep this single root `AGENTS.md`; never add `CLAUDE.md`, `GEMINI.md`, `.cursorrules`, `.windsurfrules`, or `.clinerules`.
- Standards baseline: `thedavidweng/home` (`docs/standards.md`).
- ONNX model conversion, ORT runtime packaging, and artifact catalog pipeline for OpenKara (`scripts/`, `catalog/`, `ort/`, `tests/`).
- Key docs: [catalog contract](docs/catalog-contract.md), [runtime contract](docs/runtime-contract.md), [quality gates](docs/quality-gates.md), [spectral-core contract](docs/spectral-core-contract.md).
- Skills (reference only; install project-level via `npx skills add <pkg> -a codex`): `mattpocock/skills` (engineering/review), `emilkowalski/skills` (design/UI/motion), `thedavidweng/skills` (maintenance).
