# Project Rules & Workflow

## Coordinate Convention
- **World Frame**: NED (North-East-Down)
- **Body Frame**: FRD (Forward-Right-Down)
- Matches UAV industry standard (PX4, ArduPilot, MAVLink) and 6-DOF dynamics $\dot{v} = g e_3 - \frac{T}{m} R e_3$.
- Convert to ENU only at visualization or external simulator boundaries.

## Code Style
- **No comments and no docstrings** in Python source and test files.
- **Self-documenting names**: Use explicit frame/unit suffixes (e.g., `p_ned`, `v_ned`, `omega_body`, `thrust`, `torque`).
- **Strict type hints**: Annotate all function signatures and dataclass fields (`NDArray[np.float64]`, `float`, etc.).
- **Immutable data structures**: Use `@dataclass(frozen=True)` for state, inputs, references, and parameters.

## Quality Gates (Before Every PR)
- `ruff check .` and `ruff format --check .` pass (once `ruff` is installed).
- `pytest` passes with physical and mathematical invariant tests (e.g., $R^T R = I$, $\det(R) = 1$, hovering equilibrium $T = mg$).

## Git & PR Workflow
- **Trunk-Based Development**: `main` must always remain clean and passing.
- **Short-lived branches**: `chore/...`, `feat/...`, `fix/...`, `refactor/...`.
- **Small, single-purpose PRs**: Target 100 - 200 lines per PR. Do not mix dependency changes, refactors, and new features in the same PR.
- **Atomic commits with Conventional Commits**: `chore:`, `feat:`, `fix:`, `refactor:`, `test:`.
- **Merge strategy**: Squash & Merge via GitHub PR.
- **Issue tracking (Hybrid)**: Create a GitHub Issue (with checklist) for milestone/epic-level goals only; link sub-PRs with `Part of #N` and the final PR with `Closes #N`. Skip issues for small chores.
- **Review handoff**: Every PR and review summary must include **What**, **Why**, and **Test**.
- **PR description language**: Write PR descriptions (What / Why / Test) in Korean.
- Wait for user review and approval before merging or starting the next PR.
