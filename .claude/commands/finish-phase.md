Finalize the current phase. Follow each step exactly.

1. Read `PLAN.md` and identify the current phase and its acceptance criteria.

2. Run the full test suite relevant to the current phase:
   ```
   pytest -v
   ruff check src/ tests/
   mypy src/
   ```
   If any tests fail, fix them before proceeding.

3. Run `git status` and `git diff --stat` to review all changes.

4. Prepare a PR description in the following format:

   **PR title:** `Phase <N>: <phase title>`

   **PR body:**
   - **Summary:** What was implemented in this phase.
   - **Files changed:** List all new and modified files.
   - **Test plan:** List tests added and their results.
   - **Risks / follow-ups:** Any known limitations or deferred work.

5. Present the following to the user:
   - What was implemented
   - Commands run and their results
   - Tests run and their results
   - Proposed PR title and body
   - Exact git commands for merge:
     ```
     git checkout main
     git pull origin main
     git merge --squash phase-<N>-<short-name>
     git commit -m "Phase <N>: <phase title>"
     git push origin main
     git branch -d phase-<N>-<short-name>
     ```

6. After merge is approved and complete:
   - Update the **Current Phase** marker in `PLAN.md` to the next phase.
   - Prefix the completed phase heading in `PLAN.md` with `[DONE]`.

**STOP after presenting results. Do NOT auto-start the next phase or merge without explicit user approval.**
