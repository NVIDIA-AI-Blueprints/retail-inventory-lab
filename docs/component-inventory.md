# Component inventory

[`COMPONENTS.md`](../COMPONENTS.md) lists NVIDIA and third-party components for
release review. Generate it from the repository root:

```bash
uv run --no-project python .github/scripts/scan_components.py
```

The scanner uses Python's standard library and reads package metadata over HTTPS.
It does not install dependencies or execute third-party packages. It includes all
external entries in `uv.lock`, preserving alternate versions, optional extras,
development dependencies, and platform-specific packages. The output uses the
bp-legal section order and linked component/license bullets.

Browser CDN libraries and npm ACP adapters are discovered in `agent/src` even
though they have no `package.json`. Floating selectors are resolved for component
links; their current resolution is not a release pin. The small catalog at
[`.github/component-sources.toml`](../.github/component-sources.toml) records
models and externally installed tools that manifests cannot describe. Update it
when changing these integrations.

For reviewed Python licenses missing from PyPI metadata, add a `[[python-license]]`
record with `name`, exact locked `version`, `license`, and `evidence` URL to the
same catalog. Overrides replace the generated license and evidence for that
version only; review them again when upgrading the package.

The GitHub Action runs only on pushes to `main`. It saves the generated
inventory as a downloadable artifact and commits changes to unprotected branches
using `GITHUB_TOKEN`. On protected branches, including `main`, include inventory
updates in an ordinary PR. The workflow does not bypass branch protection or file
OSRB requests.

Before submitting for review:

1. Generate the inventory from the intended release code and compare its package
   versions with the nSpect scan of that code.
2. Resolve `Unknown` licenses.
3. Reconcile components with the nSpect/SBOM for the actual release artifacts.
   This file is not an exhaustive SBOM: bundled native libraries, OS packages,
   npm transitive dependencies, externally installed agents, and user-selected
   models need separate review. Custom CUDA wheels may have additional licenses.
4. Record actual use, modifications, distribution, required notices, and existing
   OSRB approvals. Registry license declarations alone do not establish approval
   or self-checkout eligibility. Preserve compound license expressions.
5. Use the component names, versions, URLs, licenses, and evidence links in the
   applicable OSRB and Legal templates. Follow the current requirements assigned
   to the program; this inventory does not replace security gates or Legal sign-off.

Validate changes to the generator:

```bash
uv run --no-project python -m unittest discover -s .github/scripts -p 'test_*.py'
uv run --no-sync ruff check .github/scripts
```
