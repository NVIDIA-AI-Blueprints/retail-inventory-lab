# Malware scanning

Run **Actions → Pulse Malware Scan → Run workflow**, selecting the branch or
release tag to scan. The workflow submits that commit to NVIDIA Pulse using
the shared `arc-runners-org-nvidia-ai-bp-1-gpu` runner pool.

The runner needs Docker, curl, jq, and access to the Pulse production backend.
Configure these GitHub Actions secrets before scanning:

- `NGC_API_KEY`: access to the Pulse scanner image in NVCR.
- `SSA_CLIENT_ID` and `SSA_CLIENT_SECRET`: Starfleet credentials approved for
  `nspect.verify`, `pms.read.malware`, and `pms.scan.sourcecode`, with access to
  the `github-first` tenant.

Follow the [Pulse onboarding instructions](https://gitlab-master.nvidia.com/pstooling/pulse-group/pulse-malware-scanner-cli#onboarding).
The scanner image must support `source-code-scan`.

The job waits for a clean result and fails on connectivity, authentication,
timeout, failed scans, or malicious/suspicious findings. Available reports are
saved as workflow artifacts. Confirm the result is reflected in nSpect for
`NSPECT-EJHT-9U0N` before closing the PLC malware task.
