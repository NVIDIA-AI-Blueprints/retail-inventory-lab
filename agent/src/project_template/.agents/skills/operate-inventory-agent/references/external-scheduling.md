# External Scheduling

Inventory Agent has no embedded scheduler. Test the exact one-shot command,
then schedule it externally with absolute working-directory and executable
paths.

Example crontab entry:

```cron
0 6 * * * cd /absolute/path/to/repository && /absolute/path/to/inventory-agent exec "Review inventory experiments and report anything requiring attention." >> /absolute/path/to/.inventory-agent/scheduled-runs.log 2>&1
```

Use `flock` or an equivalent lock when overlaps are unsafe. Cron has a minimal
environment, so set required paths explicitly.

For systemd, create a user `Type=oneshot` service with an absolute
`WorkingDirectory` and `ExecStart`, then trigger it with a `.timer` unit.
`Persistent=true` enables catch-up after a missed activation. Inspect runs with
`systemctl --user status` and `journalctl --user`.

A stable `--thread-id` intentionally accumulates conversation context. Omit it
for independent runs. Scheduler success proves only that the process exited,
not that the requested work achieved its goal.
