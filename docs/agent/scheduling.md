# Scheduling Inventory Lab Assistant Runs

Use the one-shot `exec` frontend for unattended agent runs. The command starts
the application, runs one prompt, prints the final response, and closes its
resources before exiting.

Run the command manually before scheduling it:

```bash
cd /srv/retail-inventory-lab
/home/alice/.local/bin/uv run \
  --project /srv/retail-inventory-lab/agent \
  inventory-lab-assistant exec \
  "Review inventory experiments and report anything requiring attention."
```

Replace the example user, repository, and executable paths throughout this
guide. Use absolute paths in schedulers because their environment is smaller
than an interactive shell environment.

## Runtime Context

The process working directory becomes the assistant workspace. Set it to the
repository or worktree the agent should inspect and modify. Prefer
`uv run --project /absolute/path/to/agent` over `uv run --directory agent`:
`--project` selects the Python project without changing the working directory.

The CLI loads assistant configuration from
`~/.inventory-lab-assistant/config.yaml` and secrets from
`~/.inventory-lab-assistant/.env` by default. Set `AGENT_ROOT`, `AGENT_CONFIG`,
or `AGENT_ENV_FILE` explicitly when the scheduler runs under a different user
or should use isolated state.

Omitting `--thread-id` creates a new conversation. To continue one scheduled
conversation across runs, supply a stable identifier:

```bash
inventory-lab-assistant exec \
  --thread-id daily-inventory-review \
  "Continue the daily inventory review."
```

Use a stable thread only when accumulated conversation context is intentional.

## cron

Edit the current user's crontab:

```bash
crontab -e
```

The following runs every day at 06:00 in the cron daemon's local timezone:

```cron
SHELL=/bin/sh
HOME=/home/alice
PATH=/home/alice/.local/bin:/usr/local/bin:/usr/bin:/bin

0 6 * * * cd /srv/retail-inventory-lab && /home/alice/.local/bin/uv run --project /srv/retail-inventory-lab/agent inventory-lab-assistant exec "Review inventory experiments and report anything requiring attention." >> /home/alice/.inventory-lab-assistant/scheduled-runs.log 2>&1
```

Cron can start a second run while the first is still active. On Linux, use
`flock` when overlapping runs are undesirable:

```cron
0 6 * * * /usr/bin/flock -n /home/alice/.inventory-lab-assistant/daily-review.lock /bin/sh -c 'cd /srv/retail-inventory-lab && exec /home/alice/.local/bin/uv run --project /srv/retail-inventory-lab/agent inventory-lab-assistant exec "Review inventory experiments and report anything requiring attention."' >> /home/alice/.inventory-lab-assistant/scheduled-runs.log 2>&1
```

Verify the installed entry and inspect its output:

```bash
crontab -l
tail -f ~/.inventory-lab-assistant/scheduled-runs.log
```

## systemd Timers

On Linux systems using systemd, a timer plus a oneshot service provides better
logging, missed-run handling, status inspection, and overlap protection than a
traditional cron entry.

Create `~/.config/systemd/user/inventory-lab-daily.service`:

```ini
[Unit]
Description=Run the daily Inventory Lab Assistant review
Wants=network-online.target
After=network-online.target

[Service]
Type=oneshot
WorkingDirectory=/srv/retail-inventory-lab
Environment=HOME=/home/alice
Environment=AGENT_ROOT=/home/alice/.inventory-lab-assistant
ExecStart=/home/alice/.local/bin/uv run --project /srv/retail-inventory-lab/agent inventory-lab-assistant exec Review inventory experiments and report anything requiring attention.
TimeoutStartSec=infinity
```

Create `~/.config/systemd/user/inventory-lab-daily.timer`:

```ini
[Unit]
Description=Schedule the daily Inventory Lab Assistant review

[Timer]
OnCalendar=*-*-* 06:00:00
Persistent=true
RandomizedDelaySec=5m
Unit=inventory-lab-daily.service

[Install]
WantedBy=timers.target
```

`Persistent=true` causes one catch-up activation when an `OnCalendar` run was
missed while the timer was inactive. `RandomizedDelaySec` spreads scheduled
load. A timer does not start another instance of the same service while that
service is already active.

Validate and enable the user units:

```bash
systemd-analyze calendar '*-*-* 06:00:00'
systemd-analyze --user verify \
  ~/.config/systemd/user/inventory-lab-daily.service \
  ~/.config/systemd/user/inventory-lab-daily.timer
systemctl --user daemon-reload
systemctl --user enable --now inventory-lab-daily.timer
```

Test and inspect the schedule:

```bash
systemctl --user start inventory-lab-daily.service
systemctl --user status inventory-lab-daily.service
systemctl --user list-timers inventory-lab-daily.timer
journalctl --user -u inventory-lab-daily.service -f
```

User timers normally depend on the user's systemd manager. To run them while
the user is logged out, an administrator may enable lingering:

```bash
sudo loginctl enable-linger alice
```

For a machine-wide deployment, install equivalent units under
`/etc/systemd/system/`, add `User=` and `Group=` to the service, and manage them
with system-level `systemctl` commands instead of `systemctl --user`.

## Operational Guidance

- Run scheduled agents as a dedicated, least-privileged user.
- Protect configuration and secret files with restrictive permissions.
- Use a narrowly scoped prompt with explicit expected outputs and boundaries.
- Monitor exit status and logs; scheduler success only means the command exited
  successfully, not that every requested task achieved its goal.
- Run schedules from the intended repository when they need isolated checkpoints
  or registry records. Use separate `AGENT_ROOT` values for isolated credentials.
- Test the exact scheduled command manually from its configured working
  directory before enabling automation.

## systemd References

- [systemd timer units](https://www.freedesktop.org/software/systemd/man/latest/systemd.timer.html)
- [systemd service units](https://www.freedesktop.org/software/systemd/man/latest/systemd.service.html)
- [systemd calendar expressions](https://www.freedesktop.org/software/systemd/man/latest/systemd.time.html)
