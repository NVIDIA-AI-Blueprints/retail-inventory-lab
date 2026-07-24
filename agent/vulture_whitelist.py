"""Verified implicit Inventory Agent entry points for Vulture."""

# Protocol and framework callback parameters are fixed by external interfaces.
old_string
new_string
replace_all
exc_type
tb
limit
output_byte_limit
terminal_id
elicitation_id
params

# Pydantic, TypedDict, dataclass, and enum fields are consumed through generated
# schemas, validation, serialization, or value lookup.
rationale
repository_key
researcher_jobs
developer_jobs
blocked_judge_items
plan_markdown
SUBAGENTS
API
CORE
_._value_
terminal
blocked_at
attempt
queued_at
externalKind
icon
relations
origin
bidirectional
bodyOnly
externalReference
indexLink

# ACP, LangChain, DeepAgents, and backend protocol implementations are invoked
# through their registered interfaces rather than direct Python references.
_.on_connect
_.complete_elicitation
_.ext_notification
_.upload_files
_.write_text_file
_.terminal_output
_.create_elicitation
_.ext_method
_.release_terminal
_.wait_for_terminal_exit
_.kill_terminal
_.edit
_.read_text_file
_.awrap_tool_call
_.create_terminal

# Decorators and runtime configuration discover these callbacks and entry
# points without ordinary call sites.
list_experiment_statuses
pytest_sessionfinish
_use_temporary_workspace
_handle_ctrl_c
_handle_ctrl_d
dashboard_page
isolated_git_config
edit_memory_command
acp_command
start_command
stop_command
_._expand_mount_paths
session_open_command
logs_command
config_command
edit_secrets_command
_._validate_opinionated_defaults
exec_command
restart_command
project_status
uninstall_command
install_command
project_clear
project_init
