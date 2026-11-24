# Deploy on Nebius

Run Arena and your external manager in a Nebius Serverless AI Devlab, with a
Soperator cluster providing Slurm compute for simulation, training, and evaluation.
The Devlab is the development and control environment; Slurm worker allocations
run the larger workloads.

## Before You Start

You need a Nebius project with permission and quota to create both resources,
GPU capacity for the cluster, and an administrator who can add cluster users.
Choose a subnet from which the Devlab can reach the Soperator login endpoint.
Keep the Devlab workspace and experiment artifacts on persistent storage.

On your workstation, follow the [Nebius CLI installation and profile setup](https://docs.nebius.com/cli/install).
Select the project you will use for this deployment:

```bash
nebius version
nebius profile create
nebius profile list
```

Run the infrastructure commands below on that workstation. Run development
commands in the Devlab terminal and administrative Slurm commands on a cluster
login node, as indicated.

## 1. Set Up a Soperator Cluster

Follow [Create a Managed Soperator cluster](https://docs.nebius.com/slurm-soperator/managed-soperator/manage)
in the Nebius console:

1. Open **AI orchestration > Soperator** and choose **Create cluster**.
2. Add the administrator's workstation SSH public key for initial access.
3. Configure login nodes and GPU workers, using your capacity reservation.
4. Choose the partition, node count, and shared storage for your workload.
5. Create the cluster, wait for it to become ready, and copy its login endpoint.

Record the partition, any required Slurm account or QoS, and the cluster working
directory. The Devlab user's key will be created and registered in the next
steps. Nebius IAM access and a Linux user inside Soperator are separate.

See [Connect to login nodes](https://docs.nebius.com/slurm-soperator/clusters/connect)
for administrator access. Keep training and simulation on worker allocations.

## 2. Set Up a Serverless AI Devlab

### Create the Development Environment

Use the [Devlab management guide](https://docs.nebius.com/serverless/devlabs/manage)
and CLI help to find the current code-server template and its required inputs:

```bash
nebius ai devlab template list
nebius ai devlab create --help
```

The following example follows the code-server setup used for this project.
Replace the project and subnet placeholders. Confirm the template, platform,
and preset are available in your project before creating it:

```bash
# Select your project, network, and code-server template.
NEBIUS_PROJECT_ID='project-<id>'
NEBIUS_SUBNET_ID='vpcsubnet-<id>'
DEVLAB_TEMPLATE='vmapptemplate-g00devlab-coder'

# Supply a new template password without recording its value in shell history.
read -r -s -p 'Devlab password: ' DEVLAB_PASSWORD
printf '\n'

nebius ai devlab create \
  --name inventory-arena-devlab \
  --parent-id "$NEBIUS_PROJECT_ID" \
  --subnet-id "$NEBIUS_SUBNET_ID" \
  --template "$DEVLAB_TEMPLATE" \
  --input "password=$DEVLAB_PASSWORD" \
  --platform gpu-l40s-a \
  --preset 1gpu-8vcpu-32gb \
  --disk-size 100Gi

unset DEVLAB_PASSWORD
```

The L40S configuration is an example development machine, not a minimum
requirement. A supported CPU configuration can host Arena when all GPU work is
submitted to Soperator. Use the template's current password/input requirements.

If you have a Nebius shared filesystem, optionally add
`--volume '<filesystem-id>:/workspace:rw'` to the creation command. Verify how
that filesystem maps to the cluster before treating paths as shared; otherwise,
use the project's Slurm transfer workflow. Direct inbound SSH to the Devlab is
optional and requires its own workstation public key and network access. The
managed HTTPS editor does not require `--public`.

Save the returned Devlab ID. Inspect its state and open its managed HTTPS URL:

```bash
nebius ai devlab list
nebius ai devlab get '<devlab-id>'
nebius ai devlab logs '<devlab-id>' --follow
```

### Install Development Dependencies

In the code-server terminal on an Ubuntu-based Devlab, install any missing tools:

```bash
sudo apt-get update
sudo apt-get install -y curl git openssh-client rsync gh
```

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and
[Node.js LTS with npm](https://nodejs.org/en/download), then verify the tools and
install a supported Python version:

```bash
uv --version
node --version
npm --version
npx --version
uv python install 3.11
```

Install your external manager's CLI and editor integration, then sign in.
The code-server workflow can use the Codex extension and device-code sign-in.
An editor extension alone does not provide the CLI needed for developer workers.
For a private GitHub repository, authenticate Git before installing Arena:

```bash
gh auth login
gh auth setup-git
```

### Create the Devlab-to-Cluster SSH Key

In the Devlab terminal, create a dedicated key for Soperator. Keep an existing
key if you already use one; do not overwrite it:

```bash
mkdir -p "$HOME/.ssh"
chmod 700 "$HOME/.ssh"
ssh-keygen -t ed25519 -f "$HOME/.ssh/soperator_ed25519" -C 'inventory-arena-soperator'
cat "$HOME/.ssh/soperator_ed25519.pub"
```

Give the public key to the cluster administrator. The private key stays in the
Devlab. For key-generation details, see [Nebius SSH keys](https://docs.nebius.com/compute/virtual-machines/ssh-keys).
If you protect it with a passphrase, load it into an SSH agent before running
noninteractive agent workflows.

## 3. Add the User to Soperator

On a Soperator login node, the cluster administrator follows
[Manage Soperator users](https://docs.nebius.com/slurm-soperator/users/manage).
Run as `root`, or use `sudo` from an administrator account:

```bash
CLUSTER_USER='your-cluster-username'
soperator-createuser "$CLUSTER_USER"
```

Enter the Devlab public key at the SSH-key prompt. Configure the user's Slurm
account, partition access, and filesystem permissions according to the site.

Back in Devlab, add an entry to `~/.ssh/config`, substituting the cluster endpoint
and new username:

```sshconfig
Host soperator-login
    HostName <cluster-login-endpoint>
    User <cluster-username>
    IdentityFile ~/.ssh/soperator_ed25519
    IdentitiesOnly yes
```

Connect once interactively and verify the host fingerprint with the administrator.
Exit that session, then confirm noninteractive access and scheduler visibility:

```bash
ssh soperator-login
# After leaving the interactive session:
ssh -o BatchMode=yes soperator-login sinfo
```

This verifies login access. A successful GPU allocation and workload probe are
separate checks when setting up the project's Slurm execution workflow.

## 4. Continue With the Arena Quickstart

From the Devlab, follow [Get started with Arena](../../docs/arena/getting-started.md#install)
to install the CLI, configure the developer and judge agents and their secrets,
and initialize a project. The default judge runs the Codex ACP adapter with
`OPENAI_API_KEY`.
For the browser editor, set this before running the configuration commands:

```bash
export EDITOR='code-server -rw'
```

Open the initialized project folder in code-server before starting the manager.
If the template already occupies Arena's default port, choose another local
`api.port` with `inventory-arena edit config`, and use the same port in the
manager's MCP configuration. Start Arena from the project and open its Dashboard
through code-server's private port preview. See [Dashboard access](../../docs/arena/operations.md#dashboard-access).

Continue with [Run experiments](../../docs/arena/experiments.md). For Slurm execution,
follow [Configure Slurm connections](../../docs/arena/slurm.md) and give your manager
the setup prompt using `soperator-login` as the SSH alias. The developer verifies
the cluster and records its settings before scaling up experiments.
