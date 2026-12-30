param(
    [switch]$AllowDirty,
    [string]$Ref,
    [string]$Server = '',
    [string]$Key = ''
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

# Authoritative server table lives in tools/web/compute_targets.json.
# Bare repository always sits beside the remote worktree as <parent>/dpanel.git.
$python = 'C:\Users\zyx20\anaconda3\envs\myml\python.exe'
$repoRoot = (Resolve-Path $PSScriptRoot).Path
$cfgPath = Join-Path $repoRoot 'tools\web\compute_targets.json'

function ToPosix([string]$path) { return $path -replace '\\', '/' }

Push-Location $repoRoot
try {
    if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
        throw "Python interpreter is missing: $python"
    }
    if (-not (Test-Path -LiteralPath $cfgPath -PathType Leaf)) {
        throw "Server config is missing: $cfgPath"
    }
    $probe = @'
import json, sys
cfg = json.loads(open(sys.argv[1], encoding='utf-8').read())
want = (sys.argv[2] if len(sys.argv) > 2 else '').strip() or str(cfg.get('default_server', ''))
hosts = cfg.get('remote_hosts', [])
match = None
for h in hosts:
    hid = str(h.get('id', ''))
    ssh = str(h.get('ssh', ''))
    if hid == want or (want and (hid.endswith(want) or ssh.endswith('.' + want))):
        match = h
        break
if match is None:
    raise SystemExit('Unknown server: ' + want + ' in ' + sys.argv[1])
print(json.dumps([match['ssh'], match['repo'], match['id']]))
'@
    $info = $probe | & $python - $cfgPath $Server
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to resolve server '$Server' from $cfgPath"
    }
    $hostName, $remoteProject, $resolvedId = ($info | ConvertFrom-Json)
    $remoteGit = (ToPosix ([System.IO.Path]::GetDirectoryName($remoteProject))) + '/dpanel.git'

    $sshArgs = @('-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8', '-o', 'ControlMaster=no', '-o', 'ControlPath=none')
    if ($Key) {
        if (-not (Test-Path -LiteralPath $Key -PathType Leaf)) {
            throw "SSH key is missing: $Key"
        }
        $sshArgs += @('-i', $Key, '-o', 'IdentitiesOnly=yes')
        $env:GIT_SSH_COMMAND = 'ssh -o ControlMaster=no -o ControlPath=none -i "' + (ToPosix $Key) + '" -o IdentitiesOnly=yes'
    }
    else {
        $env:GIT_SSH_COMMAND = 'ssh -o ControlMaster=no -o ControlPath=none'
        # Prefer default SSH config when BatchMode auth succeeds; fall back to ai-deploy_ed25519.
        & ssh @sshArgs $hostName true 2>$null
        if ($LASTEXITCODE -ne 0) {
            $candidate = Join-Path $env:USERPROFILE '.ssh\ai-deploy_ed25519'
            if (Test-Path -LiteralPath $candidate -PathType Leaf) {
                $Key = $candidate
                $sshArgs += @('-i', $Key, '-o', 'IdentitiesOnly=yes')
                $env:GIT_SSH_COMMAND = 'ssh -o ControlMaster=no -o ControlPath=none -i "' + (ToPosix $Key) + '" -o IdentitiesOnly=yes'
            }
        }
    }

    $source = $Ref
    if (-not $source) {
        $source = (& git branch --show-current).Trim()
        if (-not $source) {
            throw 'A named local branch is required unless -Ref is given.'
        }
    }
    if (-not $AllowDirty) {
        $dirty = (& git status --porcelain)
        if ($dirty) {
            throw 'Working tree has uncommitted changes. Commit them first or pass -AllowDirty.'
        }
    }

    Write-Output "Target ${resolvedId}: ${hostName}:${remoteProject} (bare ${remoteGit})"

    # Idempotent: ensures bare repository exists on master.
    & ssh @sshArgs $hostName "mkdir -p '${remoteProject}' && (test -d '${remoteGit}/objects' || git init --bare -b master '${remoteGit}')"
    if ($LASTEXITCODE -ne 0) {
        throw "Bare repository initialization on ${hostName} failed."
    }

    & git push "ssh://${hostName}${remoteGit}" "+${source}:refs/heads/master"
    if ($LASTEXITCODE -ne 0) {
        throw 'Git push to the server failed.'
    }

    $checkout = "git --git-dir='${remoteGit}' --work-tree='${remoteProject}' checkout -f -q master && git --git-dir='${remoteGit}' --work-tree='${remoteProject}' rev-parse --short HEAD"
    $remoteHead = (& ssh @sshArgs $hostName $checkout).Trim()
    if ($LASTEXITCODE -ne 0) {
        throw 'Server worktree checkout failed.'
    }

    Write-Output "Synchronized commit $((& git rev-parse --short $source).Trim()) -> ${hostName}:${remoteProject} (remote HEAD=$remoteHead)"
}
finally {
    Pop-Location
}
