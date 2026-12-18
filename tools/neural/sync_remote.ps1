param(
    [switch]$AllowDirty,
    [string]$Ref = '',
    [string]$HostName = 'ps@192.168.3.58',
    [string]$RemoteProject = '/mnt/sda/zyx/Dpanel',
    [string]$RemoteGit = '/mnt/sda/zyx/dpanel.git',
    [string]$Key = ''
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

function ToPosix([string]$path) { return $path -replace '\\', '/' }

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
Push-Location $repoRoot
try {
    if (-not $Key) {
        $candidate = Join-Path $env:USERPROFILE '.ssh\ai-deploy_ed25519'
        if (Test-Path -LiteralPath $candidate -PathType Leaf) { $Key = $candidate }
    }
    $sshArgs = @()
    if ($Key) {
        if (-not (Test-Path -LiteralPath $Key -PathType Leaf)) { throw "SSH key is missing: $Key" }
        $sshArgs = @('-i', $Key, '-o', 'IdentitiesOnly=yes')
        $env:GIT_SSH_COMMAND = 'ssh -i "' + (ToPosix $Key) + '" -o IdentitiesOnly=yes'
    }

    $source = $Ref
    if (-not $source) {
        $source = (& git branch --show-current).Trim()
        if (-not $source) { throw 'A named local branch is required unless -Ref is given.' }
    }
    if (-not $AllowDirty) {
        $dirty = (& git status --porcelain)
        if ($dirty) { throw 'Working tree has uncommitted changes. Commit them first or pass -AllowDirty.' }
    }

    Write-Output "Syncing $source -> ${HostName}:${RemoteProject} (bare ${RemoteGit})"
    & ssh @sshArgs $HostName "mkdir -p '${RemoteProject}' && git init --bare -b master '${RemoteGit}'"
    if ($LASTEXITCODE -ne 0) { throw "Failed to initialize bare repository on ${HostName}." }

    & git push "ssh://${HostName}${RemoteGit}" "${source}:master"
    if ($LASTEXITCODE -ne 0) { throw 'Git push to server failed.' }

    & ssh @sshArgs $HostName "git --git-dir='${RemoteGit}' --work-tree='${RemoteProject}' checkout -f master"
    if ($LASTEXITCODE -ne 0) { throw 'Server worktree checkout failed.' }

    Write-Output "Synchronized commit $((& git rev-parse --short $source).Trim()) to ${HostName}:${RemoteProject}"
}
finally {
    Pop-Location
}
