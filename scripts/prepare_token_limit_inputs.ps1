[CmdletBinding()]
param(
    [switch]$DryRun,
    [switch]$Prepare
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

function Assert-WindowsPowerShellDesktop {
    param(
        [string]$Edition = $PSVersionTable.PSEdition,
        [int]$Major = $PSVersionTable.PSVersion.Major
    )

    # The preparer relies on .NET Framework APIs, for example
    # Directory.CreateDirectory(string, DirectorySecurity), that PowerShell 7 on
    # .NET does not provide. Under pwsh a DryRun could pass while Prepare would
    # fail halfway, so refuse before anything is read, locked or created.
    if ($Edition -ne 'Desktop' -or $Major -ne 5) {
        throw 'WINDOWS_POWERSHELL_5_1_REQUIRED'
    }
}

function Use-InboxPowerShellModules {
    param([Parameter(Mandatory)][string]$ScriptPath)

    # Every command this script calls must come from Windows PowerShell itself.
    # Commands such as Get-Acl and Get-FileHash are autoloaded through
    # PSModulePath, which a PowerShell 7 parent passes on with its own module
    # directories, and which includes user-writable module directories. A
    # module found there first would replace the ACL and hash checks. The
    # module path is pinned to the in-box directory, the in-box modules are
    # imported by full path, and every command name in this script is then
    # resolved and must belong to them.
    $inbox = [IO.Path]::GetFullPath([IO.Path]::Combine($PSHOME, 'Modules'))
    $env:PSModulePath = $inbox
    foreach ($name in @('Microsoft.PowerShell.Management', 'Microsoft.PowerShell.Utility', 'Microsoft.PowerShell.Security')) {
        Import-Module -Name ([IO.Path]::Combine($inbox, $name, "$name.psd1")) -Force -ErrorAction Stop
    }
    $tokens = $null
    $parseErrors = $null
    $ast = [System.Management.Automation.Language.Parser]::ParseFile($ScriptPath, [ref]$tokens, [ref]$parseErrors)
    if ($parseErrors.Count -ne 0) { throw 'POWERSHELL_MODULE_UNTRUSTED' }
    $ownFunctions = @($ast.FindAll({
        param($node) $node -is [System.Management.Automation.Language.FunctionDefinitionAst]
    }, $true) | ForEach-Object { $_.Name })
    $commandNames = @($ast.FindAll({
        param($node) $node -is [System.Management.Automation.Language.CommandAst]
    }, $true) | ForEach-Object { $_.GetCommandName() } | Where-Object { $_ -and $_ -notin $ownFunctions } | Sort-Object -Unique)
    # The in-box Management, Utility and Security modules report $PSHOME itself
    # as their module base; other in-box modules live under $PSHOME\Modules.
    $psHomeBase = [IO.Path]::GetFullPath($PSHOME).TrimEnd('\')
    $inboxPrefix = $inbox.TrimEnd('\') + '\'
    foreach ($commandName in $commandNames) {
        $command = Get-Command -Name $commandName -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($null -ne $command -and $command.CommandType -eq 'Alias') { $command = $command.ResolvedCommand }
        if ($null -eq $command) { throw 'POWERSHELL_MODULE_UNTRUSTED' }
        $core = $command.CommandType -eq 'Cmdlet' -and $command.ModuleName -eq 'Microsoft.PowerShell.Core'
        $inboxModule = $false
        if ($null -ne $command.Module -and -not [string]::IsNullOrEmpty($command.Module.ModuleBase)) {
            $base = [IO.Path]::GetFullPath($command.Module.ModuleBase).TrimEnd('\')
            $inboxModule = $base.Equals($psHomeBase, [StringComparison]::OrdinalIgnoreCase) -or
                ($base + '\').StartsWith($inboxPrefix, [StringComparison]::OrdinalIgnoreCase)
        }
        if (-not ($core -or $inboxModule)) { throw 'POWERSHELL_MODULE_UNTRUSTED' }
    }
}

Assert-WindowsPowerShellDesktop
Use-InboxPowerShellModules -ScriptPath $PSCommandPath

if ($DryRun.IsPresent -eq $Prepare.IsPresent) {
    throw 'Specify exactly one mode: -DryRun or -Prepare.'
}

$script:CurrentPhase = 'PREFLIGHT'
$script:PythonInvoked = $false
$script:PythonCompleted = $false
$script:PythonExitCode = $null
$script:PythonFailureRecord = $null
$script:PythonProtocolError = $false
$script:PythonExitMismatch = $false
$script:PythonResultSeen = $false
$script:StagePath = $null
$script:StageOwnedByThisRun = $false
$script:InputsPath = $null
$script:PublishedByThisRun = $false
$script:ProvenanceTempPath = $null
$script:ProvenanceFinalPath = $null
$script:ProvenancePublishedByThisRun = $false
$script:PreparationRecordPath = $null
$script:PreparationRecord = $null
$script:PreparationRecordOwnedByThisRun = $false
$script:PreparationLockStream = $null

function Write-Phase {
    param(
        [Parameter(Mandatory)][string]$Name,
        [Parameter(Mandatory)][ValidateSet('START', 'PASS', 'SKIP')][string]$State
    )

    $script:CurrentPhase = $Name
    Write-Host ("[{0}] {1}" -f $Name, $State)
}

function Get-EvaluationRoot {
    $localAppData = [Environment]::GetEnvironmentVariable('LOCALAPPDATA')
    if (-not [string]::IsNullOrWhiteSpace($localAppData)) {
        $basePath = $localAppData
    }
    else {
        $profile = [Environment]::GetFolderPath([Environment+SpecialFolder]::UserProfile)
        if ([string]::IsNullOrWhiteSpace($profile)) {
            throw 'USER_PROFILE_UNAVAILABLE'
        }
        $basePath = Join-Path $profile 'AppData\Local'
    }
    return [IO.Path]::GetFullPath((Join-Path $basePath 'LogPilotEvaluation'))
}

function Assert-NoReparsePointInPath {
    param([Parameter(Mandatory)][string]$Path)

    $current = [IO.Path]::GetFullPath($Path)
    while ($current) {
        if (Test-Path -LiteralPath $current) {
            $item = Get-Item -LiteralPath $current -Force
            if (($item.Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0) {
                throw 'REPARSE_POINT_DETECTED'
            }
        }
        $parent = [IO.Directory]::GetParent($current)
        if ($null -eq $parent) { break }
        $current = $parent.FullName
    }
}

function Get-TrustedAclSids {
    $currentSid = [Security.Principal.WindowsIdentity]::GetCurrent().User.Value
    if ([string]::IsNullOrWhiteSpace($currentSid)) { throw 'ACL_CURRENT_USER_UNAVAILABLE' }
    return @($currentSid, 'S-1-5-18', 'S-1-5-32-544')
}

function New-RestrictedDirectorySecurity {
    # Protected DACL with exactly three explicit FullControl ACEs that every
    # child inherits (ContainerInherit|ObjectInherit, no propagation flags).
    # This is the same policy the token-limit runner verifies before any use.
    $security = New-Object System.Security.AccessControl.DirectorySecurity
    $security.SetAccessRuleProtection($true, $false)
    $inheritance = [Security.AccessControl.InheritanceFlags]'ContainerInherit, ObjectInherit'
    foreach ($sid in Get-TrustedAclSids) {
        $rule = New-Object System.Security.AccessControl.FileSystemAccessRule(
            (New-Object System.Security.Principal.SecurityIdentifier($sid)),
            [Security.AccessControl.FileSystemRights]::FullControl,
            $inheritance,
            [Security.AccessControl.PropagationFlags]::None,
            [Security.AccessControl.AccessControlType]::Allow
        )
        $security.AddAccessRule($rule)
    }
    return $security
}

function New-RestrictedDirectory {
    param([Parameter(Mandatory)][string]$Path)

    if ([IO.Directory]::Exists($Path) -or [IO.File]::Exists($Path)) { throw 'RESTRICTED_DIRECTORY_COLLISION' }
    # Directory.CreateDirectory(string, DirectorySecurity) is the .NET Framework
    # API: the DACL is applied atomically at creation, with no inherited window.
    [void][IO.Directory]::CreateDirectory($Path, (New-RestrictedDirectorySecurity))
    Assert-NoReparsePointInPath -Path $Path
    Assert-ExpectedAcl -Path $Path -Kind Directory
}

function Assert-ExpectedAcl {
    param(
        [Parameter(Mandatory)][string]$Path,
        [ValidateSet('Directory', 'File')][string]$Kind
    )

    # Directories: protected DACL, three explicit Allow/FullControl ACEs with
    # ContainerInherit|ObjectInherit and no propagation flags.
    # Files: unprotected DACL holding exactly those three ACEs, all inherited.
    # Owners must be trusted: an owner implicitly holds WRITE_DAC.
    $item = Get-Item -LiteralPath $Path -Force
    $isDirectory = [bool]$item.PSIsContainer
    if ([string]::IsNullOrEmpty($Kind)) {
        if ($isDirectory) { $Kind = 'Directory' } else { $Kind = 'File' }
    }
    if (($Kind -eq 'Directory') -ne $isDirectory) { throw 'ACL_OBJECT_TYPE_MISMATCH' }

    $acl = Get-Acl -LiteralPath $Path
    $expectedSids = @(Get-TrustedAclSids | Sort-Object -Unique)
    $owner = $acl.GetOwner([Security.Principal.SecurityIdentifier])
    if ($null -eq $owner -or $expectedSids -notcontains $owner.Value) { throw 'ACL_UNTRUSTED_OWNER' }
    if ($Kind -eq 'Directory' -and -not $acl.AreAccessRulesProtected) { throw 'ACL_INHERITANCE_ENABLED' }
    if ($Kind -eq 'File' -and $acl.AreAccessRulesProtected) { throw 'ACL_FILE_INHERITANCE_DISABLED' }

    $fullControl = [int64][Security.AccessControl.FileSystemRights]::FullControl
    $directoryFlags = [Security.AccessControl.InheritanceFlags]'ContainerInherit, ObjectInherit'
    $rules = @($acl.GetAccessRules($true, $true, [Security.Principal.SecurityIdentifier]))
    if ($rules.Count -ne 3) { throw 'ACL_ACE_COUNT_MISMATCH' }

    $actualSids = @()
    foreach ($rule in $rules) {
        $actualSids += ([Security.Principal.SecurityIdentifier]$rule.IdentityReference).Value
        if ($rule.AccessControlType -ne [Security.AccessControl.AccessControlType]::Allow) {
            throw 'ACL_UNEXPECTED_ACCESS_TYPE'
        }
        if ([int64]$rule.FileSystemRights -ne $fullControl) {
            throw 'ACL_UNEXPECTED_RIGHTS'
        }
        if ($rule.PropagationFlags -ne [Security.AccessControl.PropagationFlags]::None) {
            throw 'ACL_UNEXPECTED_PROPAGATION'
        }
        if ($Kind -eq 'Directory') {
            if ($rule.IsInherited -or $rule.InheritanceFlags -ne $directoryFlags) {
                throw 'ACL_UNEXPECTED_INHERITANCE'
            }
        }
        elseif (-not $rule.IsInherited -or $rule.InheritanceFlags -ne [Security.AccessControl.InheritanceFlags]::None) {
            throw 'ACL_UNEXPECTED_INHERITANCE'
        }
    }

    $actual = @($actualSids | Sort-Object -Unique)
    if ($actual.Count -ne 3 -or ($actual -join ',') -ne ($expectedSids -join ',')) {
        throw 'ACL_UNEXPECTED_PRINCIPAL'
    }
}

function Enter-PreparationLock {
    param([Parameter(Mandatory)][string]$Path)

    if (Test-Path -LiteralPath $Path) {
        Assert-NoReparsePointInPath -Path $Path
        Assert-ExpectedAcl -Path $Path -Kind File
    }
    try {
        $stream = [IO.File]::Open(
            $Path,
            [IO.FileMode]::OpenOrCreate,
            [IO.FileAccess]::ReadWrite,
            [IO.FileShare]::None
        )
    }
    catch {
        throw 'PREPARATION_LOCK_BUSY_OR_UNAVAILABLE'
    }
    try {
        Assert-NoReparsePointInPath -Path $Path
        Assert-ExpectedAcl -Path $Path -Kind File
        return $stream
    }
    catch {
        $stream.Dispose()
        throw
    }
}

function Assert-PreparationPayload {
    param(
        [Parameter(Mandatory)]$PythonResult,
        [Parameter(Mandatory)][string]$ManifestPath
    )

    try {
        $manifest = Get-Content -LiteralPath $ManifestPath -Raw -Encoding UTF8 | ConvertFrom-Json -ErrorAction Stop
    }
    catch {
        throw 'PREPARATION_MANIFEST_INVALID'
    }
    $manifestFields = @(
        'code_sha256', 'derivation', 'evidence_validation', 'excluded_original_comparison_sha256',
        'generated_at_utc', 'original_comparison_csv_copied', 'preparation_id', 'prepared_input_sha256',
        'prepared_input_sizes_bytes', 'raw_response_archive', 'raw_response_archive_copied',
        'schema_version', 'source_sha256', 'source_sizes_bytes', 'status'
    ) | Sort-Object
    $actualManifestFields = @($manifest.PSObject.Properties.Name | Sort-Object)
    if (($actualManifestFields -join ',') -ne ($manifestFields -join ',') -or
        $manifest.schema_version -ne 1 -or $manifest.status -ne 'READY_TO_COMMIT' -or
        $manifest.preparation_id -notmatch '^[0-9a-f]{32}$' -or
        $manifest.preparation_id -ne $PythonResult.preparation_record.preparation_id -or
        $manifest.preparation_id -ne $PythonResult.manifest.preparation_id -or
        $manifest.generated_at_utc -isnot [string]) {
        throw 'PREPARATION_MANIFEST_INVALID'
    }
    $inputNames = @(
        'HDFS.log', 'block_ids.txt', 'failed_attempt_diagnostics.csv', 'llm_explanations.json',
        'retry_results.json', 'selected_blocks.csv', 'success_vs_failure_comparison.csv', 'test_predictions.csv'
    ) | Sort-Object
    $hashNames = @($manifest.prepared_input_sha256.PSObject.Properties.Name | Sort-Object)
    $sizeNames = @($manifest.prepared_input_sizes_bytes.PSObject.Properties.Name | Sort-Object)
    if (($hashNames -join ',') -ne ($inputNames -join ',') -or
        ($sizeNames -join ',') -ne ($inputNames -join ',') -or
        $PythonResult.manifest_sha256 -notmatch '^[0-9a-f]{64}$' -or
        (Get-FileHash -LiteralPath $ManifestPath -Algorithm SHA256).Hash.ToLowerInvariant() -ne $PythonResult.manifest_sha256) {
        throw 'PREPARATION_MANIFEST_INVALID'
    }
    $record = $PythonResult.preparation_record
    $recordFields = @('generated_at_utc', 'manifest_sha256', 'preparation_id', 'schema_version', 'status') | Sort-Object
    $actualRecordFields = @($record.PSObject.Properties.Name | Sort-Object)
    if (($actualRecordFields -join ',') -ne ($recordFields -join ',') -or
        $record.schema_version -ne 1 -or $record.status -ne 'READY' -or
        $record.preparation_id -ne $manifest.preparation_id -or
        $record.manifest_sha256 -ne $PythonResult.manifest_sha256 -or
        $record.generated_at_utc -isnot [string]) {
        throw 'PREPARATION_RECORD_INVALID'
    }
    return $record
}

function Write-PreparationProvenance {
    param(
        [Parameter(Mandatory)]$Record,
        [Parameter(Mandatory)][string]$ProvenanceDirectory,
        [ValidateSet('Create', 'Replace')][string]$Mode = 'Create'
    )

    $expectedFields = @('generated_at_utc', 'manifest_sha256', 'preparation_id', 'schema_version', 'status') | Sort-Object
    $actualFields = @($Record.PSObject.Properties.Name | Sort-Object)
    if (($actualFields -join ',') -ne ($expectedFields -join ',') -or
        $Record.schema_version -ne 1 -or $Record.status -notin @('READY', 'INVALID') -or
        $Record.preparation_id -notmatch '^[0-9a-f]{32}$' -or
        $Record.manifest_sha256 -notmatch '^[0-9a-f]{64}$' -or
        $Record.generated_at_utc -isnot [string]) {
        throw 'PREPARATION_RECORD_INVALID'
    }
    $finalPath = Join-Path $ProvenanceDirectory ("token-limit-input-prep-{0}.json" -f $Record.preparation_id)
    $temporaryPath = Join-Path $ProvenanceDirectory (".token-limit-input-prep-{0}-{1}.tmp" -f $Record.preparation_id, [guid]::NewGuid().ToString('N'))
    $backupPath = Join-Path $ProvenanceDirectory (".token-limit-input-prep-{0}-{1}.bak" -f $Record.preparation_id, [guid]::NewGuid().ToString('N'))
    $script:ProvenanceTempPath = $temporaryPath
    $script:ProvenanceFinalPath = $finalPath
    if ($Mode -eq 'Create' -and (Test-Path -LiteralPath $finalPath)) { throw 'PREPARATION_RECORD_COLLISION' }
    if ($Mode -eq 'Replace' -and -not (Test-Path -LiteralPath $finalPath)) { throw 'PREPARATION_RECORD_MISSING' }
    $json = ConvertTo-Json -InputObject $Record -Depth 4 -Compress
    $bytes = (New-Object System.Text.UTF8Encoding($false)).GetBytes($json)
    $stream = $null
    try {
        $stream = [IO.File]::Open($temporaryPath, [IO.FileMode]::CreateNew, [IO.FileAccess]::Write, [IO.FileShare]::None)
        $stream.Write($bytes, 0, $bytes.Length)
        $stream.Flush($true)
    }
    catch {
        throw 'PREPARATION_PROVENANCE_WRITE_FAILED'
    }
    finally {
        if ($null -ne $stream) { $stream.Dispose() }
    }
    Assert-NoReparsePointInPath -Path $temporaryPath
    Assert-ExpectedAcl -Path $temporaryPath -Kind File
    try {
        if ($Mode -eq 'Create') {
            [IO.File]::Move($temporaryPath, $finalPath)
        }
        else {
            [IO.File]::Replace($temporaryPath, $finalPath, $backupPath)
        }
    }
    catch {
        throw 'PREPARATION_PROVENANCE_PUBLISH_FAILED'
    }
    if ($Mode -eq 'Replace') {
        try { [IO.File]::Delete($backupPath) }
        catch { throw 'PREPARATION_PROVENANCE_BACKUP_CLEANUP_FAILED' }
    }
    $script:ProvenanceTempPath = $null
    $script:PreparationRecordPath = $finalPath
    return $finalPath
}

function Publish-PreparedInputs {
    param(
        [Parameter(Mandatory)][string]$StageDirectory,
        [Parameter(Mandatory)][string]$InputsDirectory
    )

    $stageFull = [IO.Path]::GetFullPath($StageDirectory)
    $inputsFull = [IO.Path]::GetFullPath($InputsDirectory)
    if ([IO.Path]::GetDirectoryName($stageFull) -ne [IO.Path]::GetDirectoryName($inputsFull)) {
        throw 'PUBLISH_PARENT_MISMATCH'
    }
    if (Test-Path -LiteralPath $inputsFull) { throw 'INPUTS_TARGET_ALREADY_EXISTS' }
    [IO.Directory]::Move($stageFull, $inputsFull)
}

function Remove-OwnedStagingDirectory {
    if (-not $script:StageOwnedByThisRun -or -not $script:StagePath -or
        -not (Test-Path -LiteralPath $script:StagePath)) {
        return
    }

    $restrictedFull = [IO.Path]::GetFullPath($script:RestrictedPath).TrimEnd('\') + '\'
    $stageFull = [IO.Path]::GetFullPath($script:StagePath)
    $stageParent = [IO.Path]::GetDirectoryName($stageFull)
    $leaf = [IO.Path]::GetFileName($stageFull)
    if ($stageParent -ne $script:RestrictedPath -or
        -not $stageFull.StartsWith($restrictedFull, [StringComparison]::OrdinalIgnoreCase) -or
        $leaf -notmatch '^\.token-limit-prep-staging-[0-9a-f]{32}$') {
        throw 'STAGING_OWNERSHIP_CHECK_FAILED'
    }

    Assert-NoReparsePointInPath -Path $stageFull
    [IO.Directory]::Delete($stageFull, $true)
    $script:StageOwnedByThisRun = $false
}

function ConvertFrom-PythonFailureLine {
    param([Parameter(Mandatory)][string]$Line)

    $prefix = 'PY_FAIL|'
    if (-not $Line.StartsWith($prefix, [StringComparison]::Ordinal)) {
        throw 'PYTHON_DIAGNOSTIC_INVALID'
    }
    try {
        $record = $Line.Substring($prefix.Length) | ConvertFrom-Json -ErrorAction Stop
    }
    catch {
        throw 'PYTHON_DIAGNOSTIC_INVALID'
    }

    $expectedFields = @('category', 'exception_class', 'line_number', 'phase', 'safe_code') | Sort-Object
    $actualFields = @($record.PSObject.Properties.Name | Sort-Object)
    if (($actualFields -join ',') -ne ($expectedFields -join ',')) {
        throw 'PYTHON_DIAGNOSTIC_INVALID'
    }

    $validPhases = @(
        'PYTHON_PREFLIGHT', 'PYTHON_SOURCE_HASH', 'PYTHON_SOURCE_LOAD',
        'PYTHON_SCOPE_VALIDATE', 'PYTHON_EVIDENCE_VALIDATE', 'PYTHON_PREDICTION_VALIDATE',
        'PYTHON_COMPARISON_DERIVE', 'PYTHON_FILE_PREPARE', 'PYTHON_FINAL_SOURCE_HASH',
        'PYTHON_PROVENANCE_BUILD'
    )
    $validCategories = @('validation', 'integrity', 'filesystem', 'input_format', 'dependency', 'unexpected')
    $validSafeCodes = @(
        'UNCLASSIFIED_PYTHON_ERROR', 'RAW_ARCHIVE_SCOPE', 'COPY_HASH_MISMATCH', 'RAW_ATTEMPT_SCOPE',
        'RETRY_BLOCK_SCOPE', 'RETRY_ATTEMPT_SCOPE', 'SELECTION_SCOPE', 'EXPLANATION_SCOPE',
        'EXPLANATION_ALIGNMENT', 'FINAL_FAILURE_SCOPE', 'TARGET_SOURCE_ALIGNMENT', 'EVIDENCE_VALIDATION',
        'PREDICTION_SCOPE', 'PREDICTION_ALIGNMENT', 'DIAGNOSTIC_SCOPE', 'SUCCESS_ATTEMPT_SCOPE',
        'FAILURE_ATTEMPT_SCOPE', 'RETRY_STATUS', 'ATTEMPT_SOURCE_ALIGNMENT', 'DONE_REASON_ALIGNMENT',
        'SCHEMA_OR_EVIDENCE_VALIDATION', 'PARSE_STATUS_ALIGNMENT', 'DIAGNOSTIC_ALIGNMENT',
        'DONE_REASON_VALUE', 'COMPARISON_SCOPE', 'RUNNER_FILTER_COUNT', 'STAGING_NOT_AVAILABLE',
        'DERIVED_FILE_VALIDATION', 'STAGING_FILE_SET', 'STAGED_COPY_HASH',
        'SOURCE_CHANGED_DURING_PREPARATION', 'PYTHON_ARGUMENT_COUNT',
        'PYTHON_INVALID_MODE', 'PYTHON_INVALID_SENTINEL', 'CODE_SCOPE'
    )
    $lineIsInteger = ($record.line_number -is [int]) -or ($record.line_number -is [long])
    if ($record.phase -isnot [string] -or $record.phase -notin $validPhases -or
        $record.category -isnot [string] -or $record.category -notin $validCategories -or
        $record.exception_class -isnot [string] -or $record.exception_class -notmatch '^[A-Za-z][A-Za-z0-9]{0,63}$' -or
        $record.safe_code -isnot [string] -or $record.safe_code -notin $validSafeCodes -or
        -not $lineIsInteger -or [long]$record.line_number -lt 1 -or
        [long]$record.line_number -gt [int]::MaxValue) {
        throw 'PYTHON_DIAGNOSTIC_INVALID'
    }

    return [pscustomobject]@{
        phase = $record.phase
        category = $record.category
        exception_class = $record.exception_class
        safe_code = $record.safe_code
        line_number = [int]$record.line_number
    }
}

$script:PythonValidator = @'
import csv
import datetime as dt
import hashlib
import json
import os
import pathlib
import re
import shutil
import sys
import traceback
import uuid

PHASE = "PYTHON_PREFLIGHT"
CHUNK_SIZE = 8 * 1024 * 1024
SAFE_VALIDATION_CODES = {
    "RAW_ARCHIVE_SCOPE", "RAW_ATTEMPT_SCOPE", "RETRY_BLOCK_SCOPE", "RETRY_ATTEMPT_SCOPE",
    "SELECTION_SCOPE", "EXPLANATION_SCOPE", "EXPLANATION_ALIGNMENT", "FINAL_FAILURE_SCOPE",
    "TARGET_SOURCE_ALIGNMENT", "EVIDENCE_VALIDATION", "PREDICTION_SCOPE", "PREDICTION_ALIGNMENT",
    "DIAGNOSTIC_SCOPE", "SUCCESS_ATTEMPT_SCOPE", "FAILURE_ATTEMPT_SCOPE", "RETRY_STATUS",
    "ATTEMPT_SOURCE_ALIGNMENT", "DONE_REASON_ALIGNMENT", "SCHEMA_OR_EVIDENCE_VALIDATION",
    "PARSE_STATUS_ALIGNMENT", "DIAGNOSTIC_ALIGNMENT", "DONE_REASON_VALUE", "COMPARISON_SCOPE",
    "RUNNER_FILTER_COUNT", "STAGING_NOT_AVAILABLE", "DERIVED_FILE_VALIDATION", "STAGING_FILE_SET",
    "PYTHON_ARGUMENT_COUNT", "PYTHON_INVALID_MODE", "PYTHON_INVALID_SENTINEL", "CODE_SCOPE",
}
SAFE_INTEGRITY_CODES = {
    "COPY_HASH_MISMATCH", "STAGED_COPY_HASH", "SOURCE_CHANGED_DURING_PREPARATION",
}
DRYRUN_STAGE_SENTINEL = "__NO_STAGE__"

def safe_failure_record(error, line_number):
    error_args = getattr(error, "args", ())
    candidate = error_args[0] if len(error_args) == 1 and isinstance(error_args[0], str) else ""
    if candidate in SAFE_VALIDATION_CODES or candidate in SAFE_INTEGRITY_CODES or candidate == "RAW_ARCHIVE_SCOPE":
        safe_code = candidate
    else:
        safe_code = "UNCLASSIFIED_PYTHON_ERROR"

    if safe_code in SAFE_INTEGRITY_CODES:
        category = "integrity"
    elif safe_code in SAFE_VALIDATION_CODES or safe_code == "RAW_ARCHIVE_SCOPE":
        category = "validation"
    elif isinstance(error, OSError):
        category = "filesystem"
    elif isinstance(error, (json.JSONDecodeError, UnicodeError, csv.Error)):
        category = "input_format"
    elif isinstance(error, ImportError):
        category = "dependency"
    else:
        category = "unexpected"

    class_name = type(error).__name__
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9]{0,63}", class_name):
        class_name = "Exception"
    return {
        "phase": PHASE,
        "category": category,
        "exception_class": class_name,
        "safe_code": safe_code,
        "line_number": int(line_number) if isinstance(line_number, int) and line_number > 0 else 1,
    }

def phase(name):
    global PHASE
    PHASE = name
    print("PY_PHASE|" + name + "|START", flush=True)

def passed(name):
    print("PY_PHASE|" + name + "|PASS", flush=True)

def parse_cli_args(args):
    if len(args) != 4:
        raise ValueError("PYTHON_ARGUMENT_COUNT")
    mode, repo_arg, stage_arg, script_arg = args
    if mode not in {"DRYRUN", "PREPARE"}:
        raise ValueError("PYTHON_INVALID_MODE")
    if not repo_arg or not script_arg:
        raise ValueError("PYTHON_ARGUMENT_COUNT")
    if mode == "DRYRUN":
        if stage_arg != DRYRUN_STAGE_SENTINEL:
            raise ValueError("PYTHON_INVALID_SENTINEL")
        stage = None
    else:
        if not stage_arg or stage_arg == DRYRUN_STAGE_SENTINEL:
            raise ValueError("PYTHON_INVALID_SENTINEL")
        stage = pathlib.Path(stage_arg)
    return mode, pathlib.Path(repo_arg), stage, pathlib.Path(script_arg)

def digest(path):
    hasher = hashlib.sha256()
    with pathlib.Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(CHUNK_SIZE), b""):
            hasher.update(chunk)
    return hasher.hexdigest()

def archive_digest(directory):
    hashes = [digest(path) for path in sorted(pathlib.Path(directory).glob("*.json"))]
    if len(hashes) != 20:
        raise ValueError("RAW_ARCHIVE_SCOPE")
    return hashlib.sha256("\n".join(hashes).encode("ascii")).hexdigest(), len(hashes)

def copy_and_hash(source, target, expected_hash):
    hasher = hashlib.sha256()
    with pathlib.Path(source).open("rb") as reader, pathlib.Path(target).open("xb") as writer:
        while True:
            chunk = reader.read(CHUNK_SIZE)
            if not chunk:
                break
            writer.write(chunk)
            hasher.update(chunk)
        writer.flush()
        os.fsync(writer.fileno())
    copied_hash = hasher.hexdigest()
    if copied_hash != expected_hash or digest(source) != expected_hash or digest(target) != expected_hash:
        raise ValueError("COPY_HASH_MISMATCH")
    return copied_hash

def main():
    global PHASE
    mode, repo, stage, script_path = parse_cli_args(sys.argv[1:])
    # Run under "python -I": project modules are imported only from the
    # repository this script belongs to, never from the working directory.
    repo = repo.resolve(strict=True)
    sys.path.insert(0, str(repo))
    preparation_id = uuid.uuid4().hex
    reports = repo / "reports" / "week3_llm_evaluation"
    retry_dir = reports / "retry_failed_blocks"
    raw_dir = retry_dir / "raw_responses"
    sources = {
        "selected_blocks.csv": reports / "selected_blocks.csv",
        "llm_explanations.json": reports / "llm_explanations.json",
        "test_predictions.csv": repo / "experiments" / "strict_temporal_train_only" / "batch_20261123T062337Z" / "seed_22" / "test_predictions.csv",
        "retry_results.json": retry_dir / "retry_results.json",
        "failed_attempt_diagnostics.csv": retry_dir / "failure_diagnostics" / "failed_attempt_diagnostics.csv",
        "HDFS.log": repo / "data" / "raw" / "HDFS" / "HDFS.log",
    }
    excluded_comparison = retry_dir / "failure_diagnostics" / "success_vs_failure_comparison.csv"

    phase("PYTHON_SOURCE_HASH")
    source_hashes = {name: digest(path) for name, path in sources.items()}
    excluded_comparison_hash = digest(excluded_comparison)
    archive_hash, archive_count = archive_digest(raw_dir)
    # The runner owns the list of code files and the digest; it refuses to run
    # unless the code it is about to run hashes to exactly these values.
    if script_path.resolve() != (repo / "scripts" / "prepare_token_limit_inputs.ps1").resolve():
        raise ValueError("CODE_SCOPE")
    from scripts.run_token_limit_experiment import current_code_hashes
    try:
        code_hashes = current_code_hashes()
    except ValueError:
        raise ValueError("CODE_SCOPE") from None
    source_sizes = {name: path.stat().st_size for name, path in sources.items()}
    passed("PYTHON_SOURCE_HASH")

    phase("PYTHON_SOURCE_LOAD")
    from src.inference.predictor import LogPilotPredictor
    from src.llm.schemas import ExplanationValidationError, parse_explanation

    retry = json.loads(sources["retry_results.json"].read_text(encoding="utf-8"))
    previous = json.loads(sources["llm_explanations.json"].read_text(encoding="utf-8"))
    with sources["selected_blocks.csv"].open(encoding="utf-8-sig", newline="") as stream:
        selected = list(csv.DictReader(stream))
    with sources["test_predictions.csv"].open(encoding="utf-8-sig", newline="") as stream:
        predictions = list(csv.DictReader(stream))
    with sources["failed_attempt_diagnostics.csv"].open(encoding="utf-8-sig", newline="") as stream:
        diagnostics = list(csv.DictReader(stream))
    raw_responses = {}
    for path in raw_dir.glob("*.json"):
        record = json.loads(path.read_text(encoding="utf-8"))
        attempt_id = record.get("attempt_id")
        if not isinstance(attempt_id, str) or attempt_id in raw_responses:
            raise ValueError("RAW_ATTEMPT_SCOPE")
        raw_responses[attempt_id] = record
    passed("PYTHON_SOURCE_LOAD")

    phase("PYTHON_SCOPE_VALIDATE")
    if not isinstance(retry, list) or len(retry) != 10:
        raise ValueError("RETRY_BLOCK_SCOPE")
    if sum(len(row.get("attempts", [])) for row in retry) != 20:
        raise ValueError("RETRY_ATTEMPT_SCOPE")
    if len(selected) != 20 or len({row.get("block_id") for row in selected}) != 20:
        raise ValueError("SELECTION_SCOPE")
    if not isinstance(previous, list) or len(previous) != 20:
        raise ValueError("EXPLANATION_SCOPE")
    selected_by_id = {row.get("block_id"): row for row in selected}
    previous_by_id = {row.get("block_id"): row for row in previous}
    if None in selected_by_id or None in previous_by_id or set(selected_by_id) != set(previous_by_id):
        raise ValueError("EXPLANATION_ALIGNMENT")
    failed = [row for row in retry if row.get("status") == "error"]
    target_ids = [row.get("block_id") for row in failed]
    if len(target_ids) != 3 or len(set(target_ids)) != 3 or any(not value for value in target_ids):
        raise ValueError("FINAL_FAILURE_SCOPE")
    if any(target not in selected_by_id or target not in previous_by_id for target in target_ids):
        raise ValueError("TARGET_SOURCE_ALIGNMENT")
    passed("PYTHON_SCOPE_VALIDATE")

    phase("PYTHON_EVIDENCE_VALIDATE")
    evidence_by_id = LogPilotPredictor.extract_block_evidence(
        sources["HDFS.log"], set(target_ids), max_lines_per_block=100
    )
    line_counts = [len(evidence_by_id.get(target, [])) for target in target_ids]
    evidence_matches = all(
        evidence_by_id.get(target) == previous_by_id[target].get("raw_log_lines")
        for target in target_ids
    )
    if sum(line_counts) != 91 or any(count < 1 or count > 100 for count in line_counts) or not evidence_matches:
        raise ValueError("EVIDENCE_VALIDATION")
    passed("PYTHON_EVIDENCE_VALIDATE")

    phase("PYTHON_PREDICTION_VALIDATE")
    prediction_by_id = {}
    for row in predictions:
        if row.get("model") == "logistic_regression":
            prediction_by_id.setdefault(row.get("block_id"), []).append(row)
    for target in target_ids:
        matches = prediction_by_id.get(target, [])
        if len(matches) != 1:
            raise ValueError("PREDICTION_SCOPE")
        prediction = matches[0]
        selected_row = selected_by_id[target]
        old_explanation = previous_by_id[target]
        try:
            aligned = (
                str(int(old_explanation["model_prediction"])) == prediction.get("prediction")
                and float(old_explanation["anomaly_score"]) == float(prediction["anomaly_score"])
                and selected_row.get("threshold") == prediction.get("threshold")
                and str(int(selected_row["ground_truth_label"])) == prediction.get("actual_label")
            )
        except (KeyError, TypeError, ValueError, OverflowError):
            aligned = False
        if not aligned:
            raise ValueError("PREDICTION_ALIGNMENT")
    passed("PYTHON_PREDICTION_VALIDATE")

    phase("PYTHON_COMPARISON_DERIVE")
    diagnostic_by_attempt = {row.get("attempt_id"): row for row in diagnostics}
    expected_failed_attempts = {
        attempt.get("attempt_id")
        for result in failed
        for attempt in result.get("attempts", [])
    }
    if len(diagnostics) != 6 or None in diagnostic_by_attempt or set(diagnostic_by_attempt) != expected_failed_attempts:
        raise ValueError("DIAGNOSTIC_SCOPE")
    if len(raw_responses) != 20:
        raise ValueError("RAW_RESPONSE_SCOPE")

    comparison_rows = []
    selected_attempt_ids = set()
    group_counts = {"retry_success": 0, "retry_failure": 0}
    done_counts = {"length": 0, "stop": 0}
    parse_counts = {"PASS": 0, "FAIL": 0}
    for result in retry:
        status = result.get("status")
        block_id = result.get("block_id")
        attempts = sorted(result.get("attempts", []), key=lambda item: item.get("attempt_ordinal", 0))
        if status == "success":
            candidates = [
                attempt for attempt in attempts
                if attempt.get("generation_status") == "success"
                and attempt.get("json_parse_status") == "pass"
                and attempt.get("schema_validation_status") == "pass"
                and attempt.get("evidence_index_validation_status") == "pass"
            ]
            if len(candidates) != 1:
                raise ValueError("SUCCESS_ATTEMPT_SCOPE")
        elif status == "error":
            candidates = attempts
            if len(candidates) != 2 or any(item.get("generation_status") != "error" for item in candidates):
                raise ValueError("FAILURE_ATTEMPT_SCOPE")
        else:
            raise ValueError("RETRY_STATUS")

        for attempt in candidates:
            attempt_id = attempt.get("attempt_id")
            response = raw_responses.get(attempt_id)
            evidence = previous_by_id.get(block_id, {}).get("raw_log_lines")
            if not isinstance(attempt_id, str) or attempt_id in selected_attempt_ids or not isinstance(response, dict):
                raise ValueError("ATTEMPT_SOURCE_ALIGNMENT")
            selected_attempt_ids.add(attempt_id)
            if response.get("done_reason") != attempt.get("done_reason"):
                raise ValueError("DONE_REASON_ALIGNMENT")
            try:
                parse_explanation(response.get("raw_response", ""), evidence)
                parse_status = "PASS"
            except ExplanationValidationError as error:
                if getattr(error, "stage", None) != "json_parse":
                    raise ValueError("SCHEMA_OR_EVIDENCE_VALIDATION") from None
                parse_status = "FAIL"
            expected_parse = "PASS" if status == "success" else "FAIL"
            if parse_status != expected_parse:
                raise ValueError("PARSE_STATUS_ALIGNMENT")
            if status == "error":
                diagnostic = diagnostic_by_attempt.get(attempt_id)
                if (not diagnostic
                    or diagnostic.get("done_reason") != response.get("done_reason")):
                    raise ValueError("DIAGNOSTIC_ALIGNMENT")
                diagnostic_parse_status = str(
                    diagnostic.get("json_parse_status", "")
                ).strip().casefold()
                if diagnostic_parse_status != "fail":
                    raise ValueError("DIAGNOSTIC_ALIGNMENT")

            group = "retry_success" if status == "success" else "retry_failure"
            done_reason = response.get("done_reason")
            if done_reason not in done_counts:
                raise ValueError("DONE_REASON_VALUE")
            comparison_rows.append({
                "group": group,
                "done_reason": done_reason,
                "json_parse_status": parse_status,
            })
            group_counts[group] += 1
            done_counts[done_reason] += 1
            parse_counts[parse_status] += 1

    if (len(comparison_rows) != 13 or len(selected_attempt_ids) != 13
        or group_counts != {"retry_success": 7, "retry_failure": 6}
        or done_counts != {"length": 7, "stop": 6}
        or parse_counts != {"PASS": 7, "FAIL": 6}):
        raise ValueError("COMPARISON_SCOPE")
    runner_filter_count = sum(
        row["group"] == "retry_success"
        and row["done_reason"] == "length"
        and row["json_parse_status"] == "PASS"
        for row in comparison_rows
    )
    if runner_filter_count != 1:
        raise ValueError("RUNNER_FILTER_COUNT")
    passed("PYTHON_COMPARISON_DERIVE")

    phase("PYTHON_FILE_PREPARE")
    if mode == "PREPARE":
        if stage is None or not stage.is_dir():
            raise ValueError("STAGING_NOT_AVAILABLE")
        copied_hashes = {}
        for name, source in sources.items():
            copied_hashes[name] = copy_and_hash(source, stage / name, source_hashes[name])
        with (stage / "block_ids.txt").open("x", encoding="utf-8", newline="\n") as stream:
            stream.write("\n".join(target_ids) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        with (stage / "success_vs_failure_comparison.csv").open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=["group", "done_reason", "json_parse_status"],
                lineterminator="\n",
            )
            writer.writeheader()
            writer.writerows(comparison_rows)
            stream.flush()
            os.fsync(stream.fileno())
        with (stage / "block_ids.txt").open(encoding="utf-8") as stream:
            written_ids = stream.read().splitlines()
        with (stage / "success_vs_failure_comparison.csv").open(encoding="utf-8", newline="") as stream:
            written_rows = list(csv.DictReader(stream))
        if written_ids != target_ids or len(set(written_ids)) != 3 or written_rows != comparison_rows:
            raise ValueError("DERIVED_FILE_VALIDATION")
        expected_names = {
            "block_ids.txt", "selected_blocks.csv", "llm_explanations.json", "test_predictions.csv",
            "retry_results.json", "failed_attempt_diagnostics.csv", "success_vs_failure_comparison.csv", "HDFS.log",
        }
        files = [path for path in stage.iterdir() if path.is_file()]
        if {path.name for path in files} != expected_names or len(files) != 8:
            raise ValueError("STAGING_FILE_SET")
        prepared_hashes = {path.name: digest(path) for path in files}
        for name, expected_hash in copied_hashes.items():
            if prepared_hashes.get(name) != expected_hash:
                raise ValueError("STAGED_COPY_HASH")
        prepared_sizes = {path.name: path.stat().st_size for path in files}
    else:
        prepared_hashes = {}
        prepared_sizes = {}
    passed("PYTHON_FILE_PREPARE")

    phase("PYTHON_FINAL_SOURCE_HASH")
    final_source_hashes = {name: digest(path) for name, path in sources.items()}
    final_excluded_hash = digest(excluded_comparison)
    final_archive_hash, final_archive_count = archive_digest(raw_dir)
    if (final_source_hashes != source_hashes or final_excluded_hash != excluded_comparison_hash
        or final_archive_hash != archive_hash or final_archive_count != archive_count):
        raise ValueError("SOURCE_CHANGED_DURING_PREPARATION")
    passed("PYTHON_FINAL_SOURCE_HASH")

    phase("PYTHON_PROVENANCE_BUILD")
    manifest = {
        "preparation_id": preparation_id if mode == "PREPARE" else None,
        "schema_version": 1,
        "status": "validated" if mode == "DRYRUN" else "READY_TO_COMMIT",
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "source_sha256": source_hashes,
        "source_sizes_bytes": source_sizes,
        "code_sha256": code_hashes,
        "raw_response_archive": {"file_count": archive_count, "aggregate_sha256": archive_hash},
        "excluded_original_comparison_sha256": excluded_comparison_hash,
        "prepared_input_sha256": prepared_hashes,
        "prepared_input_sizes_bytes": prepared_sizes,
        "derivation": {
            "block_ids_rule": "Final error-status retry targets, preserving source order; UTF-8, one identifier per line.",
            "comparison_columns": ["group", "done_reason", "json_parse_status"],
            "comparison_rows": len(comparison_rows),
            "group_counts": group_counts,
            "done_reason_counts": done_counts,
            "parse_status_counts": parse_counts,
            "runner_filter_count": runner_filter_count,
            "group_rule": "Retry final status and attempt validation status.",
            "done_reason_rule": "Archived Ollama response metadata cross-checked with retry metadata.",
            "parse_rule": "Current parser/schema/evidence-index validation against stored evidence; failure class is limited to JSON parse failures.",
            "historical_num_predict_512_verified_per_record": False,
        },
        "evidence_validation": {
            "target_count": len(target_ids),
            "line_counts": line_counts,
            "total_lines": sum(line_counts),
            "exact_historical_order_match": evidence_matches,
            "max_lines_per_target": 100,
        },
        "raw_response_archive_copied": False,
        "original_comparison_csv_copied": False,
    }
    manifest_sha256 = None
    preparation_record = None
    if mode == "PREPARE":
        manifest_bytes = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
        manifest_path = stage / "preparation_manifest.json"
        with manifest_path.open("xb") as stream:
            stream.write(manifest_bytes)
            stream.flush()
            os.fsync(stream.fileno())
        manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
        if manifest_path.read_bytes() != manifest_bytes:
            raise ValueError("DERIVED_FILE_VALIDATION")
        expected_package_names = {
            "block_ids.txt", "selected_blocks.csv", "llm_explanations.json", "test_predictions.csv",
            "retry_results.json", "failed_attempt_diagnostics.csv", "success_vs_failure_comparison.csv",
            "HDFS.log", "preparation_manifest.json",
        }
        package_files = [path for path in stage.iterdir() if path.is_file()]
        if {path.name for path in package_files} != expected_package_names or len(package_files) != 9:
            raise ValueError("STAGING_FILE_SET")
        preparation_record = {
            "preparation_id": preparation_id,
            "manifest_sha256": manifest_sha256,
            "status": "READY",
            "schema_version": 1,
            "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        }
    passed("PYTHON_PROVENANCE_BUILD")
    print("PY_RESULT|" + json.dumps({
        "ok": True, "manifest": manifest,
        "manifest_sha256": manifest_sha256,
        "preparation_record": preparation_record,
    }, separators=(",", ":")), flush=True)

try:
    main()
except BaseException as error:
    frames = traceback.extract_tb(error.__traceback__)
    line = frames[-1].lineno if frames else None
    failure = safe_failure_record(error, line)
    print("PY_FAIL|" + json.dumps(failure, sort_keys=True, separators=(",", ":")), flush=True)
    sys.exit(1)
'@

try {
    Write-Phase -Name 'PREFLIGHT' -State 'START'
    $repoRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
    $script:EvaluationRoot = Get-EvaluationRoot
    $script:RestrictedPath = Join-Path $script:EvaluationRoot 'Restricted'
    $script:InputsPath = Join-Path $script:RestrictedPath 'Inputs'
    $script:ProvenancePath = Join-Path $script:RestrictedPath 'Provenance'
    $script:PythonPath = Join-Path $repoRoot '.venv\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $script:PythonPath -PathType Leaf)) { throw 'PROJECT_VENV_MISSING' }
    if (-not (Test-Path -LiteralPath $script:RestrictedPath -PathType Container)) { throw 'RESTRICTED_ROOT_MISSING' }
    if (-not (Test-Path -LiteralPath $script:ProvenancePath -PathType Container)) { throw 'PROVENANCE_ROOT_MISSING' }
    $driveRoot = [IO.Path]::GetPathRoot($script:EvaluationRoot)
    $drive = [IO.DriveInfo]::new($driveRoot)
    if ($drive.DriveFormat -ne 'NTFS') { throw 'TARGET_NOT_NTFS' }
    Write-Phase -Name 'PREFLIGHT' -State 'PASS'

    Write-Phase -Name 'ACL_CHECK' -State 'START'
    Assert-NoReparsePointInPath -Path $script:RestrictedPath
    Assert-NoReparsePointInPath -Path $script:ProvenancePath
    Assert-ExpectedAcl -Path $script:RestrictedPath -Kind Directory
    Assert-ExpectedAcl -Path $script:ProvenancePath -Kind Directory
    if ($Prepare.IsPresent) {
        $lockPath = Join-Path $script:RestrictedPath '.token-limit-input-preparation.lock'
        $script:PreparationLockStream = Enter-PreparationLock -Path $lockPath
    }
    if (Test-Path -LiteralPath $script:InputsPath) {
        Assert-NoReparsePointInPath -Path $script:InputsPath
        Assert-ExpectedAcl -Path $script:InputsPath -Kind Directory
        throw 'INPUTS_TARGET_ALREADY_EXISTS'
    }
    Write-Phase -Name 'ACL_CHECK' -State 'PASS'

    Write-Phase -Name 'SOURCE_CHECK' -State 'START'
    $sourcePaths = @(
        (Join-Path $repoRoot 'reports\week3_llm_evaluation\selected_blocks.csv'),
        (Join-Path $repoRoot 'reports\week3_llm_evaluation\llm_explanations.json'),
        (Join-Path $repoRoot 'experiments\strict_temporal_train_only\batch_20261123T062337Z\seed_22\test_predictions.csv'),
        (Join-Path $repoRoot 'reports\week3_llm_evaluation\retry_failed_blocks\retry_results.json'),
        (Join-Path $repoRoot 'reports\week3_llm_evaluation\retry_failed_blocks\failure_diagnostics\failed_attempt_diagnostics.csv'),
        (Join-Path $repoRoot 'reports\week3_llm_evaluation\retry_failed_blocks\failure_diagnostics\success_vs_failure_comparison.csv'),
        (Join-Path $repoRoot 'reports\week3_llm_evaluation\retry_failed_blocks\raw_responses'),
        (Join-Path $repoRoot 'data\raw\HDFS\HDFS.log')
    )
    foreach ($sourcePath in $sourcePaths) {
        if (-not (Test-Path -LiteralPath $sourcePath)) { throw 'SOURCE_MISSING' }
        Assert-NoReparsePointInPath -Path $sourcePath
    }
    $rawFiles = @(Get-ChildItem -LiteralPath $sourcePaths[6] -File -Filter '*.json')
    if ($rawFiles.Count -ne 20) { throw 'RAW_ARCHIVE_SCOPE_MISMATCH' }
    foreach ($rawFile in $rawFiles) {
        Assert-NoReparsePointInPath -Path $rawFile.FullName
    }
    if (-not (Test-Path -LiteralPath $script:PythonPath -PathType Leaf)) { throw 'PROJECT_VENV_MISSING' }
    $requiredBytes = 0L
    foreach ($sourcePath in $sourcePaths) {
        if (-not (Test-Path -LiteralPath $sourcePath -PathType Container)) {
            $requiredBytes += (Get-Item -LiteralPath $sourcePath).Length
        }
    }
    if ($Prepare.IsPresent -and $drive.AvailableFreeSpace -lt ($requiredBytes + 100MB)) {
        throw 'INSUFFICIENT_TARGET_SPACE'
    }
    Write-Phase -Name 'SOURCE_CHECK' -State 'PASS'

    if ($DryRun.IsPresent) {
        Write-Phase -Name 'STAGING_CREATE' -State 'SKIP'
        Write-Phase -Name 'FILE_COPY' -State 'SKIP'
        Write-Phase -Name 'DERIVED_INPUTS' -State 'START'
        $mode = 'DRYRUN'
        $stageArg = '__NO_STAGE__'
    }
    else {
        Write-Phase -Name 'STAGING_CREATE' -State 'START'
        # Distinct from the runner's '.token-limit-run-staging-' prefix so neither
        # cleanup routine can ever claim the other's directory.
        $stageLeaf = '.token-limit-prep-staging-' + [guid]::NewGuid().ToString('N')
        $candidateStagePath = Join-Path $script:RestrictedPath $stageLeaf
        if (Test-Path -LiteralPath $candidateStagePath) { throw 'STAGING_NAME_COLLISION' }
        New-RestrictedDirectory -Path $candidateStagePath
        $script:StagePath = $candidateStagePath
        $script:StageOwnedByThisRun = $true
        Write-Phase -Name 'STAGING_CREATE' -State 'PASS'
        Write-Phase -Name 'FILE_COPY' -State 'START'
        $mode = 'PREPARE'
        $stageArg = $script:StagePath
    }

    $script:PythonInvoked = $true
    $pythonLines = @($script:PythonValidator | & $script:PythonPath -I -B - $mode $repoRoot $stageArg $PSCommandPath 2>&1)
    $script:PythonCompleted = $true
    $script:PythonExitCode = $LASTEXITCODE
    $script:PythonFailureRecord = $null
    $script:PythonProtocolError = $false
    $script:PythonExitMismatch = $false
    $script:PythonResultSeen = $false
    $pythonResult = $null
    foreach ($line in $pythonLines) {
        $text = [string]$line
        if ($text -match '^PY_PHASE\|([A-Z_]+)\|(START|PASS)$') {
            Write-Phase -Name $Matches[1] -State $Matches[2]
        }
        elseif ($text.StartsWith('PY_FAIL|', [StringComparison]::Ordinal)) {
            if ($null -ne $script:PythonFailureRecord -or $script:PythonProtocolError) {
                $script:PythonProtocolError = $true
            }
            else {
                try {
                    $script:PythonFailureRecord = ConvertFrom-PythonFailureLine -Line $text
                }
                catch {
                    $script:PythonProtocolError = $true
                }
            }
        }
        elseif ($text.StartsWith('PY_RESULT|')) {
            if ($script:PythonResultSeen) {
                $script:PythonProtocolError = $true
                continue
            }
            $script:PythonResultSeen = $true
            try { $pythonResult = $text.Substring('PY_RESULT|'.Length) | ConvertFrom-Json -ErrorAction Stop }
            catch { throw 'PYTHON_RESULT_PROTOCOL_INVALID' }
        }
    }
    if ($script:PythonExitCode -ne 0) {
        if ($script:PythonProtocolError) { throw 'PYTHON_DIAGNOSTIC_INVALID' }
        if ($null -eq $script:PythonFailureRecord) { throw 'PYTHON_DIAGNOSTIC_MISSING' }
        throw 'PYTHON_VALIDATION_FAILED'
    }
    if ($null -ne $script:PythonFailureRecord) {
        $script:PythonExitMismatch = $true
        throw 'PYTHON_EXIT_CODE_MISMATCH'
    }
    if ($script:PythonProtocolError) { throw 'PYTHON_DIAGNOSTIC_INVALID' }
    if ($null -eq $pythonResult -or -not $pythonResult.ok) {
        throw 'PYTHON_RESULT_MISSING_OR_INVALID'
    }
    if ($DryRun.IsPresent) {
        Write-Phase -Name 'DERIVED_INPUTS' -State 'PASS'
        Write-Phase -Name 'HASH_VERIFY' -State 'PASS'
        Write-Phase -Name 'EVIDENCE_VERIFY' -State 'PASS'
        Write-Host '[DRYRUN] Read-only validation passed; no Restricted files or directories were created, copied, or removed.'
        exit 0
    }

    Write-Phase -Name 'FILE_COPY' -State 'PASS'
    Write-Phase -Name 'DERIVED_INPUTS' -State 'PASS'
    Write-Phase -Name 'HASH_VERIFY' -State 'START'
    Assert-ExpectedAcl -Path $script:StagePath -Kind Directory
    $stageItems = @(Get-ChildItem -LiteralPath $script:StagePath -Force)
    if ($stageItems.Count -ne 9 -or @($stageItems | Where-Object { $_.PSIsContainer }).Count -ne 0) {
        throw 'STAGING_FILE_SET_MISMATCH'
    }
    $script:PreparationRecord = Assert-PreparationPayload -PythonResult $pythonResult -ManifestPath (Join-Path $script:StagePath 'preparation_manifest.json')
    foreach ($item in $stageItems) {
        Assert-NoReparsePointInPath -Path $item.FullName
        Assert-ExpectedAcl -Path $item.FullName -Kind File
        if ($item.Name -eq 'preparation_manifest.json') {
            $expectedHash = $pythonResult.manifest_sha256
        }
        else {
            $expectedHash = $pythonResult.manifest.prepared_input_sha256.($item.Name)
            $expectedSize = $pythonResult.manifest.prepared_input_sizes_bytes.($item.Name)
            if ([int64]$item.Length -ne [int64]$expectedSize) { throw 'STAGING_SIZE_MISMATCH' }
        }
        if (-not $expectedHash -or (Get-FileHash -LiteralPath $item.FullName -Algorithm SHA256).Hash.ToLowerInvariant() -ne $expectedHash) {
            throw 'STAGING_HASH_MISMATCH'
        }
    }
    Write-Phase -Name 'HASH_VERIFY' -State 'PASS'
    Write-Phase -Name 'EVIDENCE_VERIFY' -State 'PASS'

    Write-Phase -Name 'PROVENANCE' -State 'START'
    Assert-ExpectedAcl -Path $script:ProvenancePath -Kind Directory
    $script:ProvenanceFinalPath = Write-PreparationProvenance `
        -Record $script:PreparationRecord `
        -ProvenanceDirectory $script:ProvenancePath
    $script:PreparationRecordOwnedByThisRun = $true
    Write-Phase -Name 'PROVENANCE' -State 'PASS'

    Write-Phase -Name 'PUBLISH' -State 'START'
    Assert-NoReparsePointInPath -Path $script:RestrictedPath
    Assert-ExpectedAcl -Path $script:RestrictedPath -Kind Directory
    Assert-NoReparsePointInPath -Path $script:StagePath
    Assert-ExpectedAcl -Path $script:StagePath -Kind Directory
    Publish-PreparedInputs -StageDirectory $script:StagePath -InputsDirectory $script:InputsPath
    $script:StagePath = $null
    $script:StageOwnedByThisRun = $false
    $script:PublishedByThisRun = $true
    Write-Phase -Name 'PUBLISH' -State 'PASS'
    Write-Phase -Name 'CLEANUP' -State 'START'
    Write-Phase -Name 'CLEANUP' -State 'PASS'
    Write-Host '[PREPARE] Eight validated inputs and manifest atomically published; matching READY provenance was committed first. No experiment or LLM was run.'
}
catch {
    $caught = $_
    $exceptionClass = $caught.Exception.GetType().Name
    $scriptLineNumber = $caught.InvocationInfo.ScriptLineNumber
    $layer = 'PowerShell'
    $failureCategory = 'unexpected'
    $safeCode = 'UNCLASSIFIED_POWERSHELL_ERROR'
    $pythonCode = 'NOT_RUN'
    if ($script:PythonInvoked) {
        if ($script:PythonCompleted) {
            $pythonCode = [string]$script:PythonExitCode
            if ($script:PythonExitCode -ne 0) { $layer = 'PythonProcess' }
        }
        else {
            $pythonCode = 'UNAVAILABLE'
            $layer = 'PythonLaunch'
        }
    }
    if ($script:PythonProtocolError) {
        $layer = 'PythonProtocol'
        $failureCategory = 'protocol'
        $safeCode = 'PYTHON_DIAGNOSTIC_INVALID'
        $exceptionClass = 'ProcessProtocolError'
    }
    elseif ($script:PythonExitMismatch) {
        $layer = 'PythonProtocol'
        $failureCategory = 'protocol'
        $safeCode = 'PYTHON_EXIT_CODE_MISMATCH'
        $exceptionClass = 'ProcessProtocolError'
    }
    elseif ($null -ne $script:PythonFailureRecord) {
        $script:CurrentPhase = $script:PythonFailureRecord.phase
        $layer = 'PythonProcess'
        $exceptionClass = $script:PythonFailureRecord.exception_class
        $scriptLineNumber = $script:PythonFailureRecord.line_number
        $failureCategory = $script:PythonFailureRecord.category
        $safeCode = $script:PythonFailureRecord.safe_code
    }
    elseif ($caught.Exception.Message -in @('PYTHON_DIAGNOSTIC_MISSING', 'PYTHON_DIAGNOSTIC_INVALID', 'PYTHON_EXIT_CODE_MISMATCH', 'PYTHON_RESULT_MISSING_OR_INVALID', 'PYTHON_RESULT_PROTOCOL_INVALID', 'PYTHON_VALIDATION_FAILED')) {
        $layer = 'PythonProtocol'
        $failureCategory = 'protocol'
        $safeCode = $caught.Exception.Message
        $exceptionClass = 'ProcessProtocolError'
    }
    elseif ($caught.Exception.Message -match '^[A-Z][A-Z0-9_]{1,63}$') {
        $safeCode = $caught.Exception.Message
        $failureCategory = 'preflight_or_cleanup'
    }

    Write-Host ("[FAILED] phase={0} layer={1} category={2} exception_class={3} safe_code={4} line_number={5} python_exit_code={6}" -f `
        $script:CurrentPhase, $layer, $failureCategory, $exceptionClass, $safeCode, $scriptLineNumber, $pythonCode)

    if ($script:PreparationRecordOwnedByThisRun -and $script:PreparationRecordPath -and
        (Test-Path -LiteralPath $script:PreparationRecordPath)) {
        try {
            $script:PreparationRecord.status = 'INVALID'
            Write-PreparationProvenance `
                -Record $script:PreparationRecord `
                -ProvenanceDirectory $script:ProvenancePath `
                -Mode Replace | Out-Null
            $script:PreparationRecordOwnedByThisRun = $false
            Write-Host '[CLEANUP] preparation_provenance=INVALID'
        }
        catch {
            Write-Host ("[PROVENANCE_INVALIDATION_FAILED] category=cleanup exception_class={0} safe_code=INVALIDATION_FAILED line_number={1}" -f `
                $_.Exception.GetType().Name, $_.InvocationInfo.ScriptLineNumber)
        }
    }

    if ($script:ProvenanceTempPath -and (Test-Path -LiteralPath $script:ProvenanceTempPath)) {
        try {
            Remove-Item -LiteralPath $script:ProvenanceTempPath -Force -ErrorAction Stop
            Write-Host '[CLEANUP] provenance_temp=PASS'
        }
        catch {
            Write-Host ("[CLEANUP_FAILED] target=provenance_temp category=cleanup exception_class={0} safe_code=CLEANUP_FAILED line_number={1}" -f `
                $_.Exception.GetType().Name, $_.InvocationInfo.ScriptLineNumber)
        }
    }

    try {
        Remove-OwnedStagingDirectory
        Write-Host '[CLEANUP] staging=PASS'
    }
    catch {
        Write-Host ("[CLEANUP_FAILED] target=staging category=cleanup exception_class={0} safe_code=CLEANUP_FAILED line_number={1}" -f `
            $_.Exception.GetType().Name, $_.InvocationInfo.ScriptLineNumber)
    }
    exit 1
}
finally {
    if ($null -ne $script:PreparationLockStream) {
        try {
            $script:PreparationLockStream.Dispose()
            $script:PreparationLockStream = $null
        }
        catch {
            Write-Host '[CLEANUP_FAILED] target=preparation_lock category=cleanup safe_code=LOCK_RELEASE_FAILED'
        }
    }
}
