$scriptPath = Join-Path $PSScriptRoot '..\..\scripts\prepare_token_limit_inputs.ps1'
$tokens = $null
$parseErrors = $null
$scriptAst = [System.Management.Automation.Language.Parser]::ParseFile(
    (Resolve-Path -LiteralPath $scriptPath), [ref]$tokens, [ref]$parseErrors
)
if ($parseErrors.Count -ne 0) { throw 'Preparation script parse failed.' }

# The real ACL helpers are loaded: every ACL assertion below runs against
# real NTFS DACLs created by the preparer's own New-RestrictedDirectory.
$helpers = @(
    'Get-TrustedAclSids', 'New-RestrictedDirectorySecurity', 'New-RestrictedDirectory',
    'Assert-ExpectedAcl', 'Assert-NoReparsePointInPath', 'Enter-PreparationLock',
    'Write-PreparationProvenance', 'Publish-PreparedInputs', 'Remove-OwnedStagingDirectory'
)
foreach ($name in $helpers) {
    $definition = $scriptAst.FindAll({
        param($node)
        $node -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $node.Name -eq $name
    }, $true) | Select-Object -First 1
    if ($null -eq $definition) { throw 'A required preparation helper is missing.' }
    . ([scriptblock]::Create($definition.Extent.Text))
}

if (-not ('LogPilotPreparationReaderProbe' -as [type])) {
    Add-Type -TypeDefinition @'
using System.IO;
using System.Threading;

public static class LogPilotPreparationReaderProbe
{
    public static int IncompleteObservations;
    private static volatile bool StopRequested;
    private static ManualResetEventSlim Observed = new ManualResetEventSlim(false);
    private static Thread Worker;

    public static void Start(string path)
    {
        StopRequested = false;
        IncompleteObservations = 0;
        Observed = new ManualResetEventSlim(false);
        Worker = new Thread(() => Observe(path));
        Worker.IsBackground = true;
        Worker.Start();
    }

    private static void Observe(string path)
    {
        while (!StopRequested)
        {
            if (!Directory.Exists(path))
            {
                Thread.Sleep(1);
                continue;
            }
            try
            {
                if (Directory.GetFiles(path).Length != 9)
                    Interlocked.Increment(ref IncompleteObservations);
                else
                    Observed.Set();
            }
            catch (DirectoryNotFoundException) { }
            catch (IOException) { }
            Thread.Sleep(1);
        }
    }

    public static bool WaitForObservation(int milliseconds) { return Observed.Wait(milliseconds); }
    public static void Stop() { StopRequested = true; if (Worker != null) Worker.Join(2000); }
}
'@
}

function Assert-ThrowsWithMessage {
    param([scriptblock]$Action, [string]$Message)
    $thrown = $false
    try { & $Action }
    catch {
        $thrown = $true
        if ($_.Exception.Message -ne $Message) { throw 'Unexpected sanitized failure category.' }
    }
    if (-not $thrown) { throw 'Expected operation to fail.' }
}

function Add-SyntheticAce {
    param([string]$Path, [string]$Sid, [string]$Rights = 'ReadAndExecute', [string]$Inheritance = 'None', [string]$Propagation = 'None')
    # GetAccessControl('Access') + SetAccessControl writes only the DACL; Set-Acl
    # in Windows PowerShell 5.1 also rewrites the SACL and needs SeSecurityPrivilege.
    $item = Get-Item -LiteralPath $Path -Force
    $acl = $item.GetAccessControl('Access')
    $rule = New-Object System.Security.AccessControl.FileSystemAccessRule(
        (New-Object System.Security.Principal.SecurityIdentifier($Sid)),
        [Security.AccessControl.FileSystemRights]$Rights,
        [Security.AccessControl.InheritanceFlags]$Inheritance,
        [Security.AccessControl.PropagationFlags]$Propagation,
        [Security.AccessControl.AccessControlType]::Allow
    )
    $acl.AddAccessRule($rule)
    $item.SetAccessControl($acl)
}

Describe 'Token-limit restricted NTFS ACL policy (real DACLs)' {
    It 'creates a protected directory whose children inherit exactly the trusted ACEs' {
        $root = Join-Path $TestDrive 'acl-policy'
        New-RestrictedDirectory -Path $root
        $acl = Get-Acl -LiteralPath $root
        $acl.AreAccessRulesProtected | Should Be $true
        $rules = @($acl.GetAccessRules($true, $true, [Security.Principal.SecurityIdentifier]))
        $rules.Count | Should Be 3
        @($rules | Where-Object { $_.IsInherited }).Count | Should Be 0
        $file = Join-Path $root 'child.bin'
        [IO.File]::WriteAllBytes($file, [byte[]](1, 2, 3))
        Assert-ExpectedAcl -Path $file -Kind File
        $child = Join-Path $root 'child-stage'
        New-RestrictedDirectory -Path $child
        Assert-ExpectedAcl -Path $child -Kind Directory
    }

    It 'rejects an ordinary inherited directory such as the old unprotected staging' {
        $plain = Join-Path $TestDrive 'plain-staging'
        [void][IO.Directory]::CreateDirectory($plain)
        Assert-ThrowsWithMessage { Assert-ExpectedAcl -Path $plain -Kind Directory } 'ACL_INHERITANCE_ENABLED'
    }

    It 'rejects an extra principal, a wrong kind, and a protected file DACL' {
        $root = Join-Path $TestDrive 'acl-negative'
        New-RestrictedDirectory -Path $root
        $file = Join-Path $root 'input.bin'
        [IO.File]::WriteAllBytes($file, [byte[]](7))
        Assert-ThrowsWithMessage { Assert-ExpectedAcl -Path $file -Kind Directory } 'ACL_OBJECT_TYPE_MISMATCH'

        $extra = Join-Path $root 'extra-principal'
        New-RestrictedDirectory -Path $extra
        Add-SyntheticAce -Path $extra -Sid 'S-1-5-32-545' -Inheritance 'ContainerInherit, ObjectInherit'
        Assert-ThrowsWithMessage { Assert-ExpectedAcl -Path $extra -Kind Directory } 'ACL_ACE_COUNT_MISMATCH'

        $protectedFile = Join-Path $root 'protected.bin'
        [IO.File]::WriteAllBytes($protectedFile, [byte[]](9))
        $fileItem = Get-Item -LiteralPath $protectedFile
        $fileAcl = $fileItem.GetAccessControl('Access')
        $fileAcl.SetAccessRuleProtection($true, $true)
        $fileItem.SetAccessControl($fileAcl)
        Assert-ThrowsWithMessage { Assert-ExpectedAcl -Path $protectedFile -Kind File } 'ACL_FILE_INHERITANCE_DISABLED'
    }

    It 'rejects directory ACEs with propagation flags or missing object inheritance' {
        foreach ($case in @(
            @{ Name = 'propagation'; Inheritance = 'ContainerInherit, ObjectInherit'; Propagation = 'NoPropagateInherit'; Expected = 'ACL_UNEXPECTED_PROPAGATION' },
            @{ Name = 'container-only'; Inheritance = 'ContainerInherit'; Propagation = 'None'; Expected = 'ACL_UNEXPECTED_INHERITANCE' }
        )) {
            $path = Join-Path $TestDrive ('acl-flags-' + $case.Name)
            $security = New-RestrictedDirectorySecurity
            $currentSid = [Security.Principal.WindowsIdentity]::GetCurrent().User
            $security.PurgeAccessRules($currentSid)
            $security.AddAccessRule((New-Object System.Security.AccessControl.FileSystemAccessRule(
                $currentSid, [Security.AccessControl.FileSystemRights]::FullControl,
                [Security.AccessControl.InheritanceFlags]$case.Inheritance,
                [Security.AccessControl.PropagationFlags]$case.Propagation,
                [Security.AccessControl.AccessControlType]::Allow
            )))
            [void][IO.Directory]::CreateDirectory($path, $security)
            Assert-ThrowsWithMessage { Assert-ExpectedAcl -Path $path -Kind Directory } $case.Expected
        }
    }

    It 'rejects an untrusted owner or skips when ownership cannot be reassigned' {
        $path = Join-Path $TestDrive 'acl-owner'
        New-RestrictedDirectory -Path $path
        $item = Get-Item -LiteralPath $path
        $acl = $item.GetAccessControl('Owner')
        $acl.SetOwner((New-Object System.Security.Principal.SecurityIdentifier('S-1-5-32-545')))
        try { $item.SetAccessControl($acl) }
        catch { Set-TestInconclusive 'This account cannot assign a different owner (SeRestorePrivilege required).'; return }
        Assert-ThrowsWithMessage { Assert-ExpectedAcl -Path $path -Kind Directory } 'ACL_UNTRUSTED_OWNER'
    }

    It 'rejects an untrusted owner on a file or skips when ownership cannot be reassigned' {
        $directory = Join-Path $TestDrive 'acl-file-owner'
        New-RestrictedDirectory -Path $directory
        $file = Join-Path $directory 'synthetic.dat'
        [IO.File]::WriteAllBytes($file, [byte[]](1))
        # Valid before the change, so the owner is the only thing that differs.
        Assert-ExpectedAcl -Path $file -Kind File
        $item = Get-Item -LiteralPath $file
        $acl = $item.GetAccessControl('Owner')
        $acl.SetOwner((New-Object System.Security.Principal.SecurityIdentifier('S-1-5-32-545')))
        try { $item.SetAccessControl($acl) }
        catch { Set-TestInconclusive 'This account cannot assign a different owner (SeRestorePrivilege required).'; return }
        Assert-ThrowsWithMessage { Assert-ExpectedAcl -Path $file -Kind File } 'ACL_UNTRUSTED_OWNER'
    }

    It 'keeps the protected staging DACL when staging is published as Inputs' {
        $root = Join-Path $TestDrive 'acl-publish'
        New-RestrictedDirectory -Path $root
        $stage = Join-Path $root '.token-limit-prep-staging-22222222222222222222222222222222'
        New-RestrictedDirectory -Path $stage
        1..9 | ForEach-Object { [IO.File]::WriteAllBytes((Join-Path $stage ("file-{0}.dat" -f $_)), [byte[]](1)) }
        $inputs = Join-Path $root 'Inputs'
        Publish-PreparedInputs -StageDirectory $stage -InputsDirectory $inputs
        Assert-ExpectedAcl -Path $inputs -Kind Directory
        Get-ChildItem -LiteralPath $inputs -File | ForEach-Object { Assert-ExpectedAcl -Path $_.FullName -Kind File }
    }
}

Describe 'Token-limit preparation publication helpers' {
    It 'serializes concurrent preparations and releases the OS lock when disposed' {
        $root = Join-Path $TestDrive 'lock-root'
        New-RestrictedDirectory -Path $root
        $lockPath = Join-Path $root '.token-limit-input-preparation.lock'
        $first = Enter-PreparationLock -Path $lockPath
        try {
            Assert-ThrowsWithMessage { Enter-PreparationLock -Path $lockPath } 'PREPARATION_LOCK_BUSY_OR_UNAVAILABLE'
        }
        finally { $first.Dispose() }
        $second = Enter-PreparationLock -Path $lockPath
        $second.Dispose()
    }

    It 'writes an allowlisted READY record atomically and can atomically invalidate it' {
        $root = Join-Path $TestDrive 'provenance-root'
        $provenance = Join-Path $root 'Provenance'
        New-RestrictedDirectory -Path $root
        New-RestrictedDirectory -Path $provenance
        $record = [pscustomobject][ordered]@{
            preparation_id = 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa'
            manifest_sha256 = ('b' * 64)
            status = 'READY'
            schema_version = 1
            generated_at_utc = [datetime]::UtcNow.ToString('o')
        }
        $path = Write-PreparationProvenance -Record $record -ProvenanceDirectory $provenance
        (Get-Content -LiteralPath $path -Raw | ConvertFrom-Json).status | Should Be 'READY'
        $record.status = 'INVALID'
        Write-PreparationProvenance -Record $record -ProvenanceDirectory $provenance -Mode Replace | Out-Null
        (Get-Content -LiteralPath $path -Raw | ConvertFrom-Json).status | Should Be 'INVALID'
        (Get-ChildItem -LiteralPath $provenance -Filter '*.tmp').Count | Should Be 0
        (Get-ChildItem -LiteralPath $provenance -Filter '*.bak').Count | Should Be 0
    }

    It 'fails closed if READY provenance cannot be written' {
        $missingParent = Join-Path $TestDrive 'absent-parent\Provenance'
        $record = [pscustomobject][ordered]@{
            preparation_id = 'cccccccccccccccccccccccccccccccc'
            manifest_sha256 = ('d' * 64)
            status = 'READY'
            schema_version = 1
            generated_at_utc = [datetime]::UtcNow.ToString('o')
        }
        Assert-ThrowsWithMessage { Write-PreparationProvenance -Record $record -ProvenanceDirectory $missingParent } 'PREPARATION_PROVENANCE_WRITE_FAILED'
        (Test-Path -LiteralPath $missingParent) | Should Be $false
    }

    It 'refuses an existing Inputs target without replacing either directory' {
        $root = Join-Path $TestDrive 'rename-conflict'
        $stage = Join-Path $root '.token-limit-prep-staging-synthetic'
        $inputs = Join-Path $root 'Inputs'
        [void](New-Item -ItemType Directory -Path $stage -Force)
        [void](New-Item -ItemType Directory -Path $inputs -Force)
        Set-Content -LiteralPath (Join-Path $stage 'sentinel.txt') -Value 'staged'
        Set-Content -LiteralPath (Join-Path $inputs 'sentinel.txt') -Value 'existing'
        Assert-ThrowsWithMessage { Publish-PreparedInputs -StageDirectory $stage -InputsDirectory $inputs } 'INPUTS_TARGET_ALREADY_EXISTS'
        (Get-Content -LiteralPath (Join-Path $inputs 'sentinel.txt') -Raw).Trim() | Should Be 'existing'
        (Test-Path -LiteralPath (Join-Path $stage 'sentinel.txt')) | Should Be $true
    }

    It 'exposes only the complete directory to a concurrent reader after the rename' {
        $root = Join-Path $TestDrive 'reader-race'
        $stage = Join-Path $root '.token-limit-prep-staging-reader'
        $inputs = Join-Path $root 'Inputs'
        [void](New-Item -ItemType Directory -Path $stage -Force)
        1..9 | ForEach-Object { Set-Content -LiteralPath (Join-Path $stage ("file-{0}.dat" -f $_)) -Value 'synthetic' }
        [LogPilotPreparationReaderProbe]::IncompleteObservations = 0
        [LogPilotPreparationReaderProbe]::Start($inputs)
        try {
            Start-Sleep -Milliseconds 20
            Publish-PreparedInputs -StageDirectory $stage -InputsDirectory $inputs
            [LogPilotPreparationReaderProbe]::WaitForObservation(2000) | Should Be $true
        }
        finally {
            [LogPilotPreparationReaderProbe]::Stop()
        }
        [LogPilotPreparationReaderProbe]::IncompleteObservations | Should Be 0
        (Get-ChildItem -LiteralPath $inputs -File).Count | Should Be 9
    }

    It 'refuses to clean staging that cannot be proven owned by this run' {
        $root = Join-Path $TestDrive 'cleanup-failure'
        $stage = Join-Path $TestDrive '.token-limit-prep-staging-11111111111111111111111111111111'
        [void](New-Item -ItemType Directory -Path $stage -Force)
        $lockedFile = Join-Path $stage 'locked.bin'
        Set-Content -LiteralPath $lockedFile -Value 'synthetic'
        $stream = [IO.File]::Open($lockedFile, [IO.FileMode]::Open, [IO.FileAccess]::ReadWrite, [IO.FileShare]::None)
        $script:RestrictedPath = $root
        $script:StagePath = $stage
        $script:StageOwnedByThisRun = $true
        try {
            Assert-ThrowsWithMessage { Remove-OwnedStagingDirectory } 'STAGING_OWNERSHIP_CHECK_FAILED'
            (Test-Path -LiteralPath $stage) | Should Be $true
            (Test-Path -LiteralPath (Join-Path $root 'Inputs')) | Should Be $false
        }
        finally {
            $stream.Dispose()
            [IO.Directory]::Delete($stage, $true)
            $script:StagePath = $null
            $script:StageOwnedByThisRun = $false
        }
    }

    It 'detects a symlink or skips when the environment forbids creating one' {
        $root = Join-Path $TestDrive 'reparse'
        $target = Join-Path $root 'target'
        $link = Join-Path $root 'link'
        [void](New-Item -ItemType Directory -Path $target -Force)
        try { New-Item -ItemType SymbolicLink -Path $link -Target $target -ErrorAction Stop | Out-Null }
        catch { Set-TestInconclusive 'This Windows account cannot create symbolic links.'; return }
        Assert-ThrowsWithMessage { Assert-NoReparsePointInPath -Path $link } 'REPARSE_POINT_DETECTED'
    }

    It 'detects a junction or skips when the filesystem does not support creating one' {
        $root = Join-Path $TestDrive 'junction'
        $target = Join-Path $root 'target'
        $link = Join-Path $root 'link'
        [void](New-Item -ItemType Directory -Path $target -Force)
        try { New-Item -ItemType Junction -Path $link -Target $target -ErrorAction Stop | Out-Null }
        catch { Set-TestInconclusive 'Junction creation is unavailable in this environment.'; return }
        Assert-ThrowsWithMessage { Assert-NoReparsePointInPath -Path $link } 'REPARSE_POINT_DETECTED'
    }
}

Describe 'Token-limit preparation static safety properties' {
    It 'creates staging only through the protected-DACL helper and runs Python isolated' {
        $source = Get-Content -LiteralPath (Join-Path $PSScriptRoot '..\..\scripts\prepare_token_limit_inputs.ps1') -Raw
        $source.Contains('New-RestrictedDirectory -Path $candidateStagePath') | Should Be $true
        $source.Contains('[IO.Directory]::CreateDirectory($candidateStagePath)') | Should Be $false
        $source.Contains('-RequireProtectedDacl') | Should Be $false
        $source.Contains('& $script:PythonPath -I -B -') | Should Be $true
    }
}

Describe 'Token-limit preparation publication order' {
    It 'writes READY provenance before the single directory publication call' {
        $source = Get-Content -LiteralPath (Join-Path $PSScriptRoot '..\..\scripts\prepare_token_limit_inputs.ps1') -Raw
        $readyIndex = $source.IndexOf('$script:ProvenanceFinalPath = Write-PreparationProvenance', [StringComparison]::Ordinal)
        $publishIndex = $source.IndexOf('Publish-PreparedInputs -StageDirectory', [StringComparison]::Ordinal)
        $readyIndex | Should BeGreaterThan -1
        $publishIndex | Should BeGreaterThan $readyIndex
    }
}
