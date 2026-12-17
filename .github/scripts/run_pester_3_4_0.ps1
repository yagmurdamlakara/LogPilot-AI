# Runs the token-limit Pester suite with Pester 3.4.0 under Windows PowerShell 5.1.
# Prints one line per test so the Actions log shows exactly what ran and how it ended.
param(
    [string]$Path = 'tests\llm\test_prepare_token_limit_inputs.ps1',
    [string]$ResultFile = 'pester-results.xml',
    # Name fragments of tests that must end Passed (not Inconclusive) for this run to succeed.
    [string[]]$RequirePassedTests = @(),
    # How many tests each fragment must match; fewer fails, so a missing test cannot pass silently.
    [int]$MinimumMatches = 1
)
$ErrorActionPreference = 'Stop'

if ($PSVersionTable.PSEdition -ne 'Desktop' -or $PSVersionTable.PSVersion.Major -ne 5) {
    throw 'This script must run under Windows PowerShell 5.1.'
}
$module = Get-Module -ListAvailable -Name Pester | Where-Object { $_.Version -eq [version]'3.4.0' } | Select-Object -First 1
if (-not $module) {
    Write-Host 'Pester 3.4.0 is not preinstalled; installing that exact version.'
    Install-Module -Name Pester -RequiredVersion 3.4.0 -Force -SkipPublisherCheck -Scope CurrentUser
    $module = Get-Module -ListAvailable -Name Pester | Where-Object { $_.Version -eq [version]'3.4.0' } | Select-Object -First 1
}
if (-not $module) { throw 'Pester 3.4.0 is unavailable.' }
Import-Module $module.Path -Force
Write-Host ('Windows PowerShell {0}, Pester {1}' -f $PSVersionTable.PSVersion, (Get-Module Pester).Version)

$result = Invoke-Pester -Path $Path -PassThru -OutputFormat NUnitXml -OutputFile $ResultFile

Write-Host ''
Write-Host "=== Pester results: $Path ==="
foreach ($test in $result.TestResult) {
    Write-Host ('{0,-13} | {1} | {2}' -f $test.Result.ToString().ToUpperInvariant(), $test.Describe, $test.Name)
    if ($test.Result -eq 'Inconclusive') {
        Write-Host ("::warning title=Pester inconclusive (not verified on this runner)::{0}: {1}" -f $test.Name, $test.FailureMessage)
    }
}
$inconclusive = @($result.TestResult | Where-Object { $_.Result -eq 'Inconclusive' }).Count
Write-Host ('passed={0} failed={1} pending/skipped={2} inconclusive={3}' -f $result.PassedCount, $result.FailedCount, ($result.PendingCount + $result.SkippedCount), $inconclusive)
if ($env:GITHUB_STEP_SUMMARY) {
    Add-Content -LiteralPath $env:GITHUB_STEP_SUMMARY -Value ("### Pester 3.4.0 (Windows PowerShell 5.1)`n`npassed=$($result.PassedCount) failed=$($result.FailedCount) inconclusive=$inconclusive`n")
}
$notPassed = @()
foreach ($fragment in $RequirePassedTests) {
    $matched = @($result.TestResult | Where-Object { $_.Name -like "*$fragment*" })
    if ($matched.Count -lt [Math]::Max(1, $MinimumMatches) -or @($matched | Where-Object { $_.Result -ne 'Passed' }).Count -gt 0) { $notPassed += $fragment }
}
foreach ($fragment in $notPassed) { Write-Host "::error title=Required Pester test did not pass::$fragment" }
if ($notPassed.Count -gt 0) { exit 1 }
if ($result.FailedCount -gt 0 -or $result.PassedCount -lt 1 -or ($result.PendingCount + $result.SkippedCount) -gt 0) { exit 1 }
exit 0
