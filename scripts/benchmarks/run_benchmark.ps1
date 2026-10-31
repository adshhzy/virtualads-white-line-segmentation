[CmdletBinding(PositionalBinding=$false)]
param(
    [string]$Python = (Join-Path $PSScriptRoot '..\..\..\env\court_detector\Scripts\python.exe'),
    [Parameter(ValueFromRemainingArguments=$true)]
    [string[]]$BenchmarkArgs
)
$ErrorActionPreference = 'Stop'
if (-not (Test-Path -LiteralPath $Python)) {
    throw "Python not found: $Python. Pass -Python with an existing interpreter."
}
$BenchmarkPython = (Resolve-Path -LiteralPath $Python).ProviderPath
$BenchmarkRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\..')).ProviderPath
Push-Location -LiteralPath $BenchmarkRoot
try {
    & $BenchmarkPython (Join-Path $PSScriptRoot 'run_benchmark.py') @BenchmarkArgs
    $BenchmarkExitCode = $LASTEXITCODE
}
finally {
    Pop-Location
}
exit $BenchmarkExitCode
