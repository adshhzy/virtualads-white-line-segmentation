param(
    [string]$Python = (Join-Path $PSScriptRoot '..\env\court_detector\Scripts\python.exe'),
    [Parameter(ValueFromRemainingArguments=$true)]
    [string[]]$BenchmarkArgs
)
$ErrorActionPreference = 'Stop'
if (-not (Test-Path -LiteralPath $Python)) {
    throw "Python not found: $Python. Pass -Python with an existing interpreter."
}
& $Python (Join-Path $PSScriptRoot 'run_benchmark.py') @BenchmarkArgs
exit $LASTEXITCODE
