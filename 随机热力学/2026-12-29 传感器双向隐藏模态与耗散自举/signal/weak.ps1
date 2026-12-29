# Integer cover for weak contrasts. Requires PowerShell 7.4 or later.
[CmdletBinding()]
param([switch]$Write)
Set-StrictMode -Version Latest
$ErrorActionPreference='Stop'
$path=Join-Path $PSScriptRoot 'weak.csv'
$source=Get-Content -LiteralPath (Join-Path $PSScriptRoot 'WeakSignal.cs') -Raw -Encoding utf8
Add-Type -TypeDefinition $source -CompilerOptions '/optimize+','/checked+'
$have=@([WeakSignal]::Header)
if (-not $Write) {
    $want=@(Get-Content -LiteralPath $path -Encoding utf8)
    if ($want.Count -ne 17 -or $want[0] -cne $have[0]) {throw 'Table shape'}
}
foreach ($step in @(5,4)) {
    for ($i=0; $i -lt 8; ++$i) {
        $line=[WeakSignal]::Check($i,$step)
        if (-not $Write -and $line -cne $want[$have.Count]) {throw "Mismatch in strip $i, step $step"}
        $have+=$line
        Write-Output $line
    }
}
if ($Write) {[IO.File]::WriteAllText($path,($have -join [char]10)+[char]10,[Text.UTF8Encoding]::new($false))}
Write-Output 'WeakSignal checked'
