# Check the closed s-range, with the singular endpoint handled by a limit.
[CmdletBinding()]
param([switch]$Write)
Set-StrictMode -Version Latest
$ErrorActionPreference='Stop'
$path=Join-Path $PSScriptRoot 'strong.csv'
$source=Get-Content -LiteralPath (Join-Path $PSScriptRoot 'CountRange.cs') -Raw -Encoding utf8
$source+=[char]10
$source+=Get-Content -LiteralPath (Join-Path $PSScriptRoot 'Strong.cs') -Raw -Encoding utf8
Add-Type -TypeDefinition $source -CompilerOptions '/optimize+','/checked+'
$have=@([CountRange]::StrongHeader)
foreach ($row in @(,@(500,22000,10000);,@(250,13750,5000))) {
    $line=[CountRange]::Strong($row[0],$row[1],$row[2])
    $have+=$line
    Write-Output $line
}
if ($have.Count -ne 3) {throw 'Incomplete checks'}
if ($Write) {[IO.File]::WriteAllText($path,($have -join [char]10)+[char]10,[Text.UTF8Encoding]::new($false))}
$want=Get-Content -LiteralPath $path -Encoding utf8
if (($want -join [char]10) -cne ($have -join [char]10)) {throw 'Mismatch'}
Write-Output 'Strong checked'
