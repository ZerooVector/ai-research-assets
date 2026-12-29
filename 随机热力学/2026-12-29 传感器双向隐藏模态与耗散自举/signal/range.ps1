# Recompute the continuous contrast proof with no temporary files.
# PowerShell 7.4+ and .NET 8+, CPU only. One strip at a time.
[CmdletBinding()]
param([switch]$Write,[int]$Strip=-1)
Set-StrictMode -Version Latest
$ErrorActionPreference='Stop'
$rows=@(
    ,@(400,480,580,210,260,450,65,2000,12000)
    ,@(480,560,580,155,300,440,50,4000,16000)
    ,@(560,600,580,115,350,435,50,5000,20000)
    ,@(600,700,490,100,350,435,50,5000,20000)
    ,@(700,800,430,100,350,420,50,10000,25000)
    ,@(800,900,360,100,350,400,40,10000,25000)
    ,@(900,950,260,100,300,370,20,10000,25000)
    ,@(950,980,165,100,300,350,20,5000,20000)
)
if ($Strip -lt -1 -or $Strip -ge $rows.Count -or ($Write -and $Strip -ne -1)) {throw 'Bad strip number or partial write'}
$path=Join-Path $PSScriptRoot 'range.csv'
$source=Get-Content -LiteralPath (Join-Path $PSScriptRoot 'CountRange.cs') -Raw -Encoding utf8
Add-Type -TypeDefinition $source -CompilerOptions '/optimize+','/checked+'
$have=@([CountRange]::Header)
if (-not $Write) {
    $want=@(Get-Content -LiteralPath $path -Encoding utf8)
    if ($want.Count -ne $rows.Count+1 -or $want[0] -cne $have[0]) {throw 'Table shape'}
}
for ($i=0; $i -lt $rows.Count; ++$i) {
    if ($Strip -ge 0 -and $i -ne $Strip) {continue}
    $v=$rows[$i]
    $line=[CountRange]::Check($v[0],$v[1],$v[2],$v[3],$v[4],$v[5],$v[6],$v[7],$v[8])
    if (-not $Write -and $line -cne $want[$i+1]) {throw "Mismatch in strip $i"}
    $have+=$line
    Write-Output $line
}
if ($Write) {[IO.File]::WriteAllText($path,($have -join [char]10)+[char]10,[Text.UTF8Encoding]::new($false))}
Write-Output 'CountRange checked'
