# PowerShell 7.4+ with .NET 8 or later. All code is compiled in memory.
param([switch]$Write)
$ErrorActionPreference='Stop'
$src=Get-Content -Raw -Encoding utf8 -LiteralPath (Join-Path $PSScriptRoot 'DualWaiting.cs')
$other=$src.Replace('DualWaiting','DualWaitingAgain').Replace('bits=54','bits=53').Replace('S/33;','S/41;').Replace('int k=31','int k=39').Replace('17 terms','21 terms')
$other=$other.Replace('if(width==dx)','if(width==dx && width>dy && width>dz && width>dw)').Replace('else if(width==dy)','else if(width==dy && width>dz && width>dw)').Replace('else if(width==dz)','else if(width==dz && width>dw)')
$other=$other.Replace('margin>40','margin>80').Replace('worst<=40','worst<=80')
Add-Type -TypeDefinition $src -CompilerOptions '/optimize+','/checked+'
Add-Type -TypeDefinition $other -CompilerOptions '/optimize+','/checked+'
$grid=Import-Csv -LiteralPath (Join-Path $PSScriptRoot 'joint_grid.csv')
$lines=@('bits,g_milli,L_1e4,N_1e4,local_micro,step_milli,nodes,exterior,contact,tests,min_units,depth')
foreach($b in @(54,53)){
    foreach($row in $grid){
        if($b -eq 54){$check=[DualWaiting]::new()}else{$check=[DualWaitingAgain]::new()}
        $data=$check.Run($row.g_milli,$row.L_1e4,$row.N_1e4,$row.local_micro,$row.step_milli)
        $lines+="$b,$data"
        Write-Output "$b,$data"
    }
}
$file=Join-Path $PSScriptRoot 'joint_coverage.csv'
if($Write){[IO.File]::WriteAllText($file,($lines -join [char]10)+[char]10,[Text.UTF8Encoding]::new($false))}
$saved=Get-Content -Encoding utf8 -LiteralPath $file
if(($saved -join [char]10) -cne ($lines -join [char]10)){throw 'Different coverage'}
Write-Output 'Exterior coverage passed twice.'
