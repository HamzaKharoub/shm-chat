# Windows version of setup_workdir.sh: copies every .py script into ONE flat working folder,
# because the scripts import each other (for example "import eval_retrieval as E").
#   powershell -ExecutionPolicy Bypass -File setup_workdir.ps1 [-Target <folder>]
param([string]$Target = "$PSScriptRoot\work")
New-Item -ItemType Directory -Force -Path $Target | Out-Null
Get-ChildItem -Path $PSScriptRoot -Recurse -File -Filter *.py |
  Where-Object { $_.FullName -notlike "$Target*" } |
  ForEach-Object { Copy-Item $_.FullName -Destination $Target -Force }
Write-Output "Scripts copied to $Target. Put the data files (see data\README.md) into the same folder."
