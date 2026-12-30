# Configure DVC Google Drive remote for Group 13 (Windows PowerShell).
# Usage:
#   .\scripts\setup_dvc_remote.ps1 -FolderId <GDRIVE_FOLDER_ID> [-ServiceAccountJson <PATH>]
param(
    [Parameter(Mandatory = $true)]
    [string]$FolderId,
    [string]$ServiceAccountJson = ""
)

$ErrorActionPreference = "Stop"
$DvcBin = if (Test-Path ".venv\Scripts\dvc.exe") { ".venv\Scripts\dvc.exe" } else { "dvc" }

Write-Host "[DVC] Adding Google Drive remote 'gdrive' -> gdrive://$FolderId"
& $DvcBin remote add -f -d gdrive "gdrive://$FolderId"
& $DvcBin remote modify gdrive gdrive_acknowledge_abuse true

if ($ServiceAccountJson -ne "") {
    Write-Host "[DVC] Configuring local Service Account from $ServiceAccountJson (.dvc/config.local)"
    & $DvcBin remote modify gdrive gdrive_use_service_account true
    & $DvcBin remote modify --local gdrive gdrive_service_account_json_file_path $ServiceAccountJson
}

Write-Host "[DVC] Current remotes:"
& $DvcBin remote list
Write-Host "[DVC] Next steps: dvc push -r gdrive / dvc pull -r gdrive"
