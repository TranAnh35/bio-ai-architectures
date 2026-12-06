# Sync downloaded Colab compact reports from Windows Downloads into results/colab_reports/
# Preserves all older timestamped summary_<mode>_<YYYYMMDD_HHMMSS>_<sha>.md/.json files.
$downloads = Join-Path $env:USERPROFILE "Downloads"
$dest = Join-Path $PSScriptRoot "..\results\colab_reports"
New-Item -ItemType Directory -Force -Path $dest | Out-Null

$patterns = @("summary_*.md", "summary_*.json", "latest_summary.md", "latest_summary.json")
$moved = 0
foreach ($pat in $patterns) {
    Get-ChildItem -Path $downloads -Filter $pat -ErrorAction SilentlyContinue | ForEach-Object {
        $target = Join-Path $dest $_.Name
        Move-Item -Path $_.FullName -Destination $target -Force
        Write-Output "Moved: $($_.Name) -> results/colab_reports/"
        $moved++
    }
}
if ($moved -eq 0) {
    Write-Output "No Colab summary files found in $downloads."
} else {
    Write-Output "Done! Synced $moved file(s) into results/colab_reports/."
}
