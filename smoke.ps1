$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$project = "reidcheck" + [guid]::NewGuid().ToString("N").Substring(0,8)
$base = "http://127.0.0.1:8080"
function Wait-ForGallery {
    foreach ($attempt in 1..60) {
        try { return Invoke-RestMethod "$base/health" -TimeoutSec 3 } catch { Start-Sleep -Seconds 2 }
    }
    throw "Gallery did not become ready"
}
try {
    docker compose -p $project up -d --build
    if ($LASTEXITCODE -ne 0) { throw "Compose failed. Check Docker Desktop and port 8080." }
    $before = Wait-ForGallery
    if ($before.targets -ne 0) { throw "Expected a clean test gallery" }
    curl.exe -fsS "$base/" -o NUL
    if ($LASTEXITCODE -ne 0) { throw "Page failed" }
    curl.exe -fsS -F "name=Amber" -F "images=@samples/amber.png" "$base/targets"
    if ($LASTEXITCODE -ne 0) { throw "Enrolment failed" }
    docker compose -p $project restart model
    if ($LASTEXITCODE -ne 0) { throw "Restart failed" }
    $after = Wait-ForGallery
    if ($after.targets -ne 1) { throw "Target missing after restart" }
    $result = curl.exe -fsS -F "image=@samples/amber.png" "$base/identify" | ConvertFrom-Json
    if ($result.match -ne 'Amber') { throw "Expected Amber" }
    $unseen = curl.exe -fsS -F "image=@samples/violet.png" "$base/identify" | ConvertFrom-Json
    if ($unseen.status -ne 'new') { throw "Expected Violet to be rejected" }
    Write-Output 'PASS - page, health, enrolment, restart and identification'
} finally {
    docker compose -p $project down -v
}
