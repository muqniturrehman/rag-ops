param(
  [int[]]$Replicas = @(1, 2),
  [int[]]$Users = @(1, 10, 25, 50, 100)
)
New-Item -ItemType Directory -Force loadtest\results | Out-Null

function Wait-Healthy {
  $deadline = (Get-Date).AddMinutes(10)
  while ((Get-Date) -lt $deadline) {
    $bad = 0
    foreach ($s in "gateway", "retrieval", "embedding", "generation") {
      foreach ($id in (docker compose ps -q $s)) {
        $h = docker inspect -f '{{.State.Health.Status}}' $id
        if ($h -ne "healthy") { $bad++ }
      }
    }
    if ($bad -eq 0) { return $true }
    Start-Sleep -Seconds 10
  }
  return $false
}

function Warm-Up {
  $body = @{ question = "Does motor insurance cover damage caused by flooding?" } | ConvertTo-Json
  1..5 | ForEach-Object {
    try { Invoke-RestMethod -Method Post -Uri http://localhost:8080/query -ContentType "application/json" -Body $body -TimeoutSec 120 | Out-Null } catch { }
  }
}

foreach ($r in $Replicas) {
  Write-Host "=== $r replica(s) per service ==="
  docker compose up -d --no-recreate --scale gateway=$r --scale retrieval=$r --scale embedding=$r --scale generation=$r
  if (-not (Wait-Healthy)) { Write-Host "Not healthy after 10 minutes, skipping $r replicas"; continue }
  Warm-Up
  foreach ($u in $Users) {
    Write-Host "--- $r replicas, $u users ---"
    try { Invoke-WebRequest -Uri http://localhost:8080/health -UseBasicParsing -TimeoutSec 5 | Out-Null } catch { Write-Host "nginx unreachable, aborting round"; break }
    $job = Start-Job { Start-Sleep 60; docker stats --no-stream --format "{{.Name}},{{.CPUPerc}},{{.MemUsage}}" }
    locust -f loadtest/locustfile.py --host http://localhost:8080 --headless -u $u -r ([Math]::Min($u, 10)) -t 2m --stop-timeout 10 --csv "loadtest/results/r${r}_u${u}" --only-summary
    Receive-Job $job -Wait | Out-File "loadtest\results\stats_r${r}_u${u}.csv"
    Remove-Job $job
    Start-Sleep -Seconds 20
  }
}
docker compose up -d --no-recreate --scale gateway=1 --scale retrieval=1 --scale embedding=1 --scale generation=1

