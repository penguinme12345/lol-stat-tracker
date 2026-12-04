# Swap in a new Riot API key on the live site (Fly) and in this PC's .env (used by training). Run from the repo root:
#   .\scripts\set-riot-key.ps1 RGAPI-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx
# Fly restarts the app with the new key in about a minute; no code deploy is needed.
param([Parameter(Mandatory = $true)][string]$Key)

if ($Key -notmatch '^RGAPI-[0-9a-fA-F-]{36}$') {
    Write-Error "That doesn't look like a Riot key (RGAPI-...). Copy it again from developer.riotgames.com."
    exit 1
}
# The app named in fly.toml, so this works for whatever name you deployed under.
$found = Select-String -Path fly.toml -Pattern '^app\s*=\s*"([^"]+)"' -ErrorAction SilentlyContinue
if (-not $found) { Write-Error "Run this from the repo root (where fly.toml is)."; exit 1 }
$app = $found.Matches[0].Groups[1].Value

# The PC's own copy, read by `python -m lol_stat_tracker.pc collect`. Replaces the line or adds it.
$envFile = Join-Path (Get-Location) ".env"
$lines = @()
if (Test-Path $envFile) { $lines = @(Get-Content $envFile | Where-Object { $_ -notmatch '^\s*RIOT_API_KEY\s*=' }) }
$lines += "RIOT_API_KEY=$Key"
Set-Content -Path $envFile -Value $lines -Encoding ascii
Write-Host "Saved the key to .env for training on this PC."

fly secrets set "RIOT_API_KEY=$Key" --app $app
if ($LASTEXITCODE -ne 0) { Write-Error "fly couldn't set the key. Try 'fly auth login' first."; exit 1 }
Write-Host "Key set. Checking the site..."
Start-Sleep -Seconds 20
try {
    $health = Invoke-RestMethod "https://$app.fly.dev/health"
    Write-Host "Site is up: $($health.status)"
} catch {
    Write-Warning "The site didn't answer yet. Give it a minute and open https://$app.fly.dev/health"
}
