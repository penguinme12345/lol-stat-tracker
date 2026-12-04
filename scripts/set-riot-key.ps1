# Swap in a new Riot API key on the live site (Fly). Run from the repo root on Windows:
#   .\scripts\set-riot-key.ps1 RGAPI-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx
# Fly restarts the app with the new key in about a minute; no code deploy is needed.
param([Parameter(Mandatory = $true)][string]$Key)

if ($Key -notmatch '^RGAPI-[0-9a-fA-F-]{36}$') {
    Write-Error "That doesn't look like a Riot key (RGAPI-...). Copy it again from developer.riotgames.com."
    exit 1
}
fly secrets set "RIOT_API_KEY=$Key" --app lol-coach-tracker
if ($LASTEXITCODE -ne 0) { Write-Error "fly couldn't set the key. Try 'fly auth login' first."; exit 1 }
Write-Host "Key set. Checking the site..."
Start-Sleep -Seconds 20
try {
    $health = Invoke-RestMethod https://lol-coach-tracker.fly.dev/health
    Write-Host "Site is up: $($health.status)"
} catch {
    Write-Warning "The site didn't answer yet. Give it a minute and open https://lol-coach-tracker.fly.dev/health"
}
