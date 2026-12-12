<#
.SYNOPSIS
  Start, stop, query, supervise or auto-start the J-Prime Engine on a Windows GPU host.

.DESCRIPTION
  Idempotent: `start` returns at once if an engine is already serving on the
  port, otherwise launches `python -m jarvis_prime.engine` detached (it
  outlives the caller, including a WSL shell that invoked this through
  interop) and waits until the HTTP surface answers.

  The engine runs from its own venv (prime\.venv-engine) holding only the
  engine's five dependencies, created on first use with uv. llama-server is
  a child of the engine bound by a kill-on-close Job Object, so stopping the
  engine always frees the GPU.

  THE HOST COMES FIRST. On a Hyper-V GPU-PV guest the card is shared with the
  physical host's desktop: at 2.2 GiB free the HOST's own monitor flickered
  green (incident 2026-12-04). `start` therefore asks the VRAM planner
  (python -m jarvis_prime.engine.vram_policy, policy in
  config\jprime_vram_policy.json) for a launch plan that holds two
  invariants at once:

      free after load >= reserve = WDDM floor
                                 + host-shared reserve (GPU-PV guest; ALWAYS,
                                   streaming or not)
                                 + display-stream reserve (Sunshine running)
      ctx per slot    >= the policy minimum (target first)

  It sheds in the policy's order -- slots, then matched KV quantisation, then
  MTP drafting, then a leaner registered quant -- using llama-fit-params
  against the card's live free memory, plus calibrated overheads fit-params
  cannot see. If nothing fits it REFUSES with the arithmetic: no 4K-per-slot
  server, no starved host.

  After the load, the floor actually left is measured. A breach records the
  deficit in the calibration file, stops the engine and retries one rung
  lower, a bounded number of times; then it stops for good (fail closed).
  The per-slot context is passed as both default and ceiling
  (JPRIME_ENGINE_MAX_CTX), so no request can grow the KV past the plan.

  SETTINGS come from the persisted Machine/User environment, not the calling
  shell's (a stale shell once launched a mis-configured engine). Pass
  -AllowProcessEnv to use the shell's JPRIME_* values deliberately.

  `ensure` is the supervisor's action: restart only if the HTTP surface is
  down. A trainer holding the GPU lease (/v1/lease) leaves the surface up,
  so supervision never fights a lease. `register` installs a per-user
  scheduled task that runs `ensure` at logon and every 5 minutes.

.EXAMPLE
  jprime_engine.ps1 -Action start -Preload qwen3.8:27b -Parallel 3
  jprime_engine.ps1 -Action status
  jprime_engine.ps1 -Action stop
  jprime_engine.ps1 -Action register     # auto-start + self-heal
#>
param(
  [ValidateSet('start', 'stop', 'status', 'ensure', 'register', 'unregister')] [string]$Action = 'status',
  [int]$Port = 8000,
  # Empty = JPRIME_ENGINE_PRELOAD from the persisted environment.
  [string]$Preload = '',
  # Per-slot context. 0 = let the planner choose (see DESCRIPTION); a value
  # is a fixed demand the plan must still meet with the host reserve intact.
  [int]$Ctx = 0,
  # The most generation slots the plan may use. Empty = JPRIME_ENGINE_PARALLEL,
  # else the policy's max_slots.
  [string]$Parallel = '',
  # Use the calling shell's JPRIME_* values instead of the persisted ones.
  [switch]$AllowProcessEnv,
  # Models that must fit BESIDE whatever is loaded (comma-separated); their
  # footprint is reserved when slots are sized. Empty declares none.
  [string]$Coresident = '',
  [int]$WaitSeconds = 60,
  # How long `start` waits for the preload to become resident before it
  # measures the floor it left (the calibration step).
  [int]$ResidentWaitSeconds = 300
)
$ErrorActionPreference = 'Stop'
$Repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$State = Join-Path $env:LOCALAPPDATA 'JARVIS\jprime\state'
$PidFile = Join-Path $State "engine-$Port.pid"
$CalFile = Join-Path $State "vram-calibration-$Port.json"
$SupLog = Join-Path $State "supervisor-$Port.log"
$Venv = Join-Path $Repo '.venv-engine'
$Py = Join-Path $Venv 'Scripts\python.exe'
$TaskName = "J-Prime Engine ($Port)"
$PlanFile = Join-Path $State "plan-$Port.json"
New-Item -ItemType Directory -Force $State | Out-Null

function Write-Sup([string]$msg) {
  $line = "$(Get-Date -Format s) $msg"
  Add-Content -Path $SupLog -Value $line
  $line
}

# Precedence: explicit parameters > persisted Machine/User environment (User
# wins) > policy defaults. The calling shell's JPRIME_* values are replaced
# by the persisted ones, and ones that are no longer persisted are dropped,
# so every reader downstream (planner, engine child) sees the same settings.
function Sync-PersistedEnv {
  if ($AllowProcessEnv) { return 'calling shell (-AllowProcessEnv)' }
  $persisted = @{}
  foreach ($scope in 'Machine', 'User') {
    $vars = [Environment]::GetEnvironmentVariables($scope)
    foreach ($k in $vars.Keys) { if ($k -like 'JPRIME_*') { $persisted[$k] = $vars[$k] } }
  }
  Get-ChildItem env: | Where-Object { $_.Name -like 'JPRIME_*' -and -not $persisted.ContainsKey($_.Name) } |
    ForEach-Object { Remove-Item "env:$($_.Name)" }
  foreach ($k in $persisted.Keys) { Set-Item "env:$k" $persisted[$k] }
  return "persisted environment ($($persisted.Count) JPRIME_* settings)"
}
$SettingsSource = Sync-PersistedEnv
if (-not $Preload) { $Preload = $env:JPRIME_ENGINE_PRELOAD }

function Test-Serving {
  try { Invoke-RestMethod "http://127.0.0.1:$Port/api/version" -TimeoutSec 2 | Out-Null; return $true } catch { return $false }
}

function Get-EnginePid {
  if (-not (Test-Path $PidFile)) { return $null }
  $p = [int](Get-Content $PidFile -Raw)
  if (Get-Process -Id $p -ErrorAction SilentlyContinue) { return $p }
  return $null
}

# nvidia-smi: PATH first, then the GPU-PV host driver store. The store's
# folder carries a hash that changes on every host driver update, so it is
# globbed at each launch rather than written into PATH once.
function Find-NvidiaSmi {
  $c = Get-Command nvidia-smi -ErrorAction SilentlyContinue
  if ($c) { return $c.Source }
  $hit = Get-ChildItem "$env:WINDIR\System32\HostDriverStore\FileRepository\nv_dispi.inf_amd64_*\nvidia-smi.exe" -ErrorAction SilentlyContinue |
    Sort-Object LastWriteTime -Descending | Select-Object -First 1
  if ($hit) { return $hit.FullName }
  $sys = Join-Path $env:WINDIR 'System32\nvidia-smi.exe'
  if (Test-Path $sys) { return $sys }
  return $null
}

# Native tools log to stderr; under 'Stop', Windows PowerShell 5.1 turns any
# stderr line into a terminating NativeCommandError. Functions that call one
# run under 'Continue' and judge success by exit code and output instead.
function Get-FreeVramMiB([string]$smi) {
  $ErrorActionPreference = 'Continue'
  if (-not $smi) { return $null }
  $out = & $smi --query-gpu=memory.free --format=csv,noheader,nounits 2>$null
  if ($LASTEXITCODE -ne 0 -or -not $out) { return $null }
  return [int](($out | Select-Object -First 1).Trim())
}

function Get-LlamaServerBin {
  if ($env:JPRIME_LLAMA_SERVER_BIN -and (Test-Path $env:JPRIME_LLAMA_SERVER_BIN)) { return $env:JPRIME_LLAMA_SERVER_BIN }
  $home_ = if ($env:JPRIME_ENGINE_HOME) { $env:JPRIME_ENGINE_HOME } else { Join-Path $env:LOCALAPPDATA 'JARVIS\jprime\engines' }
  $hit = Get-ChildItem (Join-Path $home_ 'llama.cpp\*\llama-server.exe') -ErrorAction SilentlyContinue |
    Sort-Object LastWriteTime -Descending | Select-Object -First 1
  if ($hit) { return $hit.FullName }
  return $null
}

function Get-SlotCount {
  $p = if ($Parallel) { $Parallel } else { $env:JPRIME_ENGINE_PARALLEL }
  $n = 0
  if ($p -and [int]::TryParse($p.Trim(), [ref]$n) -and $n -ge 1) { return $n }
  return $null
}


function Start-Engine([int]$ctxPerSlot, [string]$smi, [string]$model, [int]$slots, [string]$extraArgs, [bool]$planned) {
  $log = Join-Path $State "engine-$Port.log"
  $cmd = "`"$Py`" -m jarvis_prime.engine --port $Port --log-file `"$log`""
  if ($ctxPerSlot -gt 0) { $cmd += " --ctx $ctxPerSlot" }
  if ($model) { $cmd += " --preload $model" }
  if ($slots -gt 0) { $cmd += " --parallel $slots" } elseif ($Parallel) { $cmd += " --parallel $Parallel" }
  if ($Coresident) { $cmd += " --coresident $Coresident" }
  # The child gets this shell's (persisted-synced) environment plus the plan
  # and nvidia-smi's live directory -- explicitly, because Win32_Process.Create
  # would otherwise hand it the registry's environment, not ours.
  $envBlock = @{}
  Get-ChildItem env: | ForEach-Object { $envBlock[$_.Name] = $_.Value }
  if ($ctxPerSlot -gt 0) { $envBlock['JPRIME_ENGINE_MAX_CTX'] = "$ctxPerSlot"; $envBlock['JPRIME_ENGINE_DEFAULT_CTX'] = "$ctxPerSlot" }
  # The plan owns KV types, MTP and slots; the engine gets exactly its flags.
  if ($planned) { $envBlock['JPRIME_ENGINE_EXTRA_ARGS'] = $extraArgs }
  if ($smi) { $envBlock['Path'] = (Split-Path $smi) + ';' + $envBlock['Path'] }
  $envList = [string[]]($envBlock.GetEnumerator() | ForEach-Object { "$($_.Key)=$($_.Value)" })
  # Win32_Process.Create, not Start-Process: the engine must share NO handles
  # with this shell. Start-Process with redirection creates the child with
  # handle inheritance on, so an engine launched from WSL through interop
  # kept the caller's pipe open and the caller never returned.
  $startup = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{
    ShowWindow = [uint16]0; EnvironmentVariables = $envList }
  $r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
    CommandLine = $cmd; CurrentDirectory = $Repo; ProcessStartupInformation = $startup }
  if ($r.ReturnValue -ne 0) { throw "Win32_Process.Create failed rc=$($r.ReturnValue)" }
  $enginePid = [int]$r.ProcessId
  Set-Content -Path $PidFile -Value $enginePid
  $deadline = (Get-Date).AddSeconds($WaitSeconds)
  while ((Get-Date) -lt $deadline) {
    if (-not (Get-Process -Id $enginePid -ErrorAction SilentlyContinue)) { throw "engine exited; see $log" }
    if (Test-Serving) { return $enginePid }
    Start-Sleep -Milliseconds 500
  }
  throw "engine did not answer within ${WaitSeconds}s; see $log"
}

function Wait-Resident([string]$name) {
  $deadline = (Get-Date).AddSeconds($ResidentWaitSeconds)
  while ((Get-Date) -lt $deadline) {
    try {
      $h = Invoke-RestMethod "http://127.0.0.1:$Port/health" -TimeoutSec 5
      if ($h.resident | Where-Object { $_.name -eq $name }) { return $true }
    } catch {}
    Start-Sleep 2
  }
  return $false
}

function Stop-Engine {
  $p = Get-EnginePid
  if ($p) { Stop-Process -Id $p -Force; Remove-Item $PidFile -ErrorAction SilentlyContinue; Start-Sleep 3; return "stopped pid $p" }
  return "no engine recorded on :$Port"
}

# The planner is J-Prime's own Python (jarvis_prime/engine/vram_policy.py),
# the same policy code the engine's admission and the lease client use.
function Invoke-Planner([string[]]$plannerArgs) {
  $ErrorActionPreference = 'Continue'
  Push-Location $Repo
  try { $out = & $Py -m jarvis_prime.engine.vram_policy @plannerArgs 2>$null } finally { Pop-Location }
  $json = $out | Where-Object { $_ -match '^\s*\{' } | Select-Object -Last 1
  if (-not $json) { return $null }
  return [string]$json
}

function Invoke-Start {
  if (Test-Serving) { return "already serving on :$Port" }
  if (-not (Test-Path $Py)) {
    $uv = Join-Path $env:USERPROFILE '.local\bin\uv.exe'
    & $uv venv --python 3.11 $Venv | Out-Null
    & $uv pip install --python $Py fastapi uvicorn httpx pyyaml psutil | Out-Null
  }
  $smi = Find-NvidiaSmi
  Write-Sup "start: settings from $SettingsSource" | Out-Null
  if (-not $Preload) {
    # Nothing loads now; every later load passes the engine's own admission,
    # whose headroom is the same host-safe reserve.
    $enginePid = Start-Engine 0 $smi '' 0 '' $false
    return Write-Sup "started pid $enginePid on :$Port (no preload)"
  }
  $bin = Get-LlamaServerBin
  $fit = if ($bin) { Join-Path (Split-Path $bin) 'llama-fit-params.exe' } else { '' }
  $maxSlots = Get-SlotCount
  $skip = -1
  for ($attempt = 0; ; $attempt++) {
    $pa = @('plan', '--port', "$Port", '--preload', $Preload, '--fit-bin', $fit, '--skip-through', "$skip")
    if ($maxSlots) { $pa += @('--max-slots', "$maxSlots") }
    if ($Ctx -gt 0) { $pa += @('--fixed-ctx', "$Ctx") }
    $raw = Invoke-Planner $pa
    if (-not $raw) { throw (Write-Sup "start REFUSED: the VRAM planner returned nothing (run: $Py -m jarvis_prime.engine.vram_policy plan --preload $Preload)") }
    [IO.File]::WriteAllText($PlanFile, $raw)
    $plan = $raw | ConvertFrom-Json
    foreach ($l in $plan.receipt) { Write-Sup "plan: $l" | Out-Null }
    if (-not $plan.ok) { throw (Write-Sup "start REFUSED (fail closed): $($plan.reason)") }
    $r = $plan.rung
    $enginePid = Start-Engine $plan.ctx_per_slot $smi $r.model $r.slots $plan.extra_args $true
    if (-not (Wait-Resident $r.model)) {
      Stop-Engine | Out-Null
      throw (Write-Sup "start FAILED: $($r.model) not resident within ${ResidentWaitSeconds}s; engine stopped (the host floor cannot be verified)")
    }
    $free = Get-FreeVramMiB $smi
    $v = $null
    if ($null -ne $free) {
      $vraw = Invoke-Planner @('verify', '--port', "$Port", '--plan', $PlanFile, '--free', "$free")
      if ($vraw) { $v = $vraw | ConvertFrom-Json }
    }
    if (-not $v) {
      Stop-Engine | Out-Null
      throw (Write-Sup "start FAILED: free VRAM after load unreadable; engine stopped (the host floor cannot be verified)")
    }
    $desc = "$($r.model), ctx/slot=$($plan.ctx_per_slot) x $($r.slots) slots, kv $($r.kv), mtp $(if ($r.mtp) { 'on' } else { 'off' })"
    if ($v.ok) { return Write-Sup "started pid $enginePid on :$Port ($desc); $($v.note)" }
    Write-Sup "post-load check: $($v.note) [$desc]; engine stopped" | Out-Null
    Stop-Engine | Out-Null
    if ($attempt -ge [int]$plan.max_post_load_retries) {
      throw (Write-Sup "start REFUSED (fail closed): the host floor was breached on $($attempt + 1) load(s); deficits are recorded in $CalFile")
    }
    $skip = [int]$plan.rung_index
    Write-Sup "retrying below rung $skip with the corrected calibration" | Out-Null
  }
}

switch ($Action) {
  'status' {
    if (Test-Serving) {
      $h = Invoke-RestMethod "http://127.0.0.1:$Port/health" -TimeoutSec 5
      "serving on :$Port pid=$(Get-EnginePid) lease=$($h.lease.state) resident=" + (($h.resident | ForEach-Object { "$($_.name)(ctx=$($_.ctx))" }) -join ',') + " gpu_free=$($h.gpu.free_mib)MiB"
      exit 0
    }
    "not serving on :$Port"; exit 3
  }
  'stop' { Stop-Engine; exit 0 }
  'start' {
    try { Invoke-Start; exit 0 } catch { "$_"; exit 1 }
  }
  'ensure' {
    # Supervisor: heal only a DOWN surface. A trainer holding the lease keeps
    # the surface up (state=released), so a lease is never fought.
    if (Test-Serving) { exit 0 }
    Start-Sleep 5   # a just-launched engine may be seconds from answering
    if (Test-Serving) { exit 0 }
    $stale = Get-EnginePid
    if ($stale) { Write-Sup "ensure: pid $stale alive but :$Port not answering; restarting" | Out-Null; Stop-Engine | Out-Null }
    else { Write-Sup "ensure: :$Port down; starting" | Out-Null }
    try { Write-Sup "ensure: $(Invoke-Start)" | Out-Null; exit 0 } catch { Write-Sup "ensure: start failed: $_" | Out-Null; exit 1 }
  }
  'register' {
    # conhost --headless: the 5-minute supervisor tick must not flash a window.
    $ps = "$env:WINDIR\System32\WindowsPowerShell\v1.0\powershell.exe"
    $argList = "--headless `"$ps`" -NoProfile -NonInteractive -ExecutionPolicy Bypass -File `"$PSCommandPath`" -Action ensure -Port $Port"
    $act = New-ScheduledTaskAction -Execute "$env:WINDIR\System32\conhost.exe" -Argument $argList -WorkingDirectory $Repo
    $logon = New-ScheduledTaskTrigger -AtLogOn -User "$env:USERDOMAIN\$env:USERNAME"
    $tick = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(1) -RepetitionInterval (New-TimeSpan -Minutes 5)
    $set = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -StartWhenAvailable -AllowStartIfOnBatteries `
      -DontStopIfGoingOnBatteries -ExecutionTimeLimit (New-TimeSpan -Minutes 15)
    $prin = New-ScheduledTaskPrincipal -UserId "$env:USERDOMAIN\$env:USERNAME" -LogonType Interactive -RunLevel Limited
    Register-ScheduledTask -TaskName $TaskName -Action $act -Trigger @($logon, $tick) -Settings $set -Principal $prin -Force |
      Out-Null
    "registered scheduled task '$TaskName' (at logon + every 5 min: -Action ensure)"
    exit 0
  }
  'unregister' {
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false -ErrorAction SilentlyContinue
    "unregistered '$TaskName'"; exit 0
  }
}
