# Run from any directory; creates new outputs instead of overwriting the completed pilot.
param([string]$Tag = 'replay')
$ErrorActionPreference = 'Stop'
$ExperimentRoot = $PSScriptRoot
$CheckoutRoot = (Resolve-Path (Join-Path $ExperimentRoot '../..')).Path
$ProjectRoot = (Resolve-Path (Join-Path $CheckoutRoot '..')).Path
$Dataset = Join-Path $ProjectRoot 'PINN/runs/airfoil_local/prepared.npz'
$Encoder = Join-Path $ProjectRoot 'PINN/runs/airfoil_local/later_cycle/frozen_encoder.pt'
$Protocol = Join-Path $ProjectRoot 'PINN/runs/airfoil_local/later_cycle/protocol.json'
$Reproduction = Join-Path $ExperimentRoot "base_reproduction_$Tag"
$Pilot = Join-Path $ExperimentRoot "pilot_$Tag"
python (Join-Path $ExperimentRoot 'core.py')
if ($LASTEXITCODE -ne 0) { throw 'Synthetic smoke test failed' }
python (Join-Path $ExperimentRoot 'run.py') --data $Dataset --encoder $Encoder --protocol $Protocol --out $Reproduction --reproduce-only
if ($LASTEXITCODE -ne 0) { throw 'Base reproduction failed' }
python (Join-Path $ExperimentRoot 'run.py') --data $Dataset --encoder $Encoder --protocol $Protocol --out $Pilot --steps 500
if ($LASTEXITCODE -ne 0) { throw 'Pilot failed' }
python (Join-Path $ExperimentRoot 'compare.py') --data $Dataset --encoder $Encoder --pilot $Pilot
if ($LASTEXITCODE -ne 0) { throw 'Fixed blend comparison failed' }
