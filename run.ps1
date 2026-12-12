<#
.SYNOPSIS
Helper runner for FraudX tasks on Windows PowerShell.
Usage: .\run.ps1 <task>
Tasks: install, eda, baseline, models, threshold, ablation, explain, drift, results, train, test, api, dashboard
#>

param(
    [Parameter(Mandatory = $true)]
    [string]$Task
)

switch ($Task) {
    "install"   { python -m pip install -r requirements.txt }
    "eda"       { python -m src.eda }
    "baseline"  { python -m src.baseline }
    "models"    { python -m src.models }
    "threshold" { python -m src.threshold }
    "ablation"  { python -m src.ablation_iforest }
    "explain"   { python -m src.explain }
    "drift"     { python -m src.drift }
    "results"   { python -m src.make_results }
    "train"     { python -m src.ablation_iforest; if ($?) { python -m src.explain }; if ($?) { python -m src.make_results } }
    "test"      { python -m pytest -v }
    "api"       { python -m uvicorn app.api:app --reload }
    "dashboard" { python -m streamlit run app/dashboard.py }
    default     { Write-Host "Unknown task: $Task. Try: install, eda, baseline, models, threshold, ablation, explain, drift, results, train, test, api, dashboard" }
}
