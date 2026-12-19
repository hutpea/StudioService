# Start Studio: one local API for pictures, meshes, voice and sound effects (see README.md)
#   .\start.ps1                    # ports from studio.toml (8810 and 8800, the old services' ports)
#   .\start.ps1 -Ports 8820        # another port, e.g. a test instance next to a running one
# Nothing loads at start: each backend starts on its first job, and only one heavy model is on the GPU at a time.
param([string]$Ports = "")
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
if ($Ports) { $env:STUDIO_PORTS = $Ports }
& "$here\envs\gateway\Scripts\python.exe" "$here\server.py"
