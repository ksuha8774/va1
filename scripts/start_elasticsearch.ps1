$ErrorActionPreference = "Stop"

$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$esBinary = Join-Path $projectRoot "runtime\elasticsearch-8.17.2\bin\elasticsearch.bat"
$logDirectory = Join-Path $projectRoot "runtime\es-logs"
$tempDirectory = Join-Path $projectRoot "runtime\es-tmp"

function Test-Elasticsearch {
    try {
        $response = Invoke-WebRequest -Uri "http://127.0.0.1:9200" -UseBasicParsing -TimeoutSec 2
        return $response.StatusCode -eq 200
    }
    catch {
        return $false
    }
}

if (Test-Elasticsearch) {
    Write-Host "[OK] Elasticsearch already running"
    exit 0
}

if (-not (Test-Path -LiteralPath $esBinary)) {
    Write-Host "[WARNING] Bundled Elasticsearch not found"
    exit 0
}

New-Item -ItemType Directory -Force -Path $logDirectory, $tempDirectory | Out-Null
$stdoutLog = Join-Path $logDirectory "console.out.log"
$stderrLog = Join-Path $logDirectory "console.err.log"

$env:TEMP = $tempDirectory
$env:TMP = $tempDirectory
$env:ES_TMPDIR = $tempDirectory
$env:ES_JAVA_OPTS = "-Xms1g -Xmx1g"
$dataDirectory = Join-Path $projectRoot "runtime\es-data"
$arguments = @(
    "-Ediscovery.type=single-node"
    "-Expack.security.enabled=false"
    "-Ehttp.host=127.0.0.1"
    "-Etransport.host=127.0.0.1"
    ('-Epath.data="{0}"' -f $dataDirectory)
    ('-Epath.logs="{0}"' -f $logDirectory)
)
Start-Process -FilePath $esBinary -ArgumentList $arguments `
    -WorkingDirectory $projectRoot `
    -WindowStyle Hidden `
    -RedirectStandardOutput $stdoutLog `
    -RedirectStandardError $stderrLog | Out-Null

$deadline = (Get-Date).AddSeconds(90)
do {
    Start-Sleep -Seconds 2
    if (Test-Elasticsearch) {
        Write-Host "[OK] Elasticsearch started"
        exit 0
    }
} while ((Get-Date) -lt $deadline)

Write-Host "[WARNING] Elasticsearch did not become ready within 90 seconds"
exit 0
