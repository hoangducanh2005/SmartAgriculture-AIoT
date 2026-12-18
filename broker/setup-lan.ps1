# Mở broker cho các bo cùng mạng Wi-Fi, cổng 8883 có TLS.
# Chạy lại khi IP của máy thay đổi. CA được giữ nguyên nên không phải dán lại trên bo.
param(
  [string]$Ip,
  # Mật khẩu chung để thử trong mạng riêng. Dùng -RandomPasswords khi mạng có người lạ.
  [ValidatePattern('^[A-Za-z0-9_-]{1,64}$')][string]$Password = '123',
  [switch]$RandomPasswords,
  [switch]$ResetPasswords
)
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.Encoding]::UTF8
Set-Location $PSScriptRoot

function Invoke-Docker {
  & docker @args
  if ($LASTEXITCODE -ne 0) { throw "Lệnh docker thất bại: docker $($args[0])" }
}

if (-not $Ip) {
  $route = Get-NetRoute -DestinationPrefix '0.0.0.0/0' -AddressFamily IPv4 |
    Sort-Object { $_.RouteMetric + $_.InterfaceMetric } | Select-Object -First 1
  if (-not $route) { throw 'Máy chưa kết nối mạng.' }
  $Ip = (Get-NetIPAddress -InterfaceIndex $route.InterfaceIndex -AddressFamily IPv4 |
    Select-Object -First 1).IPAddress
}
$parsed = $null
if (-not [Net.IPAddress]::TryParse($Ip, [ref]$parsed)) { throw "IP không hợp lệ: $Ip" }

$config = Join-Path $PSScriptRoot 'mosquitto\config'
$certs = Join-Path $config 'certs'
New-Item -ItemType Directory -Force $certs | Out-Null

$script = @'
set -e
cd /certs
if [ ! -f ca.crt ] || [ ! -f ca.key ]; then
  openssl req -x509 -newkey ec -pkeyopt ec_paramgen_curve:prime256v1 -nodes -days 3650 -subj "/CN=Smart Agriculture local CA" -keyout ca.key -out ca.crt 2>/dev/null
fi
openssl req -new -newkey ec -pkeyopt ec_paramgen_curve:prime256v1 -nodes -subj "/CN=$IP" -keyout server.key -out server.csr 2>/dev/null
printf "basicConstraints=CA:FALSE\nsubjectAltName=IP:%s\n" "$IP" > server.ext
openssl x509 -req -in server.csr -CA ca.crt -CAkey ca.key -CAcreateserial -days 825 -extfile server.ext -out server.crt 2>/dev/null
rm -f server.csr server.ext
# Mosquitto runs as uid 1883.
chown 1883:1883 server.key server.crt
chmod 600 server.key ca.key
openssl verify -CAfile ca.crt server.crt
'@ -replace "`r", ''
$encoded = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($script))
Invoke-Docker run --rm -e "IP=$Ip" -v "${certs}:/certs" --entrypoint sh alpine/openssl -c "echo $encoded | base64 -d | sh"

$accounts = [ordered]@{}
if ($ResetPasswords -or $RandomPasswords -or $PSBoundParameters.ContainsKey('Password') -or -not (Test-Path (Join-Path $config 'passwords'))) {
  $rng = New-Object Security.Cryptography.RNGCryptoServiceProvider
  $lines = 'cd /c && rm -f passwords && touch passwords'
  foreach ($user in 'admin', 'esp32_cam', 'esp32', 'backend') {
    $accounts[$user] = $Password
    if ($RandomPasswords) {
      $bytes = New-Object byte[] 8
      $rng.GetBytes($bytes)
      $accounts[$user] = -join ($bytes | ForEach-Object { $_.ToString('x2') })
    }
    $lines += " && mosquitto_passwd -b passwords $user $($accounts[$user])"
  }
  $lines += ' && chown mosquitto:mosquitto passwords && chmod 600 passwords'
  Invoke-Docker run --rm --user root -v "${config}:/c" eclipse-mosquitto:2 sh -c $lines
}

Invoke-Docker compose -f docker-compose.yml -f docker-compose.lan.yml up -d --force-recreate
Start-Sleep -Seconds 3
Invoke-Docker run --rm -v "${certs}:/certs:ro" --entrypoint sh alpine/openssl -c "echo | openssl s_client -connect ${Ip}:8883 -CAfile /certs/ca.crt -verify_ip $Ip -verify_return_error >/dev/null 2>&1 && echo 'TLS: OK'"

Write-Host "`nĐiền vào Device settings của bo:" -ForegroundColor Green
Write-Host "  MQTT host : $Ip"
Write-Host "  MQTT port : 8883, TLS: Bật"
Write-Host "  Chứng chỉ : toàn bộ nội dung $(Join-Path $certs 'ca.crt')"
if ($accounts.Count) {
  Write-Host "`nTài khoản và mật khẩu (ESP32-CAM dùng 'esp32_cam'):" -ForegroundColor Yellow
  $accounts.GetEnumerator() | ForEach-Object { Write-Host ("  {0,-10} {1}" -f $_.Key, $_.Value) }
} else {
  Write-Host "  Tài khoản : giữ mật khẩu đã có. Quên thì chạy lại với -ResetPasswords"
}
