# MQTT Broker

Broker Mosquitto chạy bằng Docker, nhận và chuyển tin giữa các bo ESP32 và backend.

## Chạy

Bật Docker Desktop, nối máy vào **cùng Wi-Fi với bo**, mở PowerShell tại thư mục `broker`:

```powershell
powershell -ExecutionPolicy Bypass -File .\setup-lan.ps1
```

Chạy xong, script in ra **MQTT host**. Các bo và backend kết nối bằng:

| Mục | Giá trị |
|---|---|
| Host | IP mà script in ra |
| Port | `8883`, bật TLS |
| Chứng chỉ CA | `mosquitto/config/certs/ca.crt` |

## Tài khoản và topic

Mật khẩu đều là `123`, chỉ dùng để thử trong mạng riêng.

| Tài khoản | Dùng cho | Gửi | Nhận |
|---|---|---|---|
| `esp32_cam` | Camera | `image`, `camera/status` | `camera/config` |
| `esp32` | Cảm biến, bơm | `sensor`, `watering/log`, `device/status` | `ai/result`, `watering/control`, `config` |
| `backend` | Server | Các topic mà bo nhận | Các topic mà bo gửi |
| `admin` | Quản trị | Tất cả | Tất cả |

Tên đầy đủ có dạng `garden/<mã cây>/<topic>`, ví dụ `garden/plant01/image`. Dùng QoS 1.

## Kiểm tra

Cửa sổ 1, chờ tin:

```powershell
docker exec -it smart-agriculture-broker mosquitto_sub -h localhost -u backend -P 123 -t "garden/+/image" -v
```

Cửa sổ 2, gửi thử:

```powershell
docker exec smart-agriculture-broker mosquitto_pub -h localhost -u esp32_cam -P 123 -t garden/test/image -m ok
```

Cửa sổ 1 hiện `garden/test/image ok` là đúng.

## Khi cần

| Tình huống | Cách làm |
|---|---|
| Đổi Wi-Fi hoặc IP máy | Chạy lại script, sửa MQTT host trên bo. Không cần dán lại chứng chỉ |
| Đặt lại mật khẩu về `123` | Thêm `-ResetPasswords` |
| Mạng có người lạ | Thêm `-RandomPasswords` để tạo mật khẩu khó đoán |
| Bo không kết nối được | Kiểm tra cùng Wi-Fi, cho phép Docker qua tường lửa Windows |
| Xem log | `docker compose logs --tail=50` |
| Tắt broker | `docker compose down` |

Khi ghép hệ thống, tất cả phải dùng chung **một** broker. Không mở cổng broker ra Internet.
