# ESP32-CAM, Cloudinary và MQTT

ESP32-CAM chụp ảnh cây mỗi giờ, tải lên Cloudinary rồi gửi link qua MQTT cho backend. Giữa hai lần chụp, bo ngủ sâu. Khi mất mạng, ảnh được giữ trên thẻ microSD và gửi bù sau.

```mermaid
flowchart LR
  CAM[ESP32-CAM] -->|1. Ảnh, HTTPS| CLD[Cloudinary]
  CLD -->|2. URL| CAM
  CAM -->|3. URL, mã cây, giờ chụp| MQ[MQTT Broker]
  MQ -->|4. URL| BE[Backend]
  BE -->|5. Tải ảnh| CLD
```

## 1. Chuẩn bị

- AI Thinker ESP32-CAM, thẻ microSD FAT32, ESP32 DevKit để nạp, nguồn 5V 2A.
- VS Code có PlatformIO, Docker Desktop.
- Wi-Fi **2,4 GHz**.
- **Cloud name** và **upload preset** của nhóm. Người quản lý tạo preset **Unsigned** trong Cloudinary, mục Settings → Upload → Upload Presets.

## 2. Chạy broker

Nối máy tính vào **cùng Wi-Fi với bo**, bật Docker Desktop, chạy tại thư mục `broker`:

```powershell
powershell -ExecutionPolicy Bypass -File .\setup-lan.ps1
```

Ghi lại **MQTT host** mà script in ra.

| Tài khoản | Mật khẩu | Dùng cho |
|---|---|---|
| `admin` | `123` | Quản trị |
| `esp32_cam` | `123` | ESP32-CAM |
| `esp32` | `123` | Bo cảm biến, bơm |
| `backend` | `123` | Server |

Mật khẩu này chỉ để thử trong mạng riêng. Ở mạng có người lạ, thêm `-RandomPasswords`. Khi ghép hệ thống, mọi bo và backend phải dùng chung **một** broker.

## 3. Nạp firmware

| ESP32 DevKit | Nối tới |
|---|---|
| EN | GND của DevKit |
| RX0 | U0R của ESP32-CAM |
| TX0 | U0T của ESP32-CAM |
| GND, 5V | GND, 5V của ESP32-CAM |

1. Nối **IO0–GND** trên ESP32-CAM, bấm **RST** trên ESP32-CAM.
2. Chạy tại `firmware/esp32cam`, thay COM5 theo máy:

   ```powershell
   pio run -t upload --upload-port COM5
   ```

3. Tháo **IO0–GND**, bấm **RST**.

## 4. Nhập cấu hình

1. Nối điện thoại hoặc laptop vào Wi-Fi **`AIoT-CAM-XXXXXX`**. Mật khẩu nằm trong `firmware/esp32cam/.env.wifi`, được tạo khi build.
2. Mở `http://192.168.4.1/device`, điền rồi bấm **Lưu**:

   | Mục | Giá trị |
   |---|---|
   | MQTT host | IP ở bước 2 |
   | MQTT port, TLS | `8883`, Bật |
   | MQTT username, password | `esp32_cam`, `123` |
   | Chứng chỉ CA | Toàn bộ nội dung `broker/mosquitto/config/certs/ca.crt` |
   | Cloud name, upload preset | Của nhóm |
   | Mã thiết bị, mã cây | Ví dụ `esp32-cam-01`, `plant01` |

3. Mở `http://192.168.4.1/0wifi`, nhập tên và mật khẩu Wi-Fi rồi bấm **Save**.

Trang mở 5 phút, hết giờ thì bấm RST. Để sửa cấu hình sau này, mở Serial Monitor, bấm RST rồi gửi `W` trong 3 giây.

## 5. Kiểm tra

```powershell
pio device monitor --port COM5 --baud 115200
```

Bấm RST. Chạy đúng khi có `Cloudinary URL saved`, `MQTT: connected` và `Broker acknowledged Cloudinary URL`.

Backend nhận trên topic `garden/plant01/image`:

```json
{"deviceId":"esp32-cam-01","plantId":"plant01","imageUrl":"https://res.cloudinary.com/...jpg","capturedAt":"2026-12-18T16:31:52Z"}
```

`capturedAt` là giờ UTC và có thể rỗng. Một tin có thể đến nhiều lần, nên loại trùng theo `imageUrl`.

Đổi chu kỳ chụp (5–1440 phút): gửi retained `{"captureInterval":60}` tới `garden/plant01/camera/config`.

## 6. Lỗi thường gặp

| Hiện tượng | Cách xử lý |
|---|---|
| Không thấy `AIoT-CAM` | Tháo IO0–GND, bấm RST trên **ESP32-CAM**, chờ 30 giây |
| `AIoT-CAM` vẫn còn sau khi Save | Sai tên hoặc mật khẩu Wi-Fi, hoặc mạng 5 GHz |
| `MQTT connection failed` | Máy và bo phải cùng Wi-Fi. Nếu IP máy đổi, chạy lại `setup-lan.ps1` và sửa MQTT host trên bo |
| `Brownout detector was triggered` | Dùng nguồn mạnh hơn, dây 5V và GND ngắn |
| `SD unavailable` | Ngắt nguồn, lắp lại thẻ |
| Không nạp được | Kiểm tra IO0–GND, bấm RST, đóng Serial Monitor |

Ảnh trên Cloudinary xem được công khai qua link, không chĩa camera vào người, màn hình hay giấy tờ.

Chi tiết: [mã nguồn camera](esp32cam/README.md), [module cấu hình](lib/AIoTConfig/README.md), [broker và topic](../broker/README.md).
