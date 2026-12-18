# AIoTConfig

Module cấu hình dùng chung cho các bo ESP32 của nhóm. Người dùng nhập Wi-Fi và thông số thiết bị trên điện thoại. Bo lưu trong NVS nên không cần sửa code hay nạp lại.

## Dùng trong firmware mới

`platformio.ini`, với firmware đặt tại `firmware/<tên>`:

```ini
lib_extra_dirs = ../lib
lib_deps = tzapu/WiFiManager@2.0.17
```

Khai báo các trường cần dùng:

```cpp
#include <WifiSetup.h>

aiot::DeviceConfig config("node-config", {
    {"mqttHost", "MQTT host", aiot::Kind::Host, "", true},
    {"mqttPort", "MQTT port", aiot::Kind::Port, "8883", true},
    {"mqttPass", "MQTT password", aiot::Kind::Secret},
});

void setup() {
  Serial.begin(115200);
  config.load();
  aiot::WifiOptions wifi{"AIoT-NODE", "mat-khau-diem-phat"};
  wifi.config = &config;
  if (aiot::connectWifi(wifi, false) && config.complete()) {
    // config.get("mqttHost"), config.port("mqttPort")
  }
}
```

Mỗi trường gồm: khóa NVS (tối đa 15 ký tự), nhãn, kiểu, giá trị mặc định, bắt buộc, có thể khóa.

| Kiểu | Giá trị |
|---|---|
| `Text` | Chữ bất kỳ |
| `Id` | Chữ không dấu, số, `-`, `_`. Dùng cho mã thiết bị, mã cây, vì các mã này nằm trong topic |
| `Host` | Tên miền hoặc IP |
| `Port` | 1–65535 |
| `Flag` | Bật/tắt, đọc bằng `config.flag()` |
| `Secret` | Mật khẩu. Trang không hiện lại giá trị cũ, để trống là giữ nguyên |
| `Pem` | Chứng chỉ CA, tối đa 3000 ký tự |

## Lưu ý

- Trang cấu hình mở khi thiếu trường bắt buộc, không kết nối được Wi-Fi, hoặc gửi `W` qua Serial lúc khởi động.
- `connectWifi(wifi, false)` **chặn chương trình** khi trang đang mở, mặc định tối đa 180 giây mỗi lần. Với bo điều khiển bơm, tắt bơm trước khi gọi. Khi đang vận hành, dùng `connectWifi(wifi, true)` để chỉ thử mạng đã lưu.
- `config.lock(true)` chặn đổi các trường có thể khóa đã có giá trị, ví dụ khi còn dữ liệu chờ gửi.
- NVS mặc định không mã hóa. Cấp tài khoản MQTT riêng cho từng bo, không lưu Cloudinary API Secret.

## Kiểm tra trên máy tính

Chạy tại `firmware/lib/AIoTConfig`. Trên Windows, dùng `g++` của MSYS2 UCRT64 và đặt `C:\msys64\ucrt64\bin` đầu `PATH`.

```powershell
g++ -std=c++17 -Wall -Wextra -Werror -Isrc tests/config_fields_test.cpp -o config_fields_test.exe
g++ -std=c++17 -Wall -Wextra -Werror -Isrc tests/wifi_profiles_test.cpp -o wifi_profiles_test.exe
g++ -std=c++17 -Wall -Wextra -Werror -Isrc -Itests/stubs tests/device_config_test.cpp src/DeviceConfig.cpp -o device_config_test.exe
```

Chạy từng tệp `.exe`. Không in gì và mã thoát 0 là đạt.
