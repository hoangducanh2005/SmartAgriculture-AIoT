# Firmware ESP32-CAM

Tài liệu cho người sửa mã nguồn. Cài đặt, nối dây và cách dùng: [firmware/README.md](../README.md).

## Cấu trúc

| Tệp | Nhiệm vụ |
|---|---|
| `src/main.cpp` | Chu kỳ chụp, hàng đợi trên thẻ, tải ảnh, MQTT, ngủ sâu |
| `include/camera_settings.h` | Các trường hiện trên trang cấu hình |
| `include/cloudinary_upload.h` | Tạo yêu cầu tải ảnh và kiểm tra phản hồi |
| `configure_wifi.py` | Tạo mật khẩu điểm phát trong `.env.wifi` khi build |
| `cloudinary_postman.py`, `cloudinary_config.py`, `postman/` | Thử Cloudinary bằng Postman, không cần bo |
| `tests/` | Kiểm tra chạy trên máy tính |
| [`../lib/AIoTConfig`](../lib/AIoTConfig/README.md) | Wi-Fi và trang cấu hình dùng chung |

## Build

Chạy tại `firmware/esp32cam` trong terminal của PlatformIO. Trong PowerShell thường, thay `pio` bằng `& "$HOME\.platformio\penv\Scripts\pio.exe"`.

```powershell
pio run
pio run -t upload --upload-port COM5
pio device monitor --port COM5 --baud 115200
```

## Dữ liệu trên thẻ và NVS

Thẻ dùng chế độ SPI trên khe có sẵn. Không nối thêm dây vào GPIO 2, 13, 14, 15. Hàng đợi nằm trong `/camcloud`:

| Tệp | Ý nghĩa |
|---|---|
| `0000000001.jpg` | Ảnh chưa tải lên |
| `0000000001.jpg.url` | Ảnh đã tải lên, URL chờ gửi MQTT |
| `0000000001.jpg.time` | Giờ chụp |

Tối đa 96 mục. Khi đầy, bo không ghi đè ảnh cũ mà thử gửi thẳng ảnh mới. Mất nguồn giữa lúc tải và lúc lưu URL có thể làm một ảnh được tải hai lần.

Khi còn ảnh chờ, bo không cho đổi cloud name, mã thiết bị và mã cây, để ảnh cũ không bị gán nhầm.

| NVS | Nội dung |
|---|---|
| `cam-config` | MQTT, Cloudinary, mã thiết bị, mã cây |
| `cam-wifi` | Tối đa 5 mạng Wi-Fi |
| `camcloud` | Số thứ tự ảnh, chu kỳ chụp, trạng thái bật/tắt |

## Thử Cloudinary không cần bo

Sao chép `.env.example` thành `.env`, điền cloud name và preset. Tệp này không được đưa vào firmware.

```powershell
python -B cloudinary_postman.py
```

Lệnh tạo collection tại `.pio/postman/` để mở trong Postman. Nếu có Postman CLI và Pillow, thêm `--sample` để tải một ảnh mẫu hoặc `--send .\anh.jpg` để tải ảnh của bạn. Mỗi lần chạy đăng một ảnh thật lên tài khoản.

Kiểm tra "Đủ số byte" có thể không đạt khi tài khoản Cloudinary tự nén ảnh lúc trả về. Ảnh gốc vẫn được lưu đủ và firmware không bị ảnh hưởng.

## Kiểm tra trên máy tính

Chạy `pio run` một lần để có thư viện. Trên Windows, dùng `g++` của MSYS2 UCRT64 và đặt `C:\msys64\ucrt64\bin` đầu `PATH`.

```powershell
python -B -m unittest discover -s tests
g++ -std=c++17 -Wall -Wextra -Iinclude -I.pio/libdeps/cloudinary/ArduinoJson/src tests/cloudinary_upload_test.cpp -o .pio/cloudinary_upload_test.exe
.\.pio\cloudinary_upload_test.exe
```

Chương trình C++ không in gì khi đạt.
