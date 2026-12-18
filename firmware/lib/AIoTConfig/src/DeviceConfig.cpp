#include "DeviceConfig.h"

#include <Preferences.h>

namespace aiot {

DeviceConfig::DeviceConfig(const char* storage, std::vector<Field> fields)
    : storage_(storage), fields_(std::move(fields)) {
  for (const auto& field : fields_) values_.push_back(field.fallback);
}

void DeviceConfig::load() {
  Preferences store;
  // Read-write creates the namespace on a new board.
  const bool open = store.begin(storage_, false);
  if (!open) Serial.println("Device settings storage unavailable");
  for (size_t i = 0; i < fields_.size(); ++i) {
    const Field& field = fields_[i];
    values_[i] = field.fallback;
    if (!open || !store.isKey(field.key)) continue;
    const std::string saved = store.getString(field.key, "").c_str();
    if (fieldError(field, saved)) Serial.printf("Ignoring invalid setting: %s\n", field.key);
    else values_[i] = saved;
  }
  if (open) store.end();
}

bool DeviceConfig::complete() const {
  for (size_t i = 0; i < fields_.size(); ++i) {
    if (fieldError(fields_[i], values_[i])) return false;
  }
  return true;
}

const char* DeviceConfig::get(const char* key) const {
  for (size_t i = 0; i < fields_.size(); ++i) {
    if (!strcmp(fields_[i].key, key)) return values_[i].c_str();
  }
  Serial.printf("Unknown setting: %s\n", key);
  return "";
}

std::string DeviceConfig::save(WebServer& server) {
  std::vector<std::string> next = values_;
  for (size_t i = 0; i < fields_.size(); ++i) {
    const Field& field = fields_[i];
    if (!server.hasArg(field.key)) continue;
    const std::string value = cleanInput(field.kind, server.arg(field.key).c_str());
    if (field.kind == Kind::Secret && value.empty()) continue;  // Blank keeps the old one.
    if (const char* error = fieldError(field, value)) return std::string(field.label) + " " + error;
    if (locked_ && field.lockable && !values_[i].empty() && value != values_[i]) {
      return std::string(field.label) + " chưa đổi được vì thiết bị còn dữ liệu chờ gửi";
    }
    next[i] = value;
  }

  Preferences store;
  if (!store.begin(storage_, false)) return "Không mở được bộ nhớ cấu hình";
  bool ok = true;
  for (size_t i = 0; i < fields_.size() && ok; ++i) {
    if (next[i] == values_[i]) continue;
    store.putString(fields_[i].key, next[i].c_str());
    ok = store.isKey(fields_[i].key) && next[i] == store.getString(fields_[i].key, "").c_str();
  }
  store.end();
  load();
  return ok ? "" : "Không ghi được cấu hình, hãy thử lại";
}

std::string DeviceConfig::page(WebServer& server, const std::string& error) const {
  std::string html =
      "<!DOCTYPE html><html lang='vi'><meta charset='utf-8'>"
      "<meta name='viewport' content='width=device-width,initial-scale=1'>"
      "<title>Cấu hình thiết bị</title><style>body{font:16px sans-serif;max-width:480px;"
      "margin:auto;padding:16px}label{display:block;margin-top:14px}input,select,textarea,button"
      "{box-sizing:border-box;width:100%;padding:10px;font-size:16px}button{margin:20px 0}"
      ".e{color:#b00020}</style><h2>Cấu hình thiết bị</h2>";
  if (!error.empty()) html += "<p class='e'>" + escapeHtml(error) + "</p>";
  html += "<form method='post' action='/device'>";
  for (size_t i = 0; i < fields_.size(); ++i) {
    const Field& field = fields_[i];
    const bool secret = field.kind == Kind::Secret;
    // Keep what the user typed after an error. Never send a stored secret back.
    const std::string value =
        secret ? "" : server.hasArg(field.key) ? server.arg(field.key).c_str() : values_[i];
    const std::string attributes = std::string(" name='") + field.key + "' maxlength='" +
                                   std::to_string(maxLength(field.kind)) + "'";
    html += std::string("<label>") + field.label + (field.required ? " *" : "");
    if (field.kind == Kind::Flag) {
      html += std::string("<select name='") + field.key + "'><option value='0'>Tắt</option>" +
              "<option value='1'" + (value == "1" ? " selected" : "") + ">Bật</option></select>";
    } else if (field.kind == Kind::Pem) {
      // No maxlength here: browsers count CRLF, which is removed before validation.
      html += std::string("<textarea rows='4' name='") + field.key + "'>" + escapeHtml(value) +
              "</textarea>";
    } else {
      html += "<input" + attributes + (secret ? " type='password'" : "") +
              (secret && !values_[i].empty() ? " placeholder='Để trống để giữ mật khẩu cũ'" : "") +
              " autocapitalize='off' autocomplete='off' value='" + escapeHtml(value) + "'>";
    }
    html += "</label>";
  }
  return html + "<button>Lưu</button></form><a href='/'>Quay lại</a></html>";
}

void DeviceConfig::attach(WebServer& server) {
  server.on("/device", HTTP_GET, [this, &server]() {
    server.send(200, "text/html; charset=utf-8", page(server, "").c_str());
  });
  server.on("/device", HTTP_POST, [this, &server]() {
    const std::string error = save(server);
    if (!error.empty()) {
      server.send(400, "text/html; charset=utf-8", page(server, error).c_str());
      return;
    }
    Serial.println("Device settings saved");
    server.send(200, "text/html; charset=utf-8",
                "<!DOCTYPE html><meta charset='utf-8'><meta name='viewport' "
                "content='width=device-width'><h2>Đã lưu</h2>"
                "<p><a href='/0wifi'>Tiếp theo: nhập tên Wi-Fi</a></p>"
                "<p><a href='/wifi'>Quét danh sách Wi-Fi (trang có thể treo vài giây)</a></p>"
                "<p>Wi-Fi ở đây đã lưu từ trước? <a href='/exit'>Thoát</a></p>");
  });
}

}  // namespace aiot
