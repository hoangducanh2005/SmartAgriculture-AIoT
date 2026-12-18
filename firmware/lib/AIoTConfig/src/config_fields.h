#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

namespace aiot {

enum class Kind : uint8_t { Text, Id, Host, Port, Flag, Secret, Pem };

struct Field {
  const char* key;  // NVS key, at most 15 characters.
  const char* label;
  Kind kind;
  const char* fallback = "";
  bool required = false;
  bool lockable = false;  // See DeviceConfig::lock().
};

inline size_t maxLength(Kind kind) {
  return kind == Kind::Pem ? 3000 : kind == Kind::Port ? 5 : kind == Kind::Flag ? 1 : 128;
}

// Returns nullptr when valid, otherwise a message for the setup page.
inline const char* fieldError(const Field& field, const std::string& value) {
  if (value.empty()) return field.required ? "không được để trống" : nullptr;
  if (value.size() > maxLength(field.kind)) return "quá dài";
  const bool pem = field.kind == Kind::Pem;
  for (unsigned char c : value) {
    if ((c < 0x20 && !(pem && c == '\n')) || c == 0x7f) return "chứa ký tự không hợp lệ";
    const bool alnum = (c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
    if (field.kind == Kind::Id && !alnum && c != '-' && c != '_')
      return "chỉ gồm chữ không dấu, số, '-' và '_'";
    if (field.kind == Kind::Host && !alnum && c != '-' && c != '.')
      return "chỉ nhập tên miền hoặc IP, không có mqtt:// hay cổng";
    if (field.kind == Kind::Port && (c < '0' || c > '9')) return "phải là số";
  }
  if (field.kind == Kind::Port) {
    const long port = std::strtol(value.c_str(), nullptr, 10);
    if (port < 1 || port > 65535) return "phải từ 1 đến 65535";
  }
  if (field.kind == Kind::Flag && value != "0" && value != "1") return "không hợp lệ";
  if (pem && (value.rfind("-----BEGIN CERTIFICATE-----", 0) != 0 ||
              value.find("-----END CERTIFICATE-----") == std::string::npos))
    return "không phải chứng chỉ PEM";
  return nullptr;
}

inline std::string cleanInput(Kind kind, std::string value) {
  if (kind == Kind::Secret) return value;
  if (kind == Kind::Pem) {
    std::string lines;
    for (char c : value) if (c != '\r') lines += c;
    value = lines;
  }
  const char* spaces = " \t\r\n";
  const size_t first = value.find_first_not_of(spaces);
  if (first == std::string::npos) return "";
  value = value.substr(first, value.find_last_not_of(spaces) - first + 1);
  return kind == Kind::Pem ? value + "\n" : value;
}

inline std::string escapeHtml(const std::string& value) {
  std::string out;
  for (char c : value) {
    if (c == '&') out += "&amp;";
    else if (c == '<') out += "&lt;";
    else if (c == '>') out += "&gt;";
    else if (c == '"') out += "&quot;";
    else if (c == '\'') out += "&#39;";
    else out += c;
  }
  return out;
}

}  // namespace aiot
