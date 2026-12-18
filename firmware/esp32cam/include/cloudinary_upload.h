#pragma once

#include <ArduinoJson.h>
#include <algorithm>
#include <cstring>
#include <string>

namespace cloudinary {

// HTTPClient reads the prefix, existing SD file (or camera buffer) and suffix
// through one Stream. The JPEG is never copied into a second full-size buffer.
template <typename Input>
class Multipart final : public Input {
 public:
  Multipart(Input& jpeg, size_t size, const char* preset, const char* boundary)
      : jpeg_(jpeg), remaining_(size),
        head_(std::string("--") + boundary +
              "\r\nContent-Disposition: form-data; name=\"upload_preset\"\r\n\r\n" +
              preset + "\r\n--" + boundary +
              "\r\nContent-Disposition: form-data; name=\"file\"; filename=\"plant.jpg\""
              "\r\nContent-Type: image/jpeg\r\n\r\n"),
        tail_(std::string("\r\n--") + boundary + "--\r\n") {}

  size_t size() const { return head_.size() + remaining_ + tail_.size(); }
  int available() override {
    if (failed_) return -1;  // Stop HTTPClient on an interrupted SD read.
    return int(head_.size() - headPos_ + remaining_ + tail_.size() - tailPos_);
  }
  int peek() override {
    if (failed_) return -1;
    if (headPos_ < head_.size()) return head_[headPos_];
    if (remaining_) return jpeg_.peek();
    return tailPos_ < tail_.size() ? tail_[tailPos_] : -1;
  }
  int read() override {
    uint8_t byte;
    return readBytes(&byte, 1) ? byte : -1;
  }
  size_t readBytes(uint8_t* dst, size_t count) override {
    if (failed_ || count == 0) return 0;
    size_t written = copy(head_, headPos_, dst, count);
    if (remaining_ && written < count) {
      const size_t need = std::min(remaining_, count - written);
      const size_t n = jpeg_.readBytes(dst + written, need);
      remaining_ -= n;
      written += n;
      if (n != need) {
        failed_ = true;
        return written;
      }
    }
    if (!remaining_) written += copy(tail_, tailPos_, dst + written, count - written);
    return written;
  }
  void flush() override {}
  size_t write(uint8_t) override { return 0; }

 private:
  static size_t copy(const std::string& s, size_t& pos, uint8_t* dst, size_t count) {
    size_t n = std::min(s.size() - pos, count);
    std::memcpy(dst, s.data() + pos, n);
    pos += n;
    return n;
  }
  Input& jpeg_;
  size_t remaining_;
  const std::string head_, tail_;
  size_t headPos_ = 0, tailPos_ = 0;
  bool failed_ = false;
};

inline bool validUrl(const char* url, const char* cloud) {
  if (!url || std::strlen(url) > 1200 || std::strpbrk(url, " \t\r\n\"\\?#")) return false;
  const auto prefix = std::string("https://res.cloudinary.com/") + cloud + "/image/upload/";
  return std::strncmp(url, prefix.c_str(), prefix.size()) == 0 && url[prefix.size()] != 0;
}

inline std::string parseResponse(const char* body, const char* cloud, size_t jpegBytes) {
  JsonDocument filter, data;
  for (auto key : {"secure_url", "bytes", "resource_type", "format"}) filter[key] = true;
  if (deserializeJson(data, body, DeserializationOption::Filter(filter)) ||
      data["resource_type"] != "image" ||
      (data["format"] != "jpg" && data["format"] != "jpeg") ||
      data["bytes"].as<size_t>() != jpegBytes) return {};
  const char* url = data["secure_url"];
  return validUrl(url, cloud) ? std::string(url) : std::string();
}

}  // namespace cloudinary
