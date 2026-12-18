// Native test with the same ArduinoJson and multipart encoder as the ESP32.
#include "cloudinary_upload.h"
#include <cassert>

struct Input {
  std::string data;
  size_t pos = 0;
  virtual int available() { return int(data.size() - pos); }
  virtual int peek() { return available() ? (uint8_t)data[pos] : -1; }
  virtual int read() { return available() ? (uint8_t)data[pos++] : -1; }
  virtual size_t readBytes(uint8_t* dst, size_t n) {
    n = std::min(n, data.size() - pos);
    std::memcpy(dst, data.data() + pos, n);
    pos += n;
    return n;
  }
  virtual size_t write(uint8_t) { return 0; }
  virtual void flush() {}
};

int main() {
  using cloudinary::Multipart;
  Input file;
  file.data = "\xff\xd8" + std::string(98634, '\0') + "\xff\xd9";
  const std::string expected =
      "--abc\r\nContent-Disposition: form-data; name=\"upload_preset\"\r\n\r\n"
      "cam1\r\n--abc\r\nContent-Disposition: form-data; name=\"file\"; "
      "filename=\"plant.jpg\"\r\nContent-Type: image/jpeg\r\n\r\n" +
      file.data + "\r\n--abc--\r\n";
  for (size_t block : {1, 11, 512, 1460}) {
    file.pos = 0;
    Multipart<Input> body(file, file.data.size(), "cam1", "abc");
    assert(body.size() == expected.size() && body.peek() == '-');
    std::string actual;
    uint8_t buffer[1460];
    while (body.available() > 0) {
      const auto n = body.readBytes(buffer, block);
      assert(n);
      actual.append((char*)buffer, n);
    }
    assert(actual == expected && body.read() == -1);
  }
  Input broken;
  Multipart<Input> shortBody(broken, 100, "cam1", "abc");
  uint8_t bytes[512];
  shortBody.readBytes(bytes, sizeof(bytes));
  assert(shortBody.available() < 0);
  const char* json = R"({"bytes":123,"resource_type":"image","format":"jpg","secure_url":"https://res.cloudinary.com/demo/image/upload/v1/test.jpg"})";
  using cloudinary::parseResponse;
  assert(parseResponse(json, "demo", 123) == "https://res.cloudinary.com/demo/image/upload/v1/test.jpg");
  assert(parseResponse(json, "wrong", 123).empty());
  assert(parseResponse(json, "demo", 124).empty());
  assert(parseResponse("{}", "demo", 123).empty());
  assert(parseResponse("{", "demo", 123).empty());
  assert(!cloudinary::validUrl("http://res.cloudinary.com/demo/image/upload/a.jpg", "demo"));
  assert(!cloudinary::validUrl("https://other.example/demo/image/upload/a.jpg", "demo"));
}
