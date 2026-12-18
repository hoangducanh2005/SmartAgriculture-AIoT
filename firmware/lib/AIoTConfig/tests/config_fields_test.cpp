#undef NDEBUG
#include "config_fields.h"

#include <cassert>

using namespace aiot;

static bool ok(Kind kind, const std::string& value, bool required = false) {
  return !fieldError({"k", "K", kind, "", required}, cleanInput(kind, value));
}

int main() {
  assert(ok(Kind::Text, "") && !ok(Kind::Text, "  ", true));
  assert(ok(Kind::Host, " broker.example.com ") && ok(Kind::Host, "192.168.1.10"));
  assert(!ok(Kind::Host, "mqtt://broker") && !ok(Kind::Host, "broker:8883"));
  assert(ok(Kind::Port, "1") && ok(Kind::Port, "65535"));
  for (auto bad : {"0", "65536", "-1", "18x"}) assert(!ok(Kind::Port, bad));
  assert(ok(Kind::Id, "esp32-cam_01"));
  for (auto bad : {"a/b", "garden/+", "#", "a b", "cây"}) assert(!ok(Kind::Id, bad));
  assert(ok(Kind::Id, std::string(128, 'a')) && !ok(Kind::Id, std::string(129, 'a')));
  assert(ok(Kind::Flag, "0") && ok(Kind::Flag, "1") && !ok(Kind::Flag, "2"));
  assert(cleanInput(Kind::Secret, " p ") == " p " && !ok(Kind::Secret, "a\nb"));

  const std::string pem = "-----BEGIN CERTIFICATE-----\r\nAA==\r\n-----END CERTIFICATE-----";
  const std::string clean = cleanInput(Kind::Pem, pem);
  assert(ok(Kind::Pem, pem) && ok(Kind::Pem, "") && !ok(Kind::Pem, "AA=="));
  assert(clean.find('\r') == std::string::npos && clean.back() == '\n');
  assert(cleanInput(Kind::Pem, clean) == clean);
  assert(escapeHtml("<a b='\"&'>") == "&lt;a b=&#39;&quot;&amp;&#39;&gt;");
}
