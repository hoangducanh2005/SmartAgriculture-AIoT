#pragma once

#include <DeviceConfig.h>
#include <WiFi.h>
#include <WiFiClientSecure.h>

// Everything here is entered on the setup page, so one build serves the whole team.
inline aiot::DeviceConfig deviceConfig("cam-config", {
    {"mqttHost", "MQTT host", aiot::Kind::Host, "", true},
    {"mqttPort", "MQTT port", aiot::Kind::Port, "8883", true},
    {"mqttTls", "MQTT TLS", aiot::Kind::Flag, "1", true},
    {"mqttUser", "MQTT username", aiot::Kind::Text},
    {"mqttPass", "MQTT password", aiot::Kind::Secret},
    {"mqttCa", "Chứng chỉ CA của broker (chỉ khi tự ký)", aiot::Kind::Pem},
    {"cloud", "Cloudinary cloud name", aiot::Kind::Id, "", true, true},
    {"preset", "Cloudinary upload preset (Unsigned)", aiot::Kind::Id, "", true},
    {"deviceId", "Mã thiết bị", aiot::Kind::Id, "", true, true},
    {"plantId", "Mã cây", aiot::Kind::Id, "", true, true},
});

namespace settings {
inline const char* deviceId() { return deviceConfig.get("deviceId"); }
inline const char* plantId() { return deviceConfig.get("plantId"); }
inline const char* mqttHost() { return deviceConfig.get("mqttHost"); }
inline uint16_t mqttPort() { return deviceConfig.port("mqttPort"); }
inline const char* mqttUser() { return deviceConfig.get("mqttUser"); }
inline const char* mqttPassword() { return deviceConfig.get("mqttPass"); }
inline Client& mqttTransport() {
  static WiFiClient plain;
  static WiFiClientSecure tls;
  if (!deviceConfig.flag("mqttTls")) return plain;
  const char* ca = deviceConfig.get("mqttCa");
  if (ca[0]) tls.setCACert(ca);
  else tls.useBuiltinCACertBundle();
  return tls;
}
}  // namespace settings

