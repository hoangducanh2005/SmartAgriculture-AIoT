#pragma once

#include <WebServer.h>

#include <string>
#include <vector>

#include "config_fields.h"

namespace aiot {

// Each firmware declares its own fields. Values live in one NVS namespace.
class DeviceConfig {
 public:
  DeviceConfig(const char* storage, std::vector<Field> fields);

  void load();
  bool complete() const;

  // Pointers stay valid until the next load() or save from the setup page.
  const char* get(const char* key) const;
  uint16_t port(const char* key) const { return atoi(get(key)); }
  bool flag(const char* key) const { return get(key)[0] == '1'; }

  // Refuse changes to lockable fields that already have a value.
  void lock(bool locked) { locked_ = locked; }

  // Serves the settings form at /device.
  void attach(WebServer& server);

 private:
  std::string save(WebServer& server);
  std::string page(WebServer& server, const std::string& error) const;

  const char* storage_;
  std::vector<Field> fields_;
  std::vector<std::string> values_;
  bool locked_ = false;
};

}  // namespace aiot
