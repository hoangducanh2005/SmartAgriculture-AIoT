#pragma once

#include "DeviceConfig.h"

namespace aiot {

struct WifiOptions {
  const char* apPrefix;    // The board ID is appended, for example AIoT-CAM-12AB34.
  const char* apPassword;  // 8-63 characters.
  const char* storage = "aiot-wifi";
  DeviceConfig* config = nullptr;
  unsigned portalSeconds = 180;
};

// Blocks while the setup page is open. With unattended = true it only tries saved networks.
bool connectWifi(const WifiOptions& options, bool unattended);

}  // namespace aiot
