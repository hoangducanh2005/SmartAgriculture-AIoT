#pragma once

#include <cstddef>
#include <cstring>

namespace aiot {

constexpr size_t kMaxNetworks = 5;

// Fixed-size NVS record. Include room for a terminator even at the Wi-Fi limits.
struct Network {
  char ssid[33];
  char password[65];
};

struct Profiles {
  Network saved[kMaxNetworks]{};

  bool valid() const {
    for (const auto& entry : saved) {
      if (entry.ssid[32] || entry.password[64]) return false;
    }
    return true;
  }

  // Only call after a successful connection. Avoid flash writes on normal wakes.
  bool remember(Network current) {
    if (!current.ssid[0] || current.ssid[32] || current.password[64]) return false;
    size_t slot = 0;
    while (slot < kMaxNetworks - 1 && saved[slot].ssid[0] &&
           std::strcmp(saved[slot].ssid, current.ssid) != 0) ++slot;
    if (!slot && std::strcmp(saved[0].ssid, current.ssid) == 0 &&
        std::strcmp(saved[0].password, current.password) == 0) return false;
    std::memmove(saved + 1, saved, slot * sizeof(Network));
    saved[0] = current;
    return true;
  }
};

}  // namespace aiot
