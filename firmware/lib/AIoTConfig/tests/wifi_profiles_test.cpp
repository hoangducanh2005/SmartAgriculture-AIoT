#include "wifi_profiles.h"

#include <cassert>

using aiot::Network;
using aiot::Profiles;

int main() {
  Profiles profiles;
  assert(profiles.valid() && !profiles.saved[0].ssid[0]);
  assert(!profiles.remember({}));
  Network first{"Home", {}};
  std::memset(first.password, 'a', 12);
  assert(profiles.remember(first));
  assert(!profiles.remember(first));  // No NVS write per photo.
  assert(profiles.remember({"School", {}}));
  assert(profiles.remember({"Phone", {}}));
  assert(profiles.remember(profiles.saved[2]));
  assert(!std::strcmp(profiles.saved[0].ssid, "Home"));
  assert(!std::strcmp(profiles.saved[1].ssid, "Phone"));
  assert(!std::strcmp(profiles.saved[2].ssid, "School"));
  first.password[0] = 'b';
  assert(profiles.remember(first));
  assert(profiles.saved[0].password[0] == 'b' && !profiles.saved[3].ssid[0]);
  assert(profiles.remember({"Office", {}}));
  assert(profiles.remember({"Lab", {}}));
  assert(profiles.remember({"Garden", {}}));
  assert(!std::strcmp(profiles.saved[4].ssid, "Phone"));  // School evicted.
  assert(profiles.remember(profiles.saved[4]));
  assert(!std::strcmp(profiles.saved[0].ssid, "Phone"));
  assert(!std::strcmp(profiles.saved[4].ssid, "Home"));

  Network max{};
  std::memset(max.ssid, 'S', 32);
  std::memset(max.password, 'p', 64);
  assert(profiles.remember(max));
  Profiles restored;
  std::memcpy(&restored, &profiles, sizeof(profiles));
  assert(restored.valid() && !restored.remember(max));
  restored.saved[2].ssid[32] = 'X';
  assert(!restored.valid());
  max.password[64] = 'Y';
  assert(!profiles.remember(max));
  profiles.saved[1] = max;
  assert(!profiles.valid());
}
