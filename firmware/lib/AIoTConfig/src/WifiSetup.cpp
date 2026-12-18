#include "WifiSetup.h"

#include <Arduino.h>
#include <Preferences.h>
#include <WiFi.h>
#include <WiFiManager.h>
#include <esp_wifi.h>

#include "wifi_profiles.h"

namespace aiot {
namespace {

constexpr uint32_t kConnectBudgetMs = 20000;
constexpr char kProfilesKey[] = "profiles-v1";

bool join(const Network& network, uint32_t timeoutMs) {
  WiFi.begin(network.ssid, network.password);
  const uint32_t start = millis();
  while (millis() - start < timeoutMs) {
    if (WiFi.status() == WL_CONNECTED) return true;
    delay(100);
  }
  WiFi.disconnect();
  return false;
}

bool connectKnown(const Profiles& profiles, bool unattended) {
  const Network* saved = profiles.saved;
  if (!saved[0].ssid[0]) return false;
  if (!saved[1].ssid[0]) return join(saved[0], kConnectBudgetMs);

  const uint32_t start = millis();
  // Skip a full scan on the usual unattended start at the same location.
  if (unattended && join(saved[0], 8000)) return true;

  bool visible[kMaxNetworks]{};
  size_t remaining = 0;
  const int found = WiFi.scanNetworks();
  for (int i = 0; i < found; ++i) {
    const String ssid = WiFi.SSID(i);
    const bool open = WiFi.encryptionType(i) == WIFI_AUTH_OPEN;
    for (size_t j = unattended ? 1 : 0; j < kMaxNetworks; ++j) {
      if (!visible[j] && saved[j].ssid[0] && ssid == saved[j].ssid &&
          open == (saved[j].password[0] == 0)) {
        visible[j] = true;
        ++remaining;
      }
    }
  }
  WiFi.scanDelete();
  for (size_t j = 0; j < kMaxNetworks; ++j) {
    if (!visible[j]) continue;
    const uint32_t elapsed = millis() - start;
    if (elapsed >= kConnectBudgetMs) break;
    if (join(saved[j], (kConnectBudgetMs - elapsed) / remaining)) return true;
    --remaining;
  }
  return false;
}

bool setupRequested() {
  Serial.println("Send W within 3 seconds to open the setup page");
  const uint32_t start = millis();
  while (millis() - start < 3000) {
    const int key = Serial.read();
    if (key == 'W' || key == 'w') return true;
    delay(20);
  }
  return false;
}

bool openPortal(const WifiOptions& options) {
  char name[33];
  snprintf(name, sizeof(name), "%.25s-%06lX", options.apPrefix,
           static_cast<unsigned long>((ESP.getEfuseMac() >> 24) & 0xffffff));
  WiFiManager manager;
  manager.setDebugOutput(false);
  manager.setRestorePersistent(false);
  manager.setShowPassword(false);
  manager.setConfigPortalTimeout(options.portalSeconds);
  manager.setAPClientCheck(false);
  manager.setWebPortalClientCheck(false);
  manager.setSaveConnectTimeout(15);
  std::vector<const char*> menu = {"wifi", "exit"};
  if (options.config) {
    menu.insert(menu.begin(), "custom");
    manager.setCustomMenuHTML(
        "<form action='/device' method='get'><button>Device settings</button></form><br/>");
  }
  manager.setMenu(menu);
  // WiFiManager 2.0.17 registers these routes even when hidden from its menu.
  manager.setWebServerCallback([&manager, &options]() {
    for (const char* route : {"/update", "/u", "/erase", "/restart"}) {
      manager.server->on(route, [&manager]() { manager.server->send(404); });
    }
    if (options.config) options.config->attach(*manager.server);
  });
  Serial.printf("Setup: %s, http://192.168.4.1/ (%u s)\n", name, options.portalSeconds);
  return manager.startConfigPortal(name, options.apPassword) && WiFi.status() == WL_CONNECTED;
}

void rememberConnected(Preferences& store, Profiles& profiles) {
  wifi_config_t config{};
  if (esp_wifi_get_config(WIFI_IF_STA, &config) != ESP_OK || !config.sta.ssid[0]) {
    Serial.println("Wi-Fi connected but could not read network settings");
    return;
  }
  Network current{};
  memcpy(current.ssid, config.sta.ssid, sizeof(config.sta.ssid));
  memcpy(current.password, config.sta.password, sizeof(config.sta.password));
  if (profiles.remember(current) &&
      store.putBytes(kProfilesKey, &profiles, sizeof(profiles)) != sizeof(profiles)) {
    Serial.println("Wi-Fi connected but could not save network settings");
  }
}

}  // namespace

bool connectWifi(const WifiOptions& options, bool unattended) {
  Preferences store;
  Profiles profiles;
  const bool writable = store.begin(options.storage, false);
  if (!writable) Serial.println("Wi-Fi storage unavailable");
  if (writable && store.isKey(kProfilesKey) &&
      (store.getBytes(kProfilesKey, &profiles, sizeof(profiles)) != sizeof(profiles) ||
       !profiles.valid())) {
    profiles = {};
    Serial.println("Ignoring invalid Wi-Fi settings");
  }

  // Only our validated NVS list should survive a failed portal submission.
  WiFi.persistent(false);
  WiFi.mode(WIFI_STA);
  WiFi.setSleep(true);
  WiFi.setAutoReconnect(false);
  const auto incomplete = [&options]() { return options.config && !options.config->complete(); };
  const bool forceSetup =
      !unattended && (incomplete() || (profiles.saved[0].ssid[0] && setupRequested()));
  bool connected = !forceSetup && connectKnown(profiles, unattended);
  if (!connected && !unattended) {
    connected = openPortal(options);
    if (connected && incomplete()) {
      // Wi-Fi was saved first, which closes the page. Reopen it for the other settings.
      if (writable) rememberConnected(store, profiles);
      openPortal(options);
      connected = WiFi.status() == WL_CONNECTED;
    }
    // Exit is also used after changing only the device settings.
    if (!connected) connected = connectKnown(profiles, false);
  }
  if (connected) {
    WiFi.setAutoReconnect(true);
    if (writable) rememberConnected(store, profiles);
    Serial.print("Wi-Fi connected: ");
    Serial.println(WiFi.localIP());
  } else {
    WiFi.mode(WIFI_OFF);
    Serial.println("Wi-Fi offline");
  }
  if (writable) store.end();
  return connected;
}

}  // namespace aiot
