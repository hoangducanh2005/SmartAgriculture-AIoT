#include <Arduino.h>
#include <ArduinoJson.h>
#include <FS.h>
#include <HTTPClient.h>
#include <Preferences.h>
#include <MQTT.h>
#include <SD.h>
#include <WiFi.h>
#include <WiFiClientSecure.h>
#include <esp_camera.h>
#include <esp_sleep.h>
#include <sys/time.h>
#include <time.h>

#include <WifiSetup.h>

#include "camera_settings.h"
#include "wifi_config.h"
#include "cloudinary_upload.h"

namespace {

constexpr uint32_t kDefaultIntervalMinutes = 60;
constexpr uint32_t kMqttTimeoutMs = 10000;
constexpr uint32_t kCameraWarmupMs = 3000;
constexpr uint32_t kConfigWindowMs = 3000;
constexpr uint32_t kMinCaptureIntervalMinutes = 5;
constexpr uint32_t kMaxCaptureIntervalMinutes = 1440;
constexpr char kQueueDir[] = "/camcloud";

RTC_DATA_ATTR uint32_t bootCount = 0;

MQTTClient mqttClient(1536);
Preferences preferences;

String imageTopic;
String statusTopic;
String configTopic;
uint32_t captureIntervalMinutes = kDefaultIntervalMinutes;
bool captureEnabled = true;

camera_config_t cameraConfig() {
  camera_config_t config{};
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer = LEDC_TIMER_0;
  config.pin_d0 = 5;
  config.pin_d1 = 18;
  config.pin_d2 = 19;
  config.pin_d3 = 21;
  config.pin_d4 = 36;
  config.pin_d5 = 39;
  config.pin_d6 = 34;
  config.pin_d7 = 35;
  config.pin_xclk = 0;
  config.pin_pclk = 22;
  config.pin_vsync = 25;
  config.pin_href = 23;
  config.pin_sccb_sda = 26;
  config.pin_sccb_scl = 27;
  config.pin_pwdn = 32;
  config.pin_reset = -1;
  config.xclk_freq_hz = 20000000;
  config.pixel_format = PIXFORMAT_JPEG;
  config.grab_mode = CAMERA_GRAB_LATEST;
  config.fb_location = CAMERA_FB_IN_PSRAM;

  if (psramFound()) {
    config.frame_size = FRAMESIZE_UXGA;
    config.jpeg_quality = 12;
    config.fb_count = 2;
  } else {
    config.frame_size = FRAMESIZE_SVGA;
    config.jpeg_quality = 15;
    config.fb_count = 1;
    config.fb_location = CAMERA_FB_IN_DRAM;
  }
  return config;
}

void powerDownCamera() {
  pinMode(32, OUTPUT); // AI Thinker PWDN is active high
  digitalWrite(32, HIGH);
}

camera_fb_t* captureWithRetry() {
  camera_config_t config = cameraConfig();
  for (int attempt = 1; attempt <= 3; ++attempt) {
    powerDownCamera();
    delay(100 * attempt);
    digitalWrite(32, LOW);
    delay(100);
    esp_err_t result = esp_camera_init(&config);
    if (result == ESP_OK) {
      // Auto exposure and white balance only settle while frames are being read.
      const uint32_t startedAt = millis();
      unsigned skipped = 0;
      camera_fb_t* frame = esp_camera_fb_get();
      while (frame && millis() - startedAt < kCameraWarmupMs) {
        esp_camera_fb_return(frame);
        ++skipped;
        frame = esp_camera_fb_get();
      }
      Serial.printf("Camera warm-up: %u frames\n", skipped);
      if (frame && frame->len) return frame;
      if (frame) esp_camera_fb_return(frame);
      Serial.printf("Camera capture failed %d/3\n", attempt);
      esp_camera_deinit();
    } else {
      Serial.printf("Camera init %d/3 failed: 0x%x\n", attempt, result);
    }
  }
  powerDownCamera();
  return nullptr;
}

struct Photo {
  uint8_t* data = nullptr;
  size_t size = 0;
  uint32_t takenMs = 0;
};

// The driver needs 32 KB of contiguous internal RAM, which Wi-Fi and TLS break up.
// Call this before any networking; the copy outlives the driver.
Photo takePhoto() {
  Photo photo;
  camera_fb_t* frame = captureWithRetry();
  if (!frame) return photo;
  photo.takenMs = millis();
  photo.data = static_cast<uint8_t*>(psramFound() ? ps_malloc(frame->len) : malloc(frame->len));
  if (photo.data) {
    memcpy(photo.data, frame->buf, frame->len);
    photo.size = frame->len;
  } else {
    Serial.println("Not enough memory to keep JPEG");
  }
  esp_camera_fb_return(frame);
  esp_camera_deinit();
  powerDownCamera();
  return photo;
}

bool checkCardIO() {
  char path[40];
  snprintf(path, sizeof(path), "/camprobe-%08lx.tmp", (unsigned long)esp_random());
  if (SD.exists(path)) return false;
  const uint32_t marker = esp_random();
  File file = SD.open(path, FILE_WRITE);
  if (!file) return false;
  bool ok = file.write((const uint8_t*)&marker, sizeof(marker)) == sizeof(marker);
  file.close();
  file = SD.open(path, FILE_READ);
  uint32_t value = 0;
  ok = ok && file && file.read((uint8_t*)&value, sizeof(value)) == sizeof(value) && value == marker;
  file.close();
  return SD.remove(path) && ok;
}

bool initializeStorage() {
  // AI Thinker onboard socket: SCK, MISO, MOSI, CS.
  SPI.begin(14, 2, 15, 13);
  const int ratesKHz[] = {4000, 1000, 400};
  Serial.println("SD mode: SPI");
  for (int i = 0; i < 3; ++i) {
    delay(250 * (i + 1));
    Serial.printf("SD mount %d/3, max %d kHz\n", i + 1, ratesKHz[i]);
    bool mounted = SD.begin(13, SPI, ratesKHz[i] * 1000, "/sdcard", 5, false);
    if (mounted && SD.cardType() != CARD_NONE) {
      Serial.printf("SD capacity: %llu MiB\n", SD.cardSize() >> 20);
      if (!checkCardIO()) {
        Serial.println("SD mounted but read/write check failed");
        SD.end();
        return false;
      }
      Serial.println("SD read/write OK");
      return true;
    }
    SD.end();
  }
  Serial.println("SD unavailable; direct upload only");
  return false;
}

// Some networks drop NTP. Read the time from an HTTPS response instead.
bool clockFromHttps() {
  WiFiClientSecure tls;
  tls.useBuiltinCACertBundle();
  HTTPClient http;
  if (!http.begin(tls, "https://api.cloudinary.com/")) return false;
  http.setConnectTimeout(10000);
  http.setTimeout(10000);
  const char* headers[] = {"Date"};
  http.collectHeaders(headers, 1);
  const int status = http.sendRequest("HEAD");
  const String date = http.header("Date");
  http.end();
  struct tm utc {};
  if (status <= 0 || !strptime(date.c_str(), "%a, %d %b %Y %H:%M:%S", &utc)) return false;
  const timeval now{mktime(&utc), 0};  // configTime() set the zone to UTC.
  return now.tv_sec >= 1700000000 && settimeofday(&now, nullptr) == 0;
}

void synchronizeClock() {
  configTime(0, 0, "pool.ntp.org", "time.google.com");
  const uint32_t startedAt = millis();
  while (time(nullptr) < 1700000000 && millis() - startedAt < 5000) {
    delay(100);
  }
  if (time(nullptr) < 1700000000)
    Serial.printf("NTP unavailable, HTTPS clock: %s\n", clockFromHttps() ? "OK" : "failed");
}

String isoTimestamp(uint32_t ageMs = 0) {
  const time_t now = time(nullptr) - ageMs / 1000;
  if (now < 1700000000) {
    return "";
  }
  struct tm utcTime {};
  gmtime_r(&now, &utcTime);
  char output[25];
  strftime(output, sizeof(output), "%Y-%m-%dT%H:%M:%SZ", &utcTime);
  return String(output);
}

void publishStatus(const char* status) {
  if (!mqttClient.connected()) {
    return;
  }
  JsonDocument document;
  document["deviceId"] = settings::deviceId();
  document["plantId"] = settings::plantId();
  document["status"] = status;
  document["reportedAt"] = isoTimestamp();
  String payload;
  serializeJson(document, payload);
  mqttClient.publish(statusTopic.c_str(), payload.c_str(), false, 1);
}

void onMqttMessage(MQTTClient*, char* topic, char* payload, int length) {
  if (configTopic != topic) {
    return;
  }
  JsonDocument document;
  const DeserializationError error = deserializeJson(document, payload, length);
  if (error) {
    Serial.printf("Invalid camera config: %s\n", error.c_str());
    return;
  }
  if (document["enabled"].is<bool>()) {
    captureEnabled = document["enabled"].as<bool>();
    preferences.putBool("enabled", captureEnabled);
  }
  if (document["captureInterval"].is<uint32_t>()) {
    uint32_t minutes = document["captureInterval"].as<uint32_t>();
    if (minutes >= kMinCaptureIntervalMinutes && minutes <= kMaxCaptureIntervalMinutes) {
      captureIntervalMinutes = minutes;
      preferences.putUInt("interval", minutes);
    }
  }
  Serial.printf("Camera %s, interval: %lu minutes\n",
                captureEnabled ? "enabled" : "disabled",
                static_cast<unsigned long>(captureIntervalMinutes));
}

bool connectMqtt() {
  mqttClient.begin(settings::mqttHost(), settings::mqttPort(), settings::mqttTransport());
  mqttClient.onMessageAdvanced(onMqttMessage);
  mqttClient.setOptions(120, true, 5000);
  const uint32_t startedAt = millis();
  while (!mqttClient.connected() && millis() - startedAt < kMqttTimeoutMs) {
    String clientId = String(settings::deviceId()) + "-" + String(static_cast<uint32_t>(ESP.getEfuseMac()), HEX);
    const char* user = settings::mqttUser();
    if (user[0] ? mqttClient.connect(clientId.c_str(), user, settings::mqttPassword())
                : mqttClient.connect(clientId.c_str())) {
      mqttClient.subscribe(configTopic.c_str(), 1);
      publishStatus("online");
      return true;
    }
    delay(1000);
  }
  Serial.printf("MQTT connection failed, state=%d\n", mqttClient.lastError());
  return false;
}

bool uploadJpeg(Stream& stream, size_t length, String& imageUrl) {
  if (!length) return false;
  WiFiClientSecure tls;
  tls.useBuiltinCACertBundle();
  HTTPClient http;
  const char* cloud = deviceConfig.get("cloud");
  if (!http.begin(tls, String("https://api.cloudinary.com/v1_1/") + cloud + "/image/upload"))
    return false;
  http.setConnectTimeout(10000);
  http.setTimeout(20000);
  char boundary[48];
  snprintf(boundary, sizeof(boundary), "----cam%08lx%08lx", (unsigned long)esp_random(),
           (unsigned long)esp_random());
  http.addHeader("Content-Type", String("multipart/form-data; boundary=") + boundary);
  cloudinary::Multipart<Stream> body(stream, length, deviceConfig.get("preset"), boundary);
  const int status = http.sendRequest("POST", &body, body.size());
  imageUrl = "";
  if (status == 200) {
    // getString decodes chunked HTTP responses before ArduinoJson reads them.
    const String response = http.getString();
    imageUrl = cloudinary::parseResponse(response.c_str(), cloud, length).c_str();
  }
  http.end();
  if (!imageUrl.length()) {
    Serial.printf("Cloudinary upload failed, HTTP %d, free RAM %u, largest block %u\n", status,
                  (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL),
                  (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL));
  }
  return imageUrl.length() > 0;
}

bool uploadBuffer(const uint8_t* data, size_t length, String& imageUrl) {
  class BufferStream final : public Stream {
   public:
    BufferStream(const uint8_t* data, size_t length) : data_(data), length_(length) {}
    int available() override { return static_cast<int>(length_ - position_); }
    int read() override { return position_ < length_ ? data_[position_++] : -1; }
    int peek() override { return position_ < length_ ? data_[position_] : -1; }
    void flush() override {}
    size_t write(uint8_t) override { return 0; }

   private:
    const uint8_t* data_;
    size_t length_;
    size_t position_ = 0;
  } stream(data, length);
  return uploadJpeg(stream, length, imageUrl);
}

bool publishImageUrl(const String& imageUrl, const String& capturedAt) {
  if (!mqttClient.connected()) {
    return false;
  }
  JsonDocument document;
  document["deviceId"] = settings::deviceId();
  document["plantId"] = settings::plantId();
  document["imageUrl"] = imageUrl;
  document["capturedAt"] = capturedAt;
  String payload;
  serializeJson(document, payload);
  return mqttClient.publish(imageTopic.c_str(), payload.c_str(), false, 1);
}

// Commit JPEG last. Interrupted writes never replace an older capture.
bool writeNew(const String& path, const uint8_t* bytes, size_t size) {
  String tmp = path + ".part";
  if (SD.exists(path) || SD.exists(tmp)) return false;
  File out = SD.open(tmp, FILE_WRITE);
  if (!out) return false;
  bool ok = out.write(bytes, size) == size;
  out.close();
  if (ok && SD.rename(tmp, path)) return true;
  SD.remove(tmp);
  return false;
}

enum class Pending { All, Images, Links };

String oldestPending(size_t& count, Pending kind = Pending::All) {
  count = 0;
  String oldest;
  File dir = SD.open(kQueueDir);
  if (!dir) return oldest;
  for (File f = dir.openNextFile(); f; f = dir.openNextFile()) {
    String name = f.name();
    // A confirmed upload becomes a .jpg.url job, independent of the JPEG.
    if (name.length() == 18 && name.endsWith(".jpg.url")) {
      if (kind == Pending::Images) {
        f.close();
        continue;
      }
      name.remove(14);
      if (SD.exists(String(kQueueDir) + "/" + name)) {
        f.close();  // Power loss may have left both. Count the JPEG once.
        continue;
      }
    } else if (kind == Pending::Links) {
      f.close();
      continue;
    }
    if (!f.isDirectory() && name.length() == 14 && name.endsWith(".jpg") &&
        strspn(name.c_str(), "0123456789") == 10) {
      ++count;
      if (!oldest.length() || name < oldest) oldest = name;
    }
    f.close();
  }
  return oldest.length() ? String(kQueueDir) + "/" + oldest : String();
}

bool enqueue(const Photo& photo, const String& at) {
  if (!SD.exists(kQueueDir) && !SD.mkdir(kQueueDir)) return false;
  size_t count;
  oldestPending(count);
  if (count >= 96) return false;
  uint32_t seq = preferences.getUInt("seq", 0) + 1;
  if (!seq || !preferences.putUInt("seq", seq)) return false;
  char path[40];
  snprintf(path, sizeof(path), "%s/%010lu.jpg", kQueueDir, (unsigned long)seq);
  String meta = String(path) + ".time";
  if (at.length() && !writeNew(meta, (const uint8_t*)at.c_str(), at.length())) return false;
  if (writeNew(path, photo.data, photo.size)) return true;
  if (at.length()) SD.remove(meta);
  return false;
}

String readText(const String& path) {
  if (!SD.exists(path)) return "";
  File f = SD.open(path, FILE_READ);
  if (!f || f.size() > 1200) return "";
  return f.readString();
}

// Run before MQTT connects, so only one TLS session is open at a time.
void uploadQueuedImages() {
  for (int i = 0; i < 3; ++i) {
    size_t count;
    const String path = oldestPending(count, Pending::Images);
    if (!path.length()) return;
    const String cache = path + ".url";
    if (!SD.exists(cache)) {
      String url;
      File jpeg = SD.open(path, FILE_READ);
      if (!jpeg || !jpeg.size() || !uploadJpeg(jpeg, jpeg.size(), url)) return;
      jpeg.close();
      if (!writeNew(cache, (const uint8_t*)url.c_str(), url.length()) || readText(cache) != url) {
        Serial.println("Cloudinary: could not verify URL on SD, keeping JPEG");
        return;
      }
      Serial.println("Cloudinary URL saved");
    }
    // Only release the local image after its HTTPS location is durable.
    if (!SD.remove(path)) return;
  }
}

void publishQueuedLinks() {
  for (int i = 0; i < 10; ++i) {
    size_t count;
    const String path = oldestPending(count, Pending::Links);
    if (!path.length()) return;
    const String cache = path + ".url";
    const String url = readText(cache);
    if (!cloudinary::validUrl(url.c_str(), deviceConfig.get("cloud"))) {
      Serial.println("Cloudinary: invalid URL cache or changed account");
      return;
    }
    mqttClient.loop();
    if (!publishImageUrl(url, readText(path + ".time"))) return;
    if (!SD.remove(cache)) return;
    SD.remove(path + ".time");
    Serial.println("Broker acknowledged Cloudinary URL");
  }
}

void waitForConfiguration() {
  const uint32_t startedAt = millis();
  while (mqttClient.connected() && millis() - startedAt < kConfigWindowMs) {
    mqttClient.loop();
    delay(10);
  }
}

void enterDeepSleep() {
  if (mqttClient.connected()) {
    publishStatus("sleeping");
    mqttClient.loop();
    mqttClient.disconnect();
  }
  WiFi.disconnect(true);
  WiFi.mode(WIFI_OFF);
  SD.end();
  preferences.end();
  const uint32_t sleepMinutes = captureIntervalMinutes;
  const uint64_t sleepSeconds = static_cast<uint64_t>(sleepMinutes) * 60ULL;
  Serial.printf("Deep sleep for %llu seconds\n", sleepSeconds);
  Serial.flush();
  esp_sleep_enable_timer_wakeup(sleepSeconds * 1000000ULL);
  esp_deep_sleep_start();
}

}  // namespace

void setup() {
  Serial.begin(115200);
  delay(200);
  ++bootCount;
  Serial.printf("Boot %lu\n", static_cast<unsigned long>(bootCount));

  preferences.begin("camcloud", false);
  captureIntervalMinutes = preferences.getUInt("interval", kDefaultIntervalMinutes);
  captureEnabled = preferences.getBool("enabled", true);

  powerDownCamera();
  const bool scheduledWake = (esp_sleep_get_wakeup_causes() & (1U << ESP_SLEEP_WAKEUP_TIMER)) != 0;
  const bool storageReady = initializeStorage();
  Serial.printf("SD: %s\n", storageReady ? "OK" : "unavailable");
  const bool captureAttempted = captureEnabled;
  Photo photo;
  if (captureAttempted) photo = takePhoto();

  aiot::WifiOptions wifi{"AIoT-CAM", WIFI_SETUP_PASSWORD, "cam-wifi"};
  deviceConfig.load();
  size_t pending = 0;
  if (storageReady) oldestPending(pending);
  // Queued photos belong to the current account and plant.
  deviceConfig.lock(pending > 0);
  wifi.config = &deviceConfig;
  wifi.portalSeconds = 300;
  bool online = aiot::connectWifi(wifi, scheduledWake);
  if (online) {
    synchronizeClock();
  }
  if (!deviceConfig.complete()) {
    Serial.println("Device settings incomplete; press RST and open the setup page");
    online = false;
  }
  imageTopic = String("garden/") + settings::plantId() + "/image";
  statusTopic = String("garden/") + settings::plantId() + "/camera/status";
  configTopic = String("garden/") + settings::plantId() + "/camera/config";

  String directUrl;
  String capturedAt;
  if (photo.data) {
    capturedAt = isoTimestamp(millis() - photo.takenMs);
    Serial.printf("JPEG: %u bytes\n", (unsigned)photo.size);
    if (storageReady && enqueue(photo, capturedAt)) Serial.println("JPEG queued");
    else if (!online || !uploadBuffer(photo.data, photo.size, directUrl))
      Serial.println("No local backup; JPEG lost");
  } else if (captureAttempted) {
    Serial.println("Camera capture failed");
  }
  free(photo.data);
  if (storageReady && online) uploadQueuedImages();

  const bool mqttReady = online && connectMqtt();
  Serial.printf("MQTT: %s\n", mqttReady ? "connected" : "offline");
  if (mqttReady) {
    waitForConfiguration();
    if (directUrl.length())
      Serial.println(publishImageUrl(directUrl, capturedAt) ? "Broker acknowledged JPEG"
                                                          : "No local backup; delivery unconfirmed");
    if (storageReady) publishQueuedLinks();
  }
  enterDeepSleep();
}

void loop() {}

