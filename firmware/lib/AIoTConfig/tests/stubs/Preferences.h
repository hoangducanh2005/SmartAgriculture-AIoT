#pragma once
#include <map>
#include <string>

struct Preferences {
  static inline std::map<std::string, std::string> data;
  static inline bool failWrites = false;
  bool begin(const char*, bool) { return true; }
  void end() {}
  bool isKey(const char* key) { return data.count(key); }
  std::string getString(const char* key, const char* fallback) {
    return data.count(key) ? data[key] : fallback;
  }
  size_t putString(const char* key, const char* value) {
    if (failWrites) return 0;
    data[key] = value;
    return data[key].size();
  }
};
