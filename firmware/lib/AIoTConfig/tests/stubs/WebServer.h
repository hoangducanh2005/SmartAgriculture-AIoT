#pragma once
// Minimal Arduino stand-ins for running DeviceConfig on a computer.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <string>

using String = std::string;
enum HTTPMethod { HTTP_GET, HTTP_POST };

struct FakeSerial {
  void println(const char*) {}
  template <typename... A> void printf(const char*, A...) {}
};
inline FakeSerial Serial;

struct WebServer {
  std::map<std::string, std::string> args;
  std::map<int, std::function<void()>> routes;
  int status = 0;
  std::string body;
  bool hasArg(const char* key) const { return args.count(key); }
  String arg(const char* key) const { return args.count(key) ? args.at(key) : ""; }
  void on(const char*, HTTPMethod method, std::function<void()> fn) { routes[method] = fn; }
  void send(int code, const char*, const char* text) { status = code; body = text; }
};
