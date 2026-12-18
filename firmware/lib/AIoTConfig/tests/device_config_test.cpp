#undef NDEBUG
#include "DeviceConfig.h"

#include <Preferences.h>

#include <cassert>

using namespace aiot;

static std::vector<Field> fields() {
  return {{"host", "Host", Kind::Host, "", true},
          {"tls", "TLS", Kind::Flag, "1", true},
          {"user", "User", Kind::Text, "guest"},
          {"pass", "Pass", Kind::Secret},
          {"plant", "Plant", Kind::Id, "", true, true}};
}

int main() {
  DeviceConfig config("test", fields());
  config.load();
  assert(!config.complete() && config.flag("tls"));
  WebServer web;
  config.attach(web);
  auto post = [&](std::map<std::string, std::string> args) {
    web.args = args;
    web.routes[HTTP_POST]();
    return web.status;
  };

  config.lock(true);  // First setup must work even when photos are waiting.
  assert(post({{"host", "broker.lan"}, {"tls", "0"}, {"user", ""}, {"pass", "s3cret"},
               {"plant", "p1"}}) == 200);
  assert(config.complete() && !config.flag("tls") && !config.get("user")[0]);

  DeviceConfig reloaded("test", fields());
  reloaded.load();
  assert(!strcmp(reloaded.get("pass"), "s3cret") && !reloaded.get("user")[0]);

  web.args.clear();
  web.routes[HTTP_GET]();
  assert(web.body.find("broker.lan") != std::string::npos);
  assert(web.body.find("s3cret") == std::string::npos);

  assert(post({{"pass", ""}, {"host", "new.lan"}}) == 200);  // Blank password keeps it.
  assert(!strcmp(config.get("pass"), "s3cret") && !strcmp(config.get("host"), "new.lan"));

  assert(post({{"host", "x.lan"}, {"plant", "p2"}}) == 400);  // Locked: nothing is saved.
  assert(!strcmp(config.get("plant"), "p1") && !strcmp(config.get("host"), "new.lan"));
  config.lock(false);
  assert(post({{"plant", "p2"}}) == 200 && !strcmp(config.get("plant"), "p2"));

  assert(post({{"host", "'><script>"}, {"pass", "typed"}}) == 400);
  assert(web.body.find("<script>") == std::string::npos);
  assert(web.body.find("typed") == std::string::npos);

  Preferences::failWrites = true;
  assert(post({{"host", "other.lan"}}) == 400 && !strcmp(config.get("host"), "new.lan"));
  Preferences::failWrites = false;
  Preferences::data["host"] = "bad host";
  config.load();
  assert(!config.complete());
}
