#pragma once
#include <cstdio>
#include <stdexcept>
#include <string>

namespace acemd {

struct Error : std::runtime_error {
  using std::runtime_error::runtime_error;
};

template <typename... Args>
std::string strfmt(const char* fmt, Args... args) {
  if constexpr (sizeof...(Args) == 0) {
    return std::string(fmt);
  } else {
    int n = std::snprintf(nullptr, 0, fmt, args...);
    std::string s(n, '\0');
    std::snprintf(s.data(), n + 1, fmt, args...);
    return s;
  }
}

// The engine's log: complete lines go to the callback set with set_log_callback (the Python layer's logger), or to
// stdout without one. Text is buffered until a newline.
using LogCallback = void (*)(const char* line);
void set_log_callback(LogCallback cb);
void log_printf(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
void log_flush();  // emit a pending partial line

template <typename... Args>
[[noreturn]] void fail(const char* fmt, Args... args) {
  throw Error(strfmt(fmt, args...));
}

}  // namespace acemd
