#include "log.hpp"

#include <cstdarg>
#include <mutex>

namespace acemd {
namespace {
LogCallback gCallback = nullptr;
std::string gPending;
std::mutex gMutex;

void emit(const std::string& line) {
  if (gCallback) gCallback(line.c_str());
  else { std::fputs(line.c_str(), stdout); std::fputc('\n', stdout); std::fflush(stdout); }
}
}  // namespace

void set_log_callback(LogCallback cb) {
  std::lock_guard<std::mutex> lock(gMutex);
  gCallback = cb;
}

void log_printf(const char* fmt, ...) {
  va_list ap, ap2;
  va_start(ap, fmt);
  va_copy(ap2, ap);
  const int n = std::vsnprintf(nullptr, 0, fmt, ap);
  va_end(ap);
  std::string text(n > 0 ? n : 0, '\0');
  if (n > 0) std::vsnprintf(text.data(), n + 1, fmt, ap2);
  va_end(ap2);
  std::lock_guard<std::mutex> lock(gMutex);
  gPending += text;
  size_t start = 0, nl;
  while ((nl = gPending.find('\n', start)) != std::string::npos) {
    emit(gPending.substr(start, nl - start));
    start = nl + 1;
  }
  gPending.erase(0, start);
}

void log_flush() {
  std::lock_guard<std::mutex> lock(gMutex);
  if (!gPending.empty()) { emit(gPending); gPending.clear(); }
}

}  // namespace acemd
