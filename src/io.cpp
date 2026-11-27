#include "io.hpp"

#include <cstdint>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>

#include "log.hpp"
#include "topology.hpp"

namespace acemd {
namespace {

bool ends_with(const std::string& s, const std::string& suffix) {
  return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

}  // namespace

void write_namdbin(const std::string& path, const std::vector<Vec3>& v) {
  std::ofstream out(path, std::ios::binary);
  if (!out) fail("cannot write '%s'", path.c_str());
  int32_t n = (int32_t)v.size();
  out.write(reinterpret_cast<const char*>(&n), 4);
  out.write(reinterpret_cast<const char*>(v.data()), sizeof(double) * 3 * n);
}

void box_lengths_angles(const std::array<double, 3>& d, const std::array<double, 3>& t, double out[6]) {
  const double a[3] = {d[0], 0, 0}, b[3] = {t[0], d[1], 0}, c[3] = {t[1], t[2], d[2]};
  auto dot = [](const double* x, const double* y) { return x[0] * y[0] + x[1] * y[1] + x[2] * y[2]; };
  const double la = std::sqrt(dot(a, a)), lb = std::sqrt(dot(b, b)), lc = std::sqrt(dot(c, c));
  out[0] = la; out[1] = lb; out[2] = lc;
  out[3] = std::acos(dot(b, c) / (lb * lc)) * 180.0 / M_PI;  // alpha
  out[4] = std::acos(dot(a, c) / (la * lc)) * 180.0 / M_PI;  // beta
  out[5] = std::acos(dot(a, b) / (la * lb)) * 180.0 / M_PI;  // gamma
}

void write_xsc(const std::string& path, long step, const std::array<double, 3>& box, const std::array<double, 3>& t) {
  std::FILE* f = std::fopen(path.c_str(), "w");
  if (!f) fail("cannot write '%s'", path.c_str());
  std::fprintf(f, "# NAMD extended system configuration output file\n"
                 "#$LABELS step a_x a_y a_z b_x b_y b_z c_x c_y c_z o_x o_y o_z s_x s_y s_z s_u s_v s_w\n");
  std::fprintf(f, "%ld %.10g 0 0 %.10g %.10g 0 %.10g %.10g %.10g 0 0 0 0 0 0 0 0 0\n", step, box[0], t[0], box[1], t[1], t[2],
               box[2]);
  std::fclose(f);
}

// ---------------------------------------------------------------- DCD
namespace {
void record(std::FILE* f, const void* data, int32_t bytes) {
  std::fwrite(&bytes, 4, 1, f);
  std::fwrite(data, 1, bytes, f);
  std::fwrite(&bytes, 4, 1, f);
}
}  // namespace

DcdWriter::DcdWriter(const std::string& path, int natoms, long firstStep, long interval, double timestepFs, bool append)
    : natoms_(natoms), interval_((int)interval), buf_(natoms) {
  if (append) {
    if ((f_ = std::fopen(path.c_str(), "r+b"))) {
      int32_t hdr[23] = {0};
      if (std::fread(hdr, 4, 23, f_) != 23 || hdr[0] != 84) fail("'%s' is not a DCD file", path.c_str());
      nframes_ = hdr[2];
      // header record (92 bytes) + title record (8 + 84) + atom count record (12)
      std::fseek(f_, 92 + 92, SEEK_SET);
      int32_t rec[3];
      if (std::fread(rec, 4, 3, f_) != 3 || rec[1] != natoms) fail("'%s' has a different atom count", path.c_str());
      std::fseek(f_, 0, SEEK_END);
      return;
    }
  }
  f_ = std::fopen(path.c_str(), "wb");
  if (!f_) fail("cannot write '%s'", path.c_str());
  char hdr[84] = {0};
  std::memcpy(hdr, "CORD", 4);
  int32_t* ih = reinterpret_cast<int32_t*>(hdr + 4);
  ih[0] = 0;                      // frame count (patched on each write)
  ih[1] = (int32_t)firstStep;     // first step
  ih[2] = (int32_t)interval;      // steps between frames
  ih[3] = 0;                      // total steps (patched)
  float dt = (float)(timestepFs / kAkmaFs);  // DCD stores the timestep in AKMA units
  std::memcpy(hdr + 4 + 9 * 4, &dt, 4);
  ih[10] = 1;                     // unit cell present
  ih[19] = 24;                    // CHARMM version
  record(f_, hdr, 84);
  char title[4 + 80] = {0};
  int32_t ntitle = 1;
  std::memcpy(title, &ntitle, 4);
  std::snprintf(title + 4, 80, "REMARKS acemd_modern trajectory");
  record(f_, title, 84);
  int32_t n = natoms;
  record(f_, &n, 4);
}

DcdWriter::~DcdWriter() {
  if (f_) std::fclose(f_);
}

void DcdWriter::write(const std::vector<Vec3>& pos, const std::array<double, 3>& box) {
  double la[6];
  box_lengths_angles(box, tilt, la);
  double cell[6] = {la[0], la[5], la[1], la[4], la[3], la[2]};  // NAMD order: a, gamma, b, beta, alpha, c
  record(f_, cell, sizeof(cell));
  for (int d = 0; d < 3; ++d) {
    for (int a = 0; a < natoms_; ++a) buf_[a] = (float)pos[a][d];
    record(f_, buf_.data(), 4 * natoms_);
  }
  ++nframes_;
  // patch the frame count and the number of steps in the header
  long here = std::ftell(f_);
  int32_t nf = nframes_, nsteps = nframes_ * interval_;
  std::fseek(f_, 8, SEEK_SET);
  std::fwrite(&nf, 4, 1, f_);
  std::fseek(f_, 20, SEEK_SET);
  std::fwrite(&nsteps, 4, 1, f_);
  std::fseek(f_, here, SEEK_SET);
  std::fflush(f_);
}

// ---------------------------------------------------------------- XTC
namespace {

// XDR is big-endian
void put_be32(std::vector<unsigned char>& out, uint32_t v) {
  for (int s = 24; s >= 0; s -= 8) out.push_back((unsigned char)(v >> s));
}
void put_int(std::vector<unsigned char>& out, int32_t v) { put_be32(out, (uint32_t)v); }
void put_float(std::vector<unsigned char>& out, float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  put_be32(out, u);
}

// MSB-first bit stream, the order XTC readers decode
struct BitWriter {
  std::vector<unsigned char> bytes;
  int used = 8;  // bits used in the last byte
  void put(int nbits, uint32_t value) {
    for (int b = nbits - 1; b >= 0; --b) {
      if (used == 8) { bytes.push_back(0); used = 0; }
      if ((value >> b) & 1u) bytes.back() |= (unsigned char)(0x80u >> used);
      ++used;
    }
  }
};

// Bits used for one value in [0, size): the readers' rule (smallest n with 2^n > size).
int bits_for(uint32_t size) {
  int n = 0;
  uint64_t num = 1;
  while (size >= num && n < 32) { ++n; num <<= 1; }
  return n;
}

// Bits for three values packed as a mixed-radix number with radices sizes[]: the readers' rule (bit length of the
// product of the radices, computed in base-256 digits).
int bits_for_triple(const uint32_t sizes[3]) {
  std::vector<uint32_t> digits{1};
  for (int i = 0; i < 3; ++i) {
    uint64_t carry = 0;
    for (auto& d : digits) {
      uint64_t t = (uint64_t)d * sizes[i] + carry;
      d = (uint32_t)(t & 0xff);
      carry = t >> 8;
    }
    while (carry) { digits.push_back((uint32_t)(carry & 0xff)); carry >>= 8; }
  }
  int bits = 0;
  uint32_t top = digits.back(), num = 1;
  while (top >= num) { ++bits; num <<= 1; }
  return bits + 8 * ((int)digits.size() - 1);
}

// The value ((v0 * s1 + v1) * s2 + v2) as little-endian base-256 digits, written low byte first in nbits bits.
void put_triple(BitWriter& w, int nbits, const uint32_t sizes[3], const uint32_t v[3]) {
  std::vector<uint32_t> digits;
  uint64_t t = v[0];
  do { digits.push_back((uint32_t)(t & 0xff)); t >>= 8; } while (t);
  for (int i = 1; i < 3; ++i) {
    uint64_t carry = v[i];
    for (auto& d : digits) {
      uint64_t x = (uint64_t)d * sizes[i] + carry;
      d = (uint32_t)(x & 0xff);
      carry = x >> 8;
    }
    while (carry) { digits.push_back((uint32_t)(carry & 0xff)); carry >>= 8; }
  }
  const int nbytes = (int)digits.size();
  if (nbits >= nbytes * 8) {
    for (int i = 0; i < nbytes; ++i) w.put(8, digits[i]);
    w.put(nbits - nbytes * 8, 0);
  } else {
    for (int i = 0; i < nbytes - 1; ++i) w.put(8, digits[i]);
    w.put(nbits - (nbytes - 1) * 8, digits[nbytes - 1]);
  }
}

}  // namespace

XtcWriter::XtcWriter(const std::string& path, int natoms, double timestepFs, bool append)
    : natoms_(natoms), dtPs_(timestepFs * 1e-3) {
  f_ = std::fopen(path.c_str(), append ? "ab" : "wb");
  if (!f_) fail("cannot write '%s'", path.c_str());
}

XtcWriter::~XtcWriter() {
  if (f_) std::fclose(f_);
}

void XtcWriter::write(const std::vector<Vec3>& pos, const std::array<double, 3>& box, long step) {
  constexpr float kPrecision = 1000.0f;  // 0.001 nm
  constexpr int kSmallIdx = 9;           // first index of the readers' table; unused without runs
  std::vector<unsigned char> out;
  put_int(out, 1995);
  put_int(out, natoms_);
  put_int(out, (int32_t)step);
  put_float(out, (float)(step * dtPs_));
  const double bv[3][3] = {{box[0], 0, 0}, {tilt[0], box[1], 0}, {tilt[1], tilt[2], box[2]}};
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) put_float(out, (float)(bv[i][j] * 0.1));
  put_int(out, natoms_);
  if (natoms_ <= 9) {  // small systems are stored uncompressed
    for (int a = 0; a < natoms_; ++a)
      for (int d = 0; d < 3; ++d) put_float(out, (float)(pos[a][d] * 0.1));
  } else {
    std::vector<int32_t> q(3 * (size_t)natoms_);
    int32_t mn[3] = {INT32_MAX, INT32_MAX, INT32_MAX}, mx[3] = {INT32_MIN, INT32_MIN, INT32_MIN};
    for (int a = 0; a < natoms_; ++a)
      for (int d = 0; d < 3; ++d) {
        const float x = (float)(pos[a][d] * 0.1) * kPrecision;
        if (!(std::fabs(x) < 2.0e9f)) fail("XTC: coordinate out of range at atom %d", a);
        const int32_t v = x >= 0 ? (int32_t)(x + 0.5f) : (int32_t)(x - 0.5f);
        q[3 * a + d] = v;
        mn[d] = std::min(mn[d], v);
        mx[d] = std::max(mx[d], v);
      }
    uint32_t sizes[3];
    bool large = false;
    for (int d = 0; d < 3; ++d) {
      sizes[d] = (uint32_t)((int64_t)mx[d] - mn[d] + 1);
      if (sizes[d] > 0xffffff) large = true;
    }
    int bits[3] = {bits_for(sizes[0]), bits_for(sizes[1]), bits_for(sizes[2])};
    const int bitsTriple = large ? 0 : bits_for_triple(sizes);
    BitWriter w;
    for (int a = 0; a < natoms_; ++a) {
      uint32_t v[3];
      for (int d = 0; d < 3; ++d) v[d] = (uint32_t)(q[3 * a + d] - mn[d]);
      if (large) for (int d = 0; d < 3; ++d) w.put(bits[d], v[d]);
      else put_triple(w, bitsTriple, sizes, v);
      w.put(1, 0);  // no run of small differences: the run length stays 0
    }
    put_float(out, kPrecision);
    for (int d = 0; d < 3; ++d) put_int(out, mn[d]);
    for (int d = 0; d < 3; ++d) put_int(out, mx[d]);
    put_int(out, kSmallIdx);
    put_int(out, (int32_t)w.bytes.size());
    out.insert(out.end(), w.bytes.begin(), w.bytes.end());
    while (out.size() % 4) out.push_back(0);
  }
  std::fwrite(out.data(), 1, out.size(), f_);
  std::fflush(f_);
}

std::unique_ptr<TrajectoryWriter> open_trajectory(const std::string& path, int natoms, long firstStep, long interval,
                                                  double timestepFs, bool append) {
  if (ends_with(path, ".xtc") || ends_with(path, ".XTC")) return std::make_unique<XtcWriter>(path, natoms, timestepFs, append);
  return std::make_unique<DcdWriter>(path, natoms, firstStep, interval, timestepFs, append);
}

}  // namespace acemd
