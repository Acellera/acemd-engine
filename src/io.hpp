#pragma once
#include <array>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

namespace acemd {

using Vec3 = std::array<double, 3>;

// Box: reduced, lower-triangular vectors (as OpenMM) a = (d0, 0, 0), b = (t0, d1, 0), c = (t1, t2, d2).
// Lengths and angles (degrees) of such a box:
void box_lengths_angles(const std::array<double, 3>& diag, const std::array<double, 3>& tilt, double out[6]);
// Outputs: NAMD binary .coor/.vel (int32 n, then n*3 doubles), NAMD .xsc, DCD and XTC trajectories.
void write_namdbin(const std::string& path, const std::vector<Vec3>& v);
void write_xsc(const std::string& path, long step, const std::array<double, 3>& box,
               const std::array<double, 3>& tilt = {0, 0, 0});

class TrajectoryWriter {
 public:
  virtual ~TrajectoryWriter() = default;
  std::array<double, 3> tilt{0, 0, 0};  // triclinic box tilt for the unit cell written with the next frames
  // data in the file's units' source: positions A, velocities A/AKMA, forces kcal/mol/A
  virtual void write(const std::vector<Vec3>& data, const std::array<double, 3>& box, long step) = 0;
};

// CHARMM/NAMD-style DCD with unit cell, single precision. append: continue an existing file (same atom count).
class DcdWriter : public TrajectoryWriter {
 public:
  DcdWriter(const std::string& path, int natoms, long firstStep, long interval, double timestepFs, bool append = false);
  ~DcdWriter() override;
  DcdWriter(const DcdWriter&) = delete;
  DcdWriter& operator=(const DcdWriter&) = delete;
  void write(const std::vector<Vec3>& pos, const std::array<double, 3>& box);
  void write(const std::vector<Vec3>& data, const std::array<double, 3>& box, long) override { write(data, box); }

 private:
  std::FILE* f_ = nullptr;
  int natoms_;
  int interval_;
  int nframes_ = 0;
  std::vector<float> buf_;
};

// GROMACS XTC (XDR, compressed integer coordinates in nm, precision 1000), written by our own encoder.
// Every atom is stored as a full-width integer triple (no small-difference runs): valid for every XTC
// reader, about 40% of the size of single-precision floats.
class XtcWriter : public TrajectoryWriter {
 public:
  XtcWriter(const std::string& path, int natoms, double timestepFs, bool append = false);
  ~XtcWriter() override;
  XtcWriter(const XtcWriter&) = delete;
  XtcWriter& operator=(const XtcWriter&) = delete;
  void write(const std::vector<Vec3>& pos, const std::array<double, 3>& box, long step) override;

 private:
  std::FILE* f_ = nullptr;
  int natoms_;
  double dtPs_;
};

std::unique_ptr<TrajectoryWriter> open_trajectory(const std::string& path, int natoms, long firstStep, long interval,
                                                  double timestepFs, bool append);

}  // namespace acemd
