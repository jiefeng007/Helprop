#include "IO.h"
#include "Unit.h"
#include "rfl.hpp"
#include "rfl/json.hpp"
#include "rfl/bson.hpp"

#include <bson.h>

#include <cassert>
#include <iostream>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <cstdint>
#include <cstring>
#include <optional>

using namespace std;

vector<double> IO::split_unit(const vector<double>& vec, const double unit) {
  vector<double> res = vec;
  for (auto& x : res) x /= unit;
  return res;
}
vector<double> IO::assign_unit(const vector<double>& vec, const double unit) {
  vector<double> res = vec;
  for (auto& x : res) x *= unit;
  return res;
}
vector<vector<double> > IO::split_unit(const vector<vector<double> >& vec, const double unit) {
  vector<vector<double> > res = vec;
  for (auto& r : res)
    for (auto& x : r) x /= unit;
  return res;
}
vector<vector<double> > IO::assign_unit(const vector<vector<double> >& vec, const double unit) {
  vector<vector<double> > res = vec;
  for (auto& r : res)
    for (auto& x : r) x *= unit;
  return res;
}


void IO::set_params(const std::map<std::string, docopt::value>& args) {
  auto fargs = [&](const std::string& key) -> double {
    return atof(args.at(key).asString().c_str());
  };

  for (auto& k : { "number", "A", "Z", "B0", "polarity", "angle", "A-drift-HCS", "A-drift-gc", "hcs-osc-amp", "hcs-osc-phase", "hcs-omega", "D0", "R0", "indexA", "indexB", "m" })
    params[k] = fargs(string("--") + k);
}

bool IO::readspec(const std::string& filename, std::vector<double>& E, std::vector<double>& F, int ientry) {
  assert(false && "IO::readspec not implemented for selected type");
  return false;
}
bool IO::writespec(const std::string& filename, const std::vector<double>& E, const std::vector<double>& F, WRITEMODE mode) const {
  assert(false && "IO::writespec not implemented for selected type");
  return false;
}
bool IO::readmatrix(const std::string& filename, std::vector<double>& ETOA, std::vector<double>& ELIS, std::vector< std::vector<double> >& M, int ientry) {
  assert(false && "IO::readmatrix not implemented for selected type");
  return false;
}
bool IO::writematrix(const std::string& filename, const std::vector<double>& ETOA, const std::vector<double>& ELIS, const std::vector< std::vector<double> >& M, WRITEMODE mode, const std::string& axis, const std::vector<long>& valid, const std::vector<long>& failed) const {
  assert(false && "IO::writematrix not implemented for selected type");
  return false;
}

bool IO_TXT::readspec(const std::string& filename, std::vector<double>& E, std::vector<double>& F, int ientry) {
  assert(ientry > 0 && "IO_TXT::readspec: ientry must be greater than 0");
  E.clear();
  F.clear();

  ifstream spectrumFile(filename);
  if (!spectrumFile.is_open()) {
    cerr << "IO_TXT::readspec: could not open file " << filename << endl;
    return false;
  }

  string line;
  int idata = 0;
  while (getline(spectrumFile, line)) {
    if (line == "# E F") idata++;
    if (idata == ientry) break;
  }

  while (getline(spectrumFile, line)) {
    if (line.empty()) continue;
    if (line[0] == '#') break;

    double x, y;
    istringstream iss(line);
    iss >> x >> y;
    E.push_back(x);
    F.push_back(y);
  }

  spectrumFile.close();
  E = assign_unit(E, eunit);
  F = assign_unit(F, 1.0 / eunit);
  return true;
}

bool IO_TXT::writespec(const std::string& filename, const std::vector<double>& E_, const std::vector<double>& F_, WRITEMODE mode) const {
  ofstream of(filename, mode == APPEND ? ios::app : ios::trunc);

  if (E_.size() != F_.size()) {
    cerr << "IO_TXT::writespec: E and F have different sizes" << endl;
    return false;
  }

  auto E = split_unit(E_, eunit);
  auto F = split_unit(F_, 1.0 / eunit);

  of << "# E F" << endl;
  of << setprecision(8) << setiosflags(ios::scientific);
  for (int i = 0; i < E.size(); i++)
    of << E[i] << " " << F[i] << endl;

  of.close();
  return true;
}

bool IO_TXT::readmatrix(const std::string& filename, std::vector<double>& ETOA, std::vector<double>& ELIS, std::vector< std::vector<double> >& M, int ientry) {
  assert(ientry > 0 && "IO_TXT::readmatrix: ientry must be greater than 0");
  ETOA.clear();
  ELIS.clear();
  M.clear();

  ifstream data(filename);
  if (!data.is_open()) {
    cerr << "IO_TXT::readmatrix: could not open file " << filename << endl;
    return false;
  }

  string line;
  double val;
  int idata = 0;
  while (getline(data, line)) {
    if (!line.empty() && line[0] == '#') idata++;
    if (ientry == idata) break;
  }

  if (line.rfind("# DELTA", 0) == 0)
    line = line.substr(7);
  else if (!line.empty() && line[0] == '#')
    line = line.substr(1);
  if (idata != ientry) return false;
  istringstream ishead(line);
  while (ishead >> val) ELIS.push_back(val);
  if (ELIS.empty()) return false;

  M.reserve(ELIS.size());

  while (getline(data, line)) {
    if (line.empty()) continue;
    if (line[0] == '#') break;
    M.resize(M.size() + 1);
    vector<double>& row = M.back();
    row.reserve(ELIS.size());

    istringstream is(line);
    is >> val;
    ETOA.push_back(val);
    while (is >> val) row.push_back(val);
    if (row.size() != ELIS.size()) return false;
  }

  data.close();
  ETOA = assign_unit(ETOA, eunit);
  ELIS = assign_unit(ELIS, eunit);
  //M = assign_unit(M, 1.0 / eunit / eunit / eunit);
  return true;
}

bool IO_TXT::writematrix(const std::string& filename, const std::vector<double>& ETOA_, const std::vector<double>& ELIS_, const std::vector< std::vector<double> >& M_, WRITEMODE mode, const std::string& axis, const std::vector<long>& valid, const std::vector<long>& failed) const {
  if (ETOA_.size() != M_.size()) {
    cerr << "IO_TXT::writematrix: ETOA and M have different sizes" << endl;
    return false;
  }
  for (const auto& row : M_) {
    if (row.size() != ELIS_.size()) {
      cerr << "IO_TXT::writematrix: matrix row and coordinate sizes differ" << endl;
      return false;
    }
  }

  auto ETOA = split_unit(ETOA_, eunit);
  auto ELIS = split_unit(ELIS_, eunit);
  auto M = M_;// split_unit(M_, 1.0 / eunit / eunit / eunit);

  ofstream of(filename, mode == APPEND ? ios::app : ios::trunc);
  of << setprecision(8) << setiosflags(ios::scientific);
  if (axis != "ELIS" && axis != "DELTA") {
    cerr << "IO_TXT::writematrix: axis must be ELIS or DELTA" << endl;
    return false;
  }
  if (axis == "DELTA")
    of << "# DELTA ";
  else
    of << "# ";
  for (int i = 0; i < ELIS.size(); i++)
    of << ELIS[i] << " ";
  of << endl;

  for (int irow = 0; irow < M.size(); irow++) {
    of << ETOA[irow] << " ";
    for (int icol = 0; icol < M[irow].size(); icol++)
      of << M[irow][icol] << " ";
    of << endl;
  }

  of.close();
  return true;
}

static vector<string> split(const string& str, const string& splitor)
{
  if (splitor.empty()) return {str};
  vector<string> result;
  string::size_type c_curr = 0;
  while (true) {
    const auto c_next = str.find(splitor, c_curr);
    result.push_back(str.substr(c_curr, c_next - c_curr));
    if (c_next == string::npos) break;
    c_curr = c_next + splitor.size();
  }

  return result;
}

template<typename T>
std::vector<T> split(const std::string& str, const std::string& splitor = " ") {
  auto strvec = split(str, splitor);
  std::vector<T> result;
  result.reserve(strvec.size());
  T tmp;

  for (auto str : strvec) {
    std::istringstream is(str);
    is >> tmp;
    result.push_back(tmp);
  }

  return result;
}

template <typename T>
std::string join(const std::vector<T>& vecs, const std::string& splitor = " ", int istart = 0, int iend = -1) {
  std::ostringstream os;
  unsigned size = vecs.size();
  istart = (int(istart + (std::abs(istart) / size + 1) * size)) % size;
  iend = (int(iend + (std::abs(iend) / size + 1) * size)) % size;

  if (istart > iend) return "";

  for (unsigned i = istart; i < iend; i++) os << vecs[i] << splitor;
  os << vecs[iend];

  return os.str();
}

bool IO_CSV::readspec(const std::string& filename, std::vector<double>& E, std::vector<double>& F, int ientry) {
  assert(ientry > 0 && "IO_CSV::readspec: ientry must be positive");
  E.clear();
  F.clear();

  ifstream data(filename);
  if (!data.is_open()) {
    cerr << "IO_CSV::readspec: cannot open file " << filename << endl;
    return false;
  }

  string line;
  int idata = 0;
  while (getline(data, line)) {
    if (line == "#E,F") idata++;
    if (idata == ientry) break;
  }

  while (getline(data, line)) {
    auto vals = split<double>(line, ",");
    E.push_back(vals[0]);
    F.push_back(vals[1]);
  }

  E = assign_unit(E, eunit);
  F = assign_unit(F, 1.0 / eunit);
  return true;
}


bool IO_CSV::writespec(const std::string& filename, const std::vector<double>& E_, const std::vector<double>& F_, WRITEMODE mode) const {
  if (E_.size() != F_.size()) {
    cerr << "IO_CSV::writespec: E and F have different sizes" << endl;
    return false;
  }

  auto E = split_unit(E_, eunit);
  auto F = split_unit(F_, 1.0 / eunit);

  ofstream of(filename, mode == APPEND ? ios::app : ios::trunc);
  of << "#E,F" << endl;
  of << setprecision(8) << setiosflags(ios::scientific);
  for (int i = 0; i < E.size(); i++)
    of << E[i] << "," << F[i] << endl;

  of.close();
  return true;
}

bool IO_CSV::readmatrix(const std::string& filename, std::vector<double>& ETOA, std::vector<double>& ELIS, std::vector< std::vector<double> >& M, int ientry) {
  assert(ientry > 0 && "IO_CSV::readmatrix: ientry must be positive");
  ETOA.clear();
  ELIS.clear();
  M.clear();

  ifstream data(filename);
  if (!data.is_open()) {
    cerr << "IO_CSV::readmatrix: could not open file " << filename << endl;
    return false;
  }

  string line;
  int idata = 0;
  while (getline(data, line)) {
    if (line.rfind("#ELIS,", 0) == 0 || line.rfind("#DELTA,", 0) == 0) idata++;
    if (idata == ientry) break;
  }

  if (idata != ientry) return false;
  line.erase(0, line.rfind("#DELTA,", 0) == 0 ? 7 : 6);
  ELIS = split<double>(line, ",");

  getline(data, line);
  line.erase(0, line.rfind("#ETOA,", 0) == 0 ? 6 : 0);
  ETOA = split<double>(line, ",");

  double val;
  getline(data, line);

  M.reserve(ETOA.size());
  while (getline(data, line)) {
    if (line.empty()) continue;
    if (line[0] == '#') break;
    M.resize(M.size() + 1);
    M[M.size() - 1] = split<double>(line, ",");
  }

  data.close();

  ETOA = assign_unit(ETOA, eunit);
  ELIS = assign_unit(ELIS, eunit);
  //M = assign_unit(M, 1.0 / eunit / eunit / eunit);
  return true;
}

bool IO_CSV::writematrix(const std::string& filename, const std::vector<double>& ETOA_, const std::vector<double>& ELIS_, const std::vector< std::vector<double> >& M_, WRITEMODE mode, const std::string& axis, const std::vector<long>& valid, const std::vector<long>& failed) const {
  if (ETOA_.empty() || ELIS_.empty() || ETOA_.size() != M_.size()) {
    cerr << "IO_CSV::writematrix: empty axes or incompatible ETOA and matrix sizes" << endl;
    return false;
  }
  for (const auto& row : M_)
    if (row.size() != ELIS_.size()) {
      cerr << "IO_CSV::writematrix: matrix row and ELIS sizes differ" << endl;
      return false;
    }

  auto ETOA = split_unit(ETOA_, eunit);
  auto ELIS = split_unit(ELIS_, eunit);
  auto M = M_;// split_unit(M_, 1.0 / eunit / eunit / eunit);

  ofstream of(filename, mode == APPEND ? ios::app : ios::trunc);
  of << setprecision(8) << setiosflags(ios::scientific);
  if (axis != "ELIS" && axis != "DELTA") {
    cerr << "IO_CSV::writematrix: axis must be ELIS or DELTA" << endl;
    return false;
  }
  of << "#" << axis << ",";
  for (size_t i = 0; i + 1 < ELIS.size(); i++)
    of << ELIS[i] << ",";
  of << ELIS[ELIS.size() - 1] << endl;

  of << "#ETOA,";
  for (size_t i = 0; i + 1 < ETOA.size(); i++)
    of << ETOA[i] << ",";
  of << ETOA[ETOA.size() - 1] << endl;

  of << "#Matrix" << endl;
  for (int irow = 0; irow < M.size(); irow++) {
    for (int icol = 0; icol < M[irow].size() - 1; icol++)
      of << M[irow][icol] << ",";
    of << M[irow][M[irow].size() - 1] << endl;
  }

  of.close();
  return true;
}

static vector<char> readbson(const string& filename, int ientry) {
  vector<char> buf;

  if (ientry <= 0) {
    cerr << "IO_BSON::readspec/readmatrix: entry index must be positive" << endl;
    return buf;
  }

  FILE* datafile = fopen(filename.c_str(), "rb");
  if (!datafile) {
    cerr << "IO_BSON::readspec/readmatrix: cannot open file " << filename << endl;
    return buf;
  }

  fseek(datafile, 0, SEEK_END);
  const long file_size = ftell(datafile);
  rewind(datafile);

  for (int i = 0; i < ientry; i++) {
    const long entry_start = ftell(datafile);
    int32_t entry_size = 0;
    if (fread(&entry_size, 1, sizeof(entry_size), datafile) != sizeof(entry_size)) {
      cerr << "IO_BSON::readspec/readmatrix: no entry " << i + 1 << " in file " << filename << endl;
      buf.clear();
      break;
    }

    if (entry_size < 5 || entry_start < 0 || file_size < 0 || entry_size > file_size - entry_start) {
      cerr << "IO_BSON::readspec/readmatrix: invalid BSON record size in " << filename << endl;
      buf.clear();
      break;
    }

    buf.resize(static_cast<size_t>(entry_size));
    memcpy(buf.data(), &entry_size, sizeof(entry_size));
    const size_t payload_size = static_cast<size_t>(entry_size) - sizeof(entry_size);
    if (fread(buf.data() + sizeof(entry_size), 1, payload_size, datafile) != payload_size) {
      cerr << "IO_BSON::readspec/readmatrix: truncated entry " << i + 1 << " in file " << filename << endl;
      buf.clear();
      break;
    }
  }
  fclose(datafile);

  return buf;
}
struct SpecBson {
  std::map<std::string, double> params;
  vector<double> E;
  vector<double> F;
  vector<long> seed;
  vector<double> etoa, elis;
  optional<vector<double>> tcost;
};
bool IO_BSON::readspec(const std::string& filename, std::vector<double>& E, std::vector<double>& F, int ientry) {
  vector<char> buf = readbson(filename, ientry);

  if (buf.empty()) return false;

  const auto res = rfl::bson::read<SpecBson>(buf).value();
  E = res.E;
  F = res.F;
  etoa = res.etoa;
  elis = res.elis;
  tcost = res.tcost.value_or(vector<double>{});
  params = res.params;

  E = assign_unit(E, eunit);
  F = assign_unit(F, 1.0 / eunit);
  return true;
}

bool IO_BSON::writespec(const std::string& filename, const std::vector<double>& E_, const std::vector<double>& F_, WRITEMODE mode) const {
  if (E_.size() != F_.size()) {
    cerr << "IO_BSON::writespec: E and F have different sizes" << endl;
    return false;
  }

  auto E = split_unit(E_, eunit);
  auto F = split_unit(F_, 1.0 / eunit);

  const auto spec = SpecBson{.params= params, .E = E, .F = F, .seed = seed, .etoa = etoa, .elis = elis, .tcost = tcost};
  vector<char> bspec = rfl::bson::write(spec);

  FILE *of = fopen(filename.c_str(), mode == APPEND ? "ab" : "wb");
  if (!of) {
    cerr << "IO_BSON::writespec: cannot open file " << filename << endl;
    return false;
  }
  const bool written = fwrite(bspec.data(), 1, bspec.size(), of) == bspec.size();
  fclose(of);
  return written;
}

struct MatrixBson {
  map<string, double> params;
  std::vector<long> seed;
  std::vector<double> ETOA, ELIS, etoa, elis;
  std::string axis = "ELIS";
  std::vector<long> valid, failed;
  optional<vector<double>> tcost;
  std::vector<std::vector<double> > M;
};
bool IO_BSON::readmatrix(const std::string& filename, std::vector<double>& ETOA, std::vector<double>& ELIS, std::vector< std::vector<double> >& M, int ientry) {
  vector<char> buf = readbson(filename, ientry);
  if (buf.empty()) return false;

  const auto res = rfl::bson::read<MatrixBson>(buf).value();
  ELIS = res.ELIS;
  ETOA = res.ETOA;
  etoa = res.etoa;
  elis = res.elis;
  tcost = res.tcost.value_or(vector<double>{});
  M = res.M;
  params = res.params;

  ETOA = assign_unit(ETOA, eunit);
  ELIS = assign_unit(ELIS, eunit);
  //M = assign_unit(M, 1.0 / eunit / eunit / eunit);
  return true;
}

bool IO_BSON::writematrix(const std::string& filename, const std::vector<double>& ETOA_, const std::vector<double>& ELIS_, const std::vector< std::vector<double> >& M_, WRITEMODE mode, const std::string& axis, const std::vector<long>& valid, const std::vector<long>& failed) const {
  if (ETOA_.size() != M_.size()) {
    cerr << "IO_BSON::writematrix: ETOA and M have different sizes" << endl;
    return false;
  }
  for (const auto& row : M_) {
    if (row.size() != ELIS_.size()) {
      cerr << "IO_BSON::writematrix: matrix row and coordinate sizes differ" << endl;
      return false;
    }
  }
  if (axis != "ELIS" && axis != "DELTA") {
    cerr << "IO_BSON::writematrix: axis must be ELIS or DELTA" << endl;
    return false;
  }
  if ((!valid.empty() && valid.size() != ETOA_.size()) ||
      (!failed.empty() && failed.size() != ETOA_.size())) {
    cerr << "IO_BSON::writematrix: row statistics have incompatible size" << endl;
    return false;
  }

  auto ETOA = split_unit(ETOA_, eunit);
  auto ELIS = split_unit(ELIS_, eunit);
  auto M = M_;// split_unit(M_, 1.0 / eunit / eunit / eunit);

  const auto matrix = MatrixBson{.params=params, .seed = seed, .ETOA = ETOA, .ELIS = ELIS, .etoa = etoa, .elis = elis, .axis = axis, .valid = valid, .failed = failed, .tcost = tcost, .M = M};
  vector<char> bmatrix = rfl::bson::write(matrix);

  FILE *of = fopen(filename.c_str(), mode == APPEND ? "ab" : "wb");
  if (!of) {
    cerr << "IO_BSON::writematrix: cannot open file " << filename << endl;
    return false;
  }
  const bool written = fwrite(bmatrix.data(), 1, bmatrix.size(), of) == bmatrix.size();
  fclose(of);
  return written;
}
