#include "IO.h"
#include "rfl.hpp"
#include "rfl/json.hpp"
#include "rfl/bson.hpp"
//#include "rfl/yaml.hpp"
#include <cassert>
#include <cstdint>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>

using namespace std;

bool equal_vectors(const vector<double>& lhs, const vector<double>& rhs) {
  if (lhs.size() != rhs.size()) return false;
  for (size_t i = 0; i < lhs.size(); ++i)
    if (fabs(lhs[i] - rhs[i]) > 1e-12) return false;
  return true;
}

void write_test(IO& io, const string& specname, const string& matname) {
  vector<double> E = { 0.5, 1, 2, 4 };
  vector<double> F = { 1, 2, 3, 4 };
  vector<double> F2 = { 1, 3, 2, 6 };
  vector<vector<double> > M = { { 1, 2, 3, 4 }, { 5, 6, 7, 8 }, { 9, 10, 11, 12 }, { 13, 14, 15, 16 } };
  vector<vector<double> > M2 = { { 2, 2, 3, 4 }, { 7, 6, 7, 8 }, { 5, 10, 11, 12 }, { 13, 14, 15, 16 } };

  io.params["number"] = 1;
  io.params["B0"] = 15;
  io.tcost = {1, 2, 3, 4};
  assert(io.writematrix(matname, E, E, M));
  assert(io.writespec(specname, E, F, IO::RECREATE));

  io.params["number"] = 1000;
  io.params["B0"] = 1.5;
  io.tcost = {5, 6, 7, 8};

  assert(io.writematrix(matname, E, E, M2, IO::APPEND));
  assert(io.writespec(specname, E, F2, IO::APPEND));
}

void read_test(IO& io, const string& specname, const string& matname) {
  vector<double> Eread, Fread;
  vector<vector<double> > Mread;
  const vector<double> Eexpected = {0.5, 1, 2, 4};
  const vector<vector<double>> matrices[] = {
    {{1, 2, 3, 4}, {5, 6, 7, 8}, {9, 10, 11, 12}, {13, 14, 15, 16}},
    {{2, 2, 3, 4}, {7, 6, 7, 8}, {5, 10, 11, 12}, {13, 14, 15, 16}}
  };

  for (int ientry = 1; ientry < 3; ientry++) {
    assert(io.readspec(specname, Eread, Fread, ientry));
    assert(equal_vectors(Eread, Eexpected));
    assert(equal_vectors(io.tcost, ientry == 1 ? vector<double>{1, 2, 3, 4} : vector<double>{5, 6, 7, 8}));
    for (const auto& p : io.params)
      cout << p.first << ": " << p.second << endl;
    cout << "# E F" << endl;
    for (int i = 0; i < Eread.size(); i++)
      cout << Eread[i] << " " << Fread[i] << endl;


    vector<double> ELISread;
    assert(io.readmatrix(matname, Eread, ELISread, Mread, ientry));
    assert(equal_vectors(Eread, Eexpected));
    assert(equal_vectors(ELISread, Eexpected));
    assert(Mread == matrices[ientry - 1]);
    assert(equal_vectors(io.tcost, ientry == 1 ? vector<double>{1, 2, 3, 4} : vector<double>{5, 6, 7, 8}));
    for (const auto& p : io.params)
      cout << p.first << ": " << p.second << endl;
    cout << "# M" << endl;
    for (int i = 0; i < Mread.size(); i++) {
      for (int j = 0; j < Mread[i].size(); j++)
        cout << Mread[i][j] << " ";
      cout << endl;
    }

  }
}

void signed_roundtrip(IO& io, const string& file) {
  vector<double> e{0.5, 1.0}, d{-0.25, 0.25, 0.75};
  vector<vector<double>> m{{0.25, 0.75, 0.}, {0.5, 0., 0.5}};
  assert(io.writematrix(file, e, d, m, IO::RECREATE, "DELTA", {4, 4}, {0, 0}));
  assert(io.writematrix(file, e, d, m, IO::APPEND, "DELTA", {4, 4}, {0, 0}));
  for (int i : {1, 2}) {
    vector<double> e_out, d_out;
    vector<vector<double>> m_out;
    assert(io.readmatrix(file, e_out, d_out, m_out, i));
    assert(e == e_out && d == d_out && m == m_out);
  }
}

int main() {
  IO_BSON io_w, io_r;
  const auto test_dir = filesystem::temp_directory_path();
  const string specname = (test_dir / "helprop_spectest.bson").string();
  const string matname = (test_dir / "helprop_mattest.bson").string();
  const string malformed = (test_dir / "helprop_malformed.bson").string();
  filesystem::remove(specname);
  filesystem::remove(matname);
  filesystem::remove(malformed);

  write_test(io_w, specname, matname);
  read_test(io_r, specname, matname);
  IO_CSV csv;
  IO_TXT txt;
  signed_roundtrip(io_r, matname);
  signed_roundtrip(csv, matname);
  signed_roundtrip(txt, matname);

  {
    ofstream output(malformed, ios::binary);
    const int32_t invalid_size = 1024;
    output.write(reinterpret_cast<const char*>(&invalid_size), sizeof(invalid_size));
  }
  vector<double> E, F;
  assert(!io_r.readspec(malformed, E, F));

  filesystem::remove(specname);
  filesystem::remove(matname);
  filesystem::remove(malformed);
  return 0;
}
